"""Probe: can a richer architecture clone Stage B where the per-step MLP head swap could not?

A flow-matching DiT action-chunk policy (adaLN-zero transformer blocks, as in GR00T's action head, at a far
smaller scale: 4 blocks, width 256, about 5 M parameters). It reads a short history of raw Revo2
observations (K frames, `stride` control steps apart) and predicts the next H Revo2 commands; at run time
it executes the first `exec_steps` of each chunk and then re-plans. Trained by behaviour cloning on Stage B
rollouts (scripts/train_dit_clone.py). No pretraining, no RL: it tests only the starting point.
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import torch
import torch.nn as nn


def sinusoidal(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10_000) * torch.arange(half, device=t.device) / half)
    a = t[:, None] * 1000 * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class DiTBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight); nn.init.zeros_(self.ada.bias)          # adaLN-zero

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, -1)
        h = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(h, h, h, need_weights=False)[0]
        h = self.n2(x) * (1 + s2) + b2
        return x + g2 * self.mlp(h)


class FlowDiT(nn.Module):
    def __init__(self, obs_dim=151, hist=4, act_dim=24, horizon=16, d=256, layers=4, heads=4):
        super().__init__()
        self.cfg = dict(obs_dim=obs_dim, hist=hist, act_dim=act_dim, horizon=horizon, d=d, layers=layers, heads=heads)
        self.H, self.A, self.K = horizon, act_dim, hist
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("obs_mask", torch.ones(obs_dim))     # 0 = feature ignored (held at its mean)
        self.enc = nn.Sequential(nn.Linear(obs_dim * hist, 512), nn.LayerNorm(512), nn.SiLU(), nn.Linear(512, d),
                                 nn.LayerNorm(d), nn.SiLU())
        self.temb = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.inp = nn.Linear(act_dim, d)
        self.pos = nn.Parameter(torch.zeros(1, horizon, d))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([DiTBlock(d, heads) for _ in range(layers)])
        self.nf = nn.LayerNorm(d, elementwise_affine=False)
        self.ada_f = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, act_dim)
        for m in (self.ada_f, self.out):
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def cond(self, obs_hist):                       # (B, K, obs_dim)
        z = ((obs_hist - self.obs_mean) / self.obs_std).clamp(-10, 10) * self.obs_mask
        return self.enc(z.flatten(1))

    def velocity(self, x, t, c):
        c = c + self.temb(sinusoidal(t, c.shape[-1]))
        h = self.inp(x) + self.pos
        for b in self.blocks:
            h = b(h, c)
        s, sh = self.ada_f(c)[:, None].chunk(2, -1)
        return self.out(self.nf(h) * (1 + s) + sh)

    def loss(self, obs_hist, chunk):
        c = self.cond(obs_hist)
        x1, x0 = chunk, torch.randn_like(chunk)
        t = torch.sigmoid(torch.randn(x1.shape[0], device=x1.device))          # logit-normal time
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        return ((self.velocity(xt, t, c) - (x1 - x0)) ** 2).mean()

    @torch.no_grad()
    def sample(self, obs_hist, steps=10, generator=None, sigma=0.0, noisy_steps=None):
        """Euler integration of the flow from noise. sigma > 0 adds Gaussian noise at every step (the
        stochastic sampler that DPPO fine-tuning uses; sigma = 0 is the deterministic ODE)."""
        c = self.cond(obs_hist)
        x = torch.randn(obs_hist.shape[0], self.H, self.A, device=obs_hist.device, generator=generator)
        for k in range(steps):
            t = torch.full((obs_hist.shape[0],), k / steps, device=obs_hist.device)
            x = x + self.velocity(x, t, c) / steps
            if sigma > 0 and k >= steps - (noisy_steps or steps):
                x = x + sigma * torch.randn(x.shape, device=x.device, generator=generator)
        return x.clamp(-1, 1)

    def chain_logprob(self, c, chain, steps, sigma, noisy_steps=None):
        """Gaussian log-probabilities of the noisy denoising steps of a stored chain x_0..x_K: (B, noisy)."""
        B = chain.shape[0]
        out = []
        for k in range(steps - (noisy_steps or steps), steps):
            t = torch.full((B,), k / steps, device=chain.device)
            mean = chain[:, k] + self.velocity(chain[:, k], t, c) / steps
            out.append(-((chain[:, k + 1] - mean) ** 2).sum((-1, -2)) / (2 * sigma ** 2))
        return torch.stack(out, 1)


class DiTAgent:
    """Evaluation agent: kw `model` = checkpoint from scripts/train_dit_clone.py."""

    def __init__(self, hand, ckpt=None, model=None, exec_steps=None, flow_steps=10, **kw):
        torch.set_num_threads(1)
        assert hand == "revo2"
        ck = torch.load(model, map_location="cpu", weights_only=False)
        sd = dict(ck["state_dict"]); sd.setdefault("obs_mask", torch.ones(ck["model_cfg"]["obs_dim"]))
        self.m = FlowDiT(**ck["model_cfg"]); self.m.load_state_dict(sd); self.m.eval()
        self.stride, self.exec = ck["stride"], exec_steps or ck["exec_steps"]
        self.flow_steps = flow_steps

    def reset(self, env):
        self.env, self.queue = env, []
        self.buf = deque(maxlen=(self.m.K - 1) * self.stride + 1)
        torch.manual_seed(int(getattr(self, "seed", 0)) % (2**31))

    def act(self, obs):
        o = np.asarray(obs, np.float32)
        if not self.buf:
            self.buf.extend([o] * self.buf.maxlen)              # pad the history with the first frame
        else:
            self.buf.append(o)
        if not self.queue:
            idx = [len(self.buf) - 1 - self.stride * j for j in range(self.m.K - 1, -1, -1)]
            h = torch.as_tensor(np.stack([self.buf[i] for i in idx]))[None]
            self.queue = list(self.m.sample(h, self.flow_steps)[0].numpy()[:self.exec])
        return self.queue.pop(0).astype(np.float32)

    def desired_tips(self, side):
        return None


class DiTSource:
    """A chunked flow-DiT used as a *source policy* (the full-DiT variant of Stage A/B/C).

    Same interface as MLPPolicy where the stages use it (load, act, meta), plus reset(seed) at each episode
    start: the policy keeps an observation history and a queue of planned actions. Sampling noise comes from a
    generator seeded per episode, so evaluation is deterministic."""

    def __init__(self, path, device="cpu", flow_steps=None):
        import os
        torch.set_num_threads(1)
        flow_steps = flow_steps or int(os.environ.get("DIT_FLOW_STEPS", 10))   # Euler steps per chunk
        self.sigma, self.noisy = ck_sigma(path)                                 # DPPO-tuned models sample with noise
        ck = torch.load(path, map_location=device, weights_only=False)
        sd = dict(ck["state_dict"]); sd.setdefault("obs_mask", torch.ones(ck["model_cfg"]["obs_dim"]))
        self.m = FlowDiT(**ck["model_cfg"]).to(device); self.m.load_state_dict(sd); self.m.eval()
        self.meta, self.dev = ck.get("meta", {}), device
        self.stride, self.exec, self.flow_steps = ck["stride"], ck["exec_steps"], flow_steps
        self.gen = torch.Generator(device=device)
        self.reset(0)

    @classmethod
    def load(cls, path, device="cpu"):
        return cls(path, device)

    def reset(self, seed=0):
        self.queue = []
        self.buf = deque(maxlen=(self.m.K - 1) * self.stride + 1)
        self.gen.manual_seed(int(seed) % (2**31))

    def act(self, obs):
        o = np.asarray(obs, np.float32)
        if not self.buf:
            self.buf.extend([o] * self.buf.maxlen)
        else:
            self.buf.append(o)
        if not self.queue:
            idx = [len(self.buf) - 1 - self.stride * j for j in range(self.m.K - 1, -1, -1)]
            h = torch.as_tensor(np.stack([self.buf[i] for i in idx]), device=self.dev)[None]
            self.queue = list(self.m.sample(h, self.flow_steps, self.gen, self.sigma, self.noisy)[0].cpu().numpy()[:self.exec])
        return self.queue.pop(0).astype(np.float32)


def ck_sigma(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    meta = ck.get("meta", {})
    return float(meta.get("sample_sigma", 0.0)), meta.get("noisy_steps")


def is_dit_checkpoint(path) -> bool:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return "model_cfg" in ck and "stride" in ck


def load_source(path):
    """The stages' source loader: the MLP checkpoint (dex3_source_v3) or a DiT source checkpoint."""
    if is_dit_checkpoint(path):
        return DiTSource(path)
    from policies.mlp import MLPPolicy
    return MLPPolicy.load(path)


STAGE_AGENTS = {"dit": DiTAgent}
