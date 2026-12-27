"""Ablation: the conventional fine-tuning alternative to the Stage C residual ("head swap").

The source MLP (137 -> 512 -> 512 -> 512 -> 26) keeps its pretrained middle (net.1 .. net.8: LayerNorm,
SiLU, the two 512x512 layers and their LayerNorms). Its Dex3 input layer (net.0) and Dex3 output layer
(net.9) are replaced by
    in_layer  Linear(151 -> 512)  reads the raw Revo2 observation (no T_obs)
    head      Linear(512 -> 24)   writes the Revo2 command directly (no T_act)
so the network runs on Revo2 with no translators. Two ways to initialise the new layers:
    random  the textbook head swap
    bc      behaviour cloning on Stage B rollouts (the translated source on Revo2), trunk frozen, so the
            network starts close to Stage B instead of at 0%
Then PPO fine-tunes it with the Stage C reward (ResidualRevo2Env, no_source=True, full action authority):
    io      only the new input layer and head are trained, the pretrained trunk stays frozen
    full    every layer is trained
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from policies.residual import HAND_SCALE, PALM_SCALE

HID = 512


class HeadSwapNet(nn.Module):
    def __init__(self, obs_dim: int = 151, act_dim: int = 24, source_ckpt: str | None = None):
        super().__init__()
        self.in_layer = nn.Linear(obs_dim, HID)
        self.trunk = nn.Sequential(nn.LayerNorm(HID), nn.SiLU(), nn.Linear(HID, HID), nn.LayerNorm(HID), nn.SiLU(),
                                   nn.Linear(HID, HID), nn.LayerNorm(HID), nn.SiLU())
        self.head = nn.Linear(HID, act_dim)
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        if source_ckpt:
            self.load_trunk(source_ckpt)

    def load_trunk(self, source_ckpt: str):
        sd = torch.load(source_ckpt, map_location="cpu", weights_only=False)["state_dict"]
        # source net.1..net.8 == trunk.0..trunk.7
        own = {f"{i - 1}.{p}": sd[f"net.{i}.{p}"] for i in (1, 3, 4, 6, 7) for p in ("weight", "bias")}
        self.trunk.load_state_dict(own, strict=False)
        for k, v in own.items():
            assert torch.equal(self.trunk.state_dict()[k], v)

    def latent(self, obs: torch.Tensor) -> torch.Tensor:
        z = ((obs - self.obs_mean) / self.obs_std).clamp(-10, 10)
        return self.trunk(self.in_layer(z))

    def forward(self, obs):
        return self.head(self.latent(obs))


def exploration_log_std(n_hand: int = 6, base: float = -1.5) -> np.ndarray:
    """Per-dimension initial log std that gives the same exploration noise in the executed command as the
    Stage C residual (whose unit output is scaled by PALM_SCALE / HAND_SCALE)."""
    s = np.concatenate([[PALM_SCALE] * 6 + [HAND_SCALE] * n_hand] * 2)
    return (base + np.log(s)).astype(np.float32)


# ---------------------------------------------------------------- SB3 policy
def make_sb3_policy_class(net_init: HeadSwapNet):
    """SB3 actor-critic whose actor is net_init's input layer + trunk and whose action_net is the head."""
    from stable_baselines3.common.policies import ActorCriticPolicy

    class _Extractor(nn.Module):
        def __init__(self, net: HeadSwapNet):
            super().__init__()
            self.net = net
            self.vf = nn.Sequential(nn.Linear(net.obs_mean.numel(), 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
            self.latent_dim_pi, self.latent_dim_vf = HID, 256

        def forward_actor(self, x):
            return self.net.latent(x)

        def forward_critic(self, x):
            z = ((x - self.net.obs_mean) / self.net.obs_std).clamp(-10, 10)
            return self.vf(z)

        def forward(self, x):
            return self.forward_actor(x), self.forward_critic(x)

    class HeadSwapPolicy(ActorCriticPolicy):
        def _build_mlp_extractor(self):
            self.mlp_extractor = _Extractor(net_init)

    return HeadSwapPolicy


def export_actor(pol) -> dict:
    """The deterministic actor of a trained SB3 HeadSwapPolicy as a HeadSwapNet state dict."""
    src = pol.mlp_extractor.net
    net = HeadSwapNet(src.obs_mean.numel(), pol.action_net.out_features)
    net.in_layer.load_state_dict(src.in_layer.state_dict()); net.trunk.load_state_dict(src.trunk.state_dict())
    net.head.load_state_dict(pol.action_net.state_dict())
    net.obs_mean.copy_(src.obs_mean); net.obs_std.copy_(src.obs_std)
    return net.state_dict()


# ---------------------------------------------------------------- eval agent
class HeadSwapAgent:
    """Evaluation agent. ckpt is ignored; kw `model` = a HeadSwapNet .pt (BC init) or a PPO run dir (policy.pt)."""

    def __init__(self, hand, ckpt=None, model=None, **kw):
        import pathlib
        torch.set_num_threads(1)
        assert hand == "revo2"
        p = pathlib.Path(model)
        if p.is_dir():
            p = p / "policy.pt"
        self.net = HeadSwapNet()
        self.net.load_state_dict(torch.load(p, map_location="cpu", weights_only=False))
        self.net.eval()

    def reset(self, env):
        self.env = env

    @torch.no_grad()
    def act(self, obs):
        a = self.net(torch.as_tensor(np.asarray(obs, np.float32))[None])[0].numpy()
        return np.clip(a, -1, 1).astype(np.float32)

    def desired_tips(self, side):
        return None


STAGE_AGENTS = {"headswap": HeadSwapAgent}
