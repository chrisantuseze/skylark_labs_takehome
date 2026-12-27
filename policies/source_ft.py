"""Ablation: conventional fine-tuning of the source policy's own weights through the fixed translators.

Unlike Stage C (a separate residual network, source frozen), here PPO updates the Dex3 source MLP itself:
    Revo2 obs -> T_obs -> source MLP (trainable, initialised from dex3_source_v3) -> T_act -> Revo2 command
On the first step the policy *is* Stage B, so training starts at Stage B's success rate. The reward is the
Stage C reward without the correction-size term (there is no correction): phase-progress potential, +10 on
success, -5 on a drop, and no action-smoothness penalty.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from envs.handover import HandoverEnv
from policies.residual import DROP_PENALTY


class SourceFTEnv(gym.Env):
    """Revo2 env seen through T_obs / T_act. Actions are the source network's pre-tanh outputs (26-D)."""
    metadata = {"render_modes": []}

    def __init__(self, retarget_kw: dict, config: dict | None = None):
        from policies.retarget import Retargeter
        torch.set_num_threads(1)
        self.env = HandoverEnv("revo2")
        self.rt = Retargeter(self.env, **retarget_kw)
        self.config = config
        self.action_space = gym.spaces.Box(-5.0, 5.0, (26,), np.float32)   # pre-tanh; SB3 needs finite bounds, tanh(5) = 0.9999
        obs0, _ = self.env.reset(seed=0, options={"config": config} if config is not None else None)
        self.rt.reset()
        n = len(self.rt.obs_to_source(obs0))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n,), np.float32)
        self._rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        opts = dict(options or {})
        if self.config is not None:
            opts.setdefault("config", self.config)
        obs, info = self.env.reset(seed=int(self._rng.integers(2**31)) if seed is None else seed, options=opts)
        self.rt.reset()
        return self.rt.obs_to_source(obs).astype(np.float32), info

    def step(self, u):
        a_src = np.tanh(np.asarray(u, np.float32))            # the source network ends in tanh
        a = self.rt.action_to_target(a_src)
        prev = self.env.prev_action
        obs, r, term, trunc, info = self.env.step(a)
        if prev is not None:                                    # same reward as Stage C: no action-rate term
            r += 0.01 * float(np.sum((a.astype(np.float32) - prev) ** 2))
        if info["events"]["drop"]:
            r -= DROP_PENALTY - 2.0
        return self.rt.obs_to_source(obs).astype(np.float32), r, term, trunc, info


def make_sb3_policy_class(src):
    """SB3 actor-critic whose actor is the source MLP (normaliser and mask kept, all layers trainable)."""
    from stable_baselines3.common.policies import ActorCriticPolicy

    class _Extractor(nn.Module):
        def __init__(self):
            super().__init__()
            self.src = src
            self.trunk = nn.Sequential(*list(src.net.children())[:-1])     # net.0 .. net.8
            self.vf = nn.Sequential(nn.Linear(src.obs_mean.numel(), 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU())
            self.latent_dim_pi, self.latent_dim_vf = src.hidden[-1], 256

        def _z(self, x):
            return ((x - self.src.obs_mean) / self.src.obs_std).clamp(-10, 10) * self.src.obs_mask

        def forward_actor(self, x):
            return self.trunk(self._z(x))

        def forward_critic(self, x):
            return self.vf(self._z(x))

        def forward(self, x):
            return self.forward_actor(x), self.forward_critic(x)

    class SourceFTPolicy(ActorCriticPolicy):
        def _build_mlp_extractor(self):
            self.mlp_extractor = _Extractor()

    return SourceFTPolicy


def export_source(pol, src_template):
    """Write the fine-tuned actor back into the source's own MLPPolicy format (same layers, same names)."""
    import copy
    out = copy.deepcopy(src_template)
    trunk = pol.mlp_extractor.trunk
    for i, layer in enumerate(trunk):
        out.net[i].load_state_dict(layer.state_dict())
    out.net[len(trunk)].load_state_dict(pol.action_net.state_dict())
    return out
