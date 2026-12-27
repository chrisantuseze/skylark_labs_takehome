"""Stage C: residual fine-tuning on Revo2 on top of the frozen source policy + retargeting layer.

What is updated, exactly:
  frozen   the Dex3 source policy (all weights and its observation normaliser), the retargeting
           layer (correspondence, joint maps, palm offset), the arm IK and the env controller.
  trained  a residual policy (PPO actor 2x256 + critic 2x256; actor output layer zero-initialised,
           so training starts exactly at Stage B). It outputs, per hand, a residual on the Revo2
           hand command (6, in normalised actuator units, scale HAND_SCALE) and on the palm motion
           command (6, scale PALM_SCALE of the per-step limits). Total action:
               a = clip(retarget(pi_src(obs_src)) + scale * residual, -1, 1)

Residual observation: the mapped source observation (what pi_src sees), the source action,
and Revo2-specific state the source cannot see: the 12 Revo2 hand joints and 10 touch sensors.
Reward: the environment's phase-progress potential and +10 success, a drop penalty of
DROP_PENALTY (env -2 plus extra), minus RES_COST * |residual|^2 (keeps the result close to the
source behaviour) and RES_RATE * |residual - previous residual|^2. The env's action-rate penalty
is removed: it acted on the exploration noise too and summed to more than the drop penalty over
an episode, so the first run learned to end episodes early by dropping the object.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from envs.handover import SIDES, HandoverEnv

HAND_SCALE = 0.5
PALM_SCALE = 0.3
RES_COST = 0.005
RES_RATE = 0.0
DROP_PENALTY = 5.0


FORCE_FREE = 12.0   # N: contact force below this is free; the env counts > 15 N as excess
WORLD_GROUPS = ("arm_q", "arm_qd", "palm_pos", "palm_rot")
WORLD_KEYS = ("obj_pos", "obj_rot", "target", "handover")


def _rot6(c):
    c0, c1 = c[0:3], c[3:6]
    return np.stack([c0, c1, np.cross(c0, c1)], axis=-1)


def local_features(o_src, L):
    """'local' residual input: the source observation with every world-frame quantity zeroed,
    plus the object rotation, target and handover point expressed in each palm frame. The
    correction can then depend on the hand-object relation but not on where the object is."""
    o = o_src.copy()
    ro = _rot6(o_src[L["obj_rot"]])
    rel = []
    for s in SIDES:
        rp = _rot6(o_src[L[f"{s}_palm_rot"]]); pp = o_src[L[f"{s}_palm_pos"]]
        rr = rp.T @ ro
        rel += [rr[:, 0], rr[:, 1], rp.T @ (o_src[L["target"]] - pp), rp.T @ (o_src[L["handover"]] - pp)]
        for g in WORLD_GROUPS:
            o[L[f"{s}_{g}"]] = 0.0
    for k in WORLD_KEYS:
        o[L[k]] = 0.0
    return np.concatenate([o] + rel)


def residual_input(variant, obs, o_src, a_src, extra, L_src):
    """Residual-policy input for each variant (shared by the training env and the agent)."""
    if variant.get("no_source"):
        return obs.astype(np.float32)
    head = local_features(o_src, L_src) if variant.get("local") else o_src
    return np.concatenate([head, a_src] + [obs[sl] for sl in extra]).astype(np.float32)


class ResidualRevo2Env(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, source_ckpt: str, retarget_kw: dict | None = None, config: dict | None = None,
                 res_cost: float = RES_COST, no_source: bool = False, local: bool = False, force_cost: float = 0.0):
        self.res_cost, self.force_cost = res_cost, force_cost
        self.variant = dict(no_source=no_source, local=local)
        import torch
        from policies.mlp import MLPPolicy
        from policies.retarget import Retargeter
        torch.set_num_threads(1)
        self.env = HandoverEnv("revo2")
        self.rt = Retargeter(self.env, **(retarget_kw or {"mode": "chain"}))
        from policies.chunk_dit import load_source
        self.src = load_source(source_ckpt)
        self.config = config
        self.nh = self.env.n_hand
        L = self.env.obs_layout()
        self.extra = [L[f"{s}_{k}"] for s in SIDES for k in ("hand_q", "touch")]
        self.L_src = _dex3_layout()
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2 * (6 + self.nh),), np.float32)
        scale = np.concatenate([[PALM_SCALE] * 6 + [HAND_SCALE] * self.nh] * 2)
        self.scale = (np.ones_like(scale) if no_source else scale).astype(np.float32)
        obs0, _ = self.env.reset(seed=0, options={"config": config} if config is not None else None)
        self.rt.reset()
        n_obs = len(self._residual_obs(obs0))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self._rng = np.random.default_rng()

    def _residual_obs(self, obs):
        if self.variant["no_source"]:          # from-scratch baseline: no source policy at all
            self._a_base = np.zeros(self.action_space.shape, np.float32)
            return residual_input(self.variant, obs, None, None, self.extra, self.L_src)
        o_src = self.rt.obs_to_source(obs)
        a_src = self.src.act(o_src)
        self._a_base = self.rt.action_to_target(a_src)
        return residual_input(self.variant, obs, o_src, a_src, self.extra, self.L_src)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        opts = dict(options or {})
        if self.config is not None:
            opts.setdefault("config", self.config)
        ep_seed = int(self._rng.integers(2**31)) if seed is None else seed
        obs, info = self.env.reset(seed=ep_seed, options=opts)
        self.rt.reset()
        if hasattr(self.src, "reset"):
            self.src.reset(ep_seed)
        self._prev_res = np.zeros(self.action_space.shape, np.float32)
        return self._residual_obs(obs), info

    def step(self, res):
        res = np.clip(np.asarray(res, np.float32), -1, 1)
        a = np.clip(self._a_base + self.scale * res, -1, 1)
        prev = self.env.prev_action
        obs, r, term, trunc, info = self.env.step(a)
        if prev is not None:                                  # undo the env's action-rate penalty
            r += 0.01 * float(np.sum((a.astype(np.float32) - prev) ** 2))
        if info["events"]["drop"]:
            r -= DROP_PENALTY - 2.0
        r -= self.res_cost * float(np.sum(res ** 2)) / 6.0
        if self.force_cost:
            r -= self.force_cost * max(0.0, getattr(self.env, "last_max_f", 0.0) - FORCE_FREE) / 10.0
        r -= RES_RATE * float(np.sum((res - self._prev_res) ** 2))
        self._prev_res = res
        return self._residual_obs(obs), r, term, trunc, info


_LAYOUT = {}


def _dex3_layout():
    """Observation layout of the source (Dex3) policy, which obs_to_source produces."""
    if "dex3" not in _LAYOUT:
        _LAYOUT["dex3"] = HandoverEnv("dex3").obs_layout()
    return _LAYOUT["dex3"]


class ResidualAgent:
    """Stage C evaluation agent: frozen source + retargeting + trained residual (deterministic)."""

    def __init__(self, hand, ckpt, residual=None, mode="chain", rp="follow", depth_offset=None, contact_aware=False,
                 grasp_frame=False, **kw):
        import torch
        from policies.mlp import MLPPolicy
        from stable_baselines3 import PPO
        torch.set_num_threads(1)
        assert hand == "revo2"
        import pathlib, pickle
        from policies.chunk_dit import load_source
        self.src = load_source(ckpt)
        # residual: one checkpoint directory, or a list of them (ensemble: the corrections are averaged)
        dirs = [pathlib.Path(r) for r in (residual if isinstance(residual, (list, tuple)) else [residual])]
        rdir = dirs[0]
        name = kw.get("which", "")
        self.members = []
        for d in dirs:
            with open(d / f"vecnorm{name}.pkl", "rb") as f:
                vn = pickle.load(f)
            self.members.append((PPO.load(d / f"ppo{name}", device="cpu"), vn.obs_rms.mean.astype(np.float32),
                                 vn.obs_rms.var.astype(np.float32), vn.clip_obs, vn.epsilon))
        self.zero_source = bool(kw.get("zero_source", False))   # ablation: drop the source action from the command
        self.kw = dict(mode=mode, rp=rp, depth_offset=depth_offset, contact_aware=contact_aware)
        if grasp_frame:
            self.kw["grasp_frame"] = True
        self.rt = None
        meta = rdir / "meta.json"
        m = __import__("json").loads(meta.read_text()) if meta.exists() else {}
        self.variant = dict(no_source=bool(m.get("no_source")), local=bool(m.get("local")))
        self.L_src = _dex3_layout()

    def reset(self, env):
        from policies.retarget import Retargeter
        self.env = env
        if self.rt is None:
            self.rt = Retargeter(env, **self.kw)
            L = env.obs_layout()
            self.extra = [L[f"{s}_{k}"] for s in SIDES for k in ("hand_q", "touch")]
            n = env.n_hand
            self.scale = np.concatenate([[PALM_SCALE] * 6 + [HAND_SCALE] * n] * 2).astype(np.float32)
            if self.variant["no_source"]:
                self.scale = np.ones_like(self.scale)
        self.rt.reset()
        if hasattr(self.src, "reset"):                    # DiT source: history + action queue per episode
            self.src.reset(int(getattr(self, "seed", 0)))

    def act(self, obs):
        if self.variant["no_source"]:
            o_src = a_src = None
            base = np.zeros_like(self.scale)
        else:
            o_src = self.rt.obs_to_source(obs)
            a_src = self.src.act(o_src)
            base = self.rt.action_to_target(a_src)
        ro = residual_input(self.variant, obs, o_src, a_src, self.extra, self.L_src)
        self.last_ro = ro                       # raw residual input (used by scripts/distill_residual.py)
        rs = []
        for model, mu, var, clip, eps in self.members:
            x = np.clip((ro - mu) / np.sqrt(var + eps), -clip, clip)
            rs.append(np.clip(model.predict(x.astype(np.float32), deterministic=True)[0], -1, 1))
        res = np.mean(rs, axis=0)
        if self.zero_source:
            base = np.zeros_like(base)
        self.last_res = res
        self.last_base = base
        return np.clip(base + self.scale * np.clip(res, -1, 1), -1, 1)

    def desired_tips(self, side):
        return self.rt.des[side]


class ResidualBCAgent:
    """Stage C evaluation agent: frozen source + retargeting + residual MLP trained by DAgger from the
    Revo2 scripted expert (scripts/train_residual_bc.py). The checkpoint stores its retargeting settings."""

    def __init__(self, hand, ckpt, residual=None, **kw):
        import json, pathlib
        import torch
        from policies.mlp import MLPPolicy
        torch.set_num_threads(1)
        assert hand == "revo2"
        self.src = MLPPolicy.load(ckpt)
        rp = pathlib.Path(residual)
        if rp.is_dir():
            rp = rp / "residual.pt"
        self.res = MLPPolicy.load(rp)
        meta = json.loads(rp.with_suffix(".json").read_text()) if rp.with_suffix(".json").exists() else {}
        self.scale = float(meta.get("scale", 1.0))
        self.kw = meta.get("retarget", {"mode": "chain", "contact_aware": True})
        self.rt = None
        # diagnostic: zero a part of the residual at evaluation time ("palm" | "hand" | None)
        self.mask = kw.get("mask_residual") or ("palm" if meta.get("only") == "hand" else None)

    def reset(self, env):
        from policies.retarget import Retargeter
        self.env = env
        if self.rt is None:
            self.rt = Retargeter(env, **self.kw)
            L = env.obs_layout()
            self.extra = [L[f"{s}_{k}"] for s in SIDES for k in ("hand_q", "touch")]
        self.rt.reset()

    def act(self, obs):
        o_src = self.rt.obs_to_source(obs)
        a_src = self.src.act(o_src)
        base = self.rt.action_to_target(a_src)
        ro = np.concatenate([o_src, a_src] + [obs[sl] for sl in self.extra]).astype(np.float32)
        self.last_res = self.res.act(ro)
        self.last_base = base
        r = self.last_res.copy()
        if self.mask:
            n = (len(r) - 12) // 2
            for o in (0, 6 + n):
                if self.mask == "palm":
                    r[o:o + 6] = 0
                else:
                    r[o + 6:o + 6 + n] = 0
        return np.clip(base + self.scale * r, -1, 1)

    def desired_tips(self, side):
        return self.rt.des[side]


STAGE_AGENTS = {"residual": ResidualAgent, "residual_bc": ResidualBCAgent}
