"""Evaluate a policy configuration over the evaluation matrix (configs/eval_matrix.yaml).

Agents (one per stage of the comparison):
  source    Stage A: the frozen Dex3 source policy on the Dex3 robot
  expert    reference: the privileged scripted expert (teacher), not a learned policy
  (Stage B / C agents register themselves from policies/retarget.py and policies/residual.py)

Per episode it records the assignment's metrics: task success, grasp success (right hand
lifted the object), handover success (left hand holding after the right released), drops,
unintended contacts (hand-hand, hand-table), excess contact force (> 15 N) steps, joint-limit
steps, wrist (palm) tracking error, fingertip tracking error, completion time.

Fingertip tracking error = |desired - actual| fingertip positions in the palm frame, averaged
over fingertips and steps. Desired = forward kinematics of the commanded hand targets (A, C),
or the source-embodiment fingertip targets the retargeting layer was asked to reproduce (B).

Usage:
  OMP_NUM_THREADS=1 python scripts/eval_policy.py --agent source --ckpt checkpoints/dex3_source_v3.pt \
      --hand dex3 --label stageA --out results/eval/stageA.json
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys
import time

import mujoco
import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AGENTS = {}


def register(name):
    def deco(cls):
        AGENTS[name] = cls
        return cls
    return deco


class TipFK:
    """Palm-frame fingertip positions for a hand joint configuration (kinematics only)."""

    def __init__(self, env):
        self.env, self.m = env, env.model
        self.d = mujoco.MjData(self.m)
        self.eqs = [(self.m.jnt_qposadr[self.m.eq_obj1id[e]], self.m.jnt_qposadr[self.m.eq_obj2id[e]],
                     self.m.eq_data[e][:2]) for e in range(self.m.neq) if self.m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT]

    def tips(self, side: str, q_hand: np.ndarray) -> np.ndarray:
        d = self.d
        d.qpos[:] = self.env.data.qpos
        d.qpos[self.env.hand_qadr[side]] = q_hand
        for dep, src, (off, mult) in self.eqs:
            d.qpos[dep] = off + mult * d.qpos[src]
        mujoco.mj_kinematics(self.m, d)
        return palm_frame_tips(self.env, side, d)


def palm_frame_tips(env, side, d=None) -> np.ndarray:
    d = d or env.data
    pp = d.site_xpos[env.palm_sid[side]]
    R = d.site_xmat[env.palm_sid[side]].reshape(3, 3)
    return np.array([R.T @ (d.site_xpos[t] - pp) for t in env.tip_sid[side]])


class Agent:
    """Interface: reset(env) at episode start; act(obs) -> action; desired_tips(side) -> palm-frame
    fingertip targets for the last action (None = derive from the commanded hand joint targets)."""

    def reset(self, env):
        self.env = env

    def act(self, obs):
        raise NotImplementedError

    def desired_tips(self, side):
        return None


@register("source")
class SourceAgent(Agent):
    def __init__(self, hand, ckpt, **kw):
        from policies.mlp import MLPPolicy
        import torch
        torch.set_num_threads(1)
        from policies.chunk_dit import load_source
        self.pol = load_source(ckpt)
        assert self.pol.meta["hand"] == hand, f"source policy is for {self.pol.meta['hand']}, env is {hand}"

    def reset(self, env):
        self.env = env
        if hasattr(self.pol, "reset"):                  # DiT source: history + action queue per episode
            self.pol.reset(int(getattr(self, "seed", 0)))

    def act(self, obs):
        return self.pol.act(obs)


@register("expert")
class ExpertAgent(Agent):
    def __init__(self, hand, ckpt=None, **kw):
        self.expert = None
        self.params = kw.get("params")          # e.g. {"dx": -0.01, "ddz": -0.02, "squeeze": 0.5}

    def reset(self, env):
        from policies.expert import ExpertParams, HandoverExpert
        self.env = env
        if self.expert is None:
            self.expert = HandoverExpert(env, params=ExpertParams(**self.params) if self.params else None)
        self.expert.reset()

    def act(self, obs):
        return self.expert.act()


def _load_stage_agents():
    for mod in ("policies.retarget", "policies.residual", "policies.headswap", "policies.chunk_dit"):
        try:
            m = __import__(mod, fromlist=["STAGE_AGENTS"])
        except ImportError:
            continue
        AGENTS.update(getattr(m, "STAGE_AGENTS", {}))


_W = {}


class Perturbed:
    """Evaluation-time stress test around any agent (sim-to-real checks; nothing is trained on it).
    _latency: actions reach the robot this many 20 ms control steps late.
    _obj_noise: Gaussian noise (m, per step) on the observed object position, as from a perception system;
                the object-in-palm vectors get the same world offset rotated into each palm frame.
    _obj_bias: a constant per-episode offset of that size (calibration error)."""

    def __init__(self, agent, latency=0, obj_noise=0.0, obj_bias=0.0):
        self.agent, self.latency, self.noise, self.bias = agent, int(latency), float(obj_noise), float(obj_bias)

    def reset(self, env):
        from envs.handover import SIDES
        self.env = env
        self.agent.reset(env)
        self.queue = []
        self.rng = np.random.default_rng(getattr(self, "seed", 0) + 7)   # independent of the env's RNG
        self.L = env.obs_layout()
        self.sides = SIDES
        self.b = self.rng.normal(0, 1, 3) * (self.bias / np.sqrt(3))

    def _rot(self, c):
        c0, c1 = c[0:3], c[3:6]
        return np.stack([c0, c1, np.cross(c0, c1)], axis=-1)

    def act(self, obs):
        if self.noise or self.bias:
            obs = obs.copy()
            d = self.b + self.rng.normal(0, self.noise, 3)
            obs[self.L["obj_pos"]] += d
            for s in self.sides:
                R = self._rot(obs[self.L[f"{s}_palm_rot"]])
                obs[self.L[f"{s}_obj_in_palm"]] += R.T @ d
        a = self.agent.act(obs)
        if self.latency == 0:
            return a
        self.queue.append(a)
        if len(self.queue) <= self.latency:
            return self.queue[0]          # nothing has arrived yet: the first command is held
        self.last = self.queue.pop(0)
        return self.last

    def desired_tips(self, side):
        return self.agent.desired_tips(side)


def run_episode(args):
    agent_name, hand, ckpt, cfg, seed, agent_kw = args
    from envs.handover import PHASES, SIDES, HandoverEnv
    if "env" not in _W:
        _load_stage_agents()
        _W["env"] = HandoverEnv(hand)
        _W["fk"] = TipFK(_W["env"])
        kw = dict(agent_kw)
        pert = {k[1:]: kw.pop(k) for k in ("_latency", "_obj_noise", "_obj_bias") if k in kw}
        _W["agent"] = AGENTS[agent_name](hand=hand, ckpt=ckpt, **kw)
        if pert:
            _W["agent"] = Perturbed(_W["agent"], **pert)
    env, fk, agent = _W["env"], _W["fk"], _W["agent"]
    obs, info = env.reset(seed=seed, options={"config": cfg})
    agent.seed = seed
    agent.reset(env)
    tip_err, wrist_err = [], []
    max_phase, done = 0, False
    ever = dict(r_touch=False, r_hold=False, l_touch=False, l_hold=False)
    min_r_obj = np.inf
    obj_z0 = env.obj_pose()[0][2]
    max_obj_rise = 0.0
    lo = {s: env.model.actuator_ctrlrange[env.hand_act[s]][:, 0] for s in SIDES}
    hi = {s: env.model.actuator_ctrlrange[env.hand_act[s]][:, 1] for s in SIDES}
    while not done:
        a = agent.act(obs)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        max_phase = max(max_phase, env.phase)
        ever["r_touch"] |= env.touching("right"); ever["r_hold"] |= env.holding("right")
        ever["l_touch"] |= env.touching("left"); ever["l_hold"] |= env.holding("left")
        op = env.obj_pose()[0]
        max_obj_rise = max(max_obj_rise, op[2] - obj_z0)
        if env.phase == 0:
            # closest approach of the right fingertip centroid to the object (grasp reach, F1 vs F2)
            tips_w = np.array([env.data.site_xpos[k] for k in env.tip_sid["right"]])
            min_r_obj = min(min_r_obj, float(np.linalg.norm(tips_w.mean(0) - op)))
        for s in SIDES:
            des = agent.desired_tips(s)
            if des is None:
                des = fk.tips(s, np.clip(env.data.ctrl[env.hand_act[s]], lo[s], hi[s]))
            tip_err.append(np.linalg.norm(palm_frame_tips(env, s) - des, axis=1).mean())
            pp = env.data.site_xpos[env.palm_sid[s]]
            wrist_err.append(np.linalg.norm(env.palm_target[s][0] - pp))
    e = info["events"]
    reached = lambda ph: max_phase >= PHASES.index(ph)
    return dict(seed=seed, obj=info["obj"], success=bool(info["success"]), phase=info["phase"],
                grasp_success=bool(reached("lift")), handover_success=bool(reached("place")),
                drop=bool(e["drop"]), dropped_phase=e["dropped_phase"],
                hand_hand_contact=bool(e["hand_hand_steps"] > 0), hand_table_contact=bool(e["hand_table_steps"] > 0),
                hand_hand_steps=int(e["hand_hand_steps"]), hand_table_steps=int(e["hand_table_steps"]),
                excess_force_steps=int(e["excess_force_steps"]), max_contact_force=float(e["max_contact_force"]),
                joint_limit_steps=int(e["joint_limit_steps"]),
                tip_err_mm=float(1e3 * np.mean(tip_err)), wrist_err_mm=float(1e3 * np.mean(wrist_err)),
                t=float(info["t"]), t_success=float(info["t"]) if info["success"] else None,
                cmd_saturation_steps=int(e["cmd_saturation_steps"]),
                ik_err_p95_mm=float(1e3 * np.percentile(e["ik_err_pos"], 95)) if e["ik_err_pos"] else 0.0,
                min_tips_obj_mm=float(1e3 * min_r_obj) if np.isfinite(min_r_obj) else None,
                max_obj_rise_mm=float(1e3 * max_obj_rise),
                **{f"ever_{k}": bool(v) for k, v in ever.items()})


METRICS = ["success", "grasp_success", "handover_success", "drop", "hand_hand_contact", "hand_table_contact",
           "excess_force_steps", "max_contact_force", "joint_limit_steps", "tip_err_mm", "wrist_err_mm"]


def aggregate(eps_by_seed: dict) -> dict:
    """Per-seed means, then mean +- std across seeds."""
    out = {}
    for k in METRICS:
        per = [float(np.mean([e[k] for e in eps])) for eps in eps_by_seed.values()]
        out[k] = dict(mean=float(np.mean(per)), std=float(np.std(per)), per_seed=per)
    ts = [e["t_success"] for eps in eps_by_seed.values() for e in eps if e["t_success"] is not None]
    out["time_to_success_s"] = dict(mean=float(np.mean(ts)) if ts else None, n=len(ts))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True)
    ap.add_argument("--hand", required=True)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--configs", default="all")
    ap.add_argument("--trials", type=int, default=None)
    ap.add_argument("--procs", type=int, default=56)
    ap.add_argument("--agent-kw", default="{}", help="JSON kwargs for the agent")
    ap.add_argument("--out", required=True)
    ap.add_argument("--matrix", default="configs/eval_matrix.yaml", help="config file (eval_matrix, validation, sweeps)")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    M = yaml.safe_load((ROOT / a.matrix).read_text())
    names = list(M["configs"]) if a.configs == "all" else a.configs.split(",")
    trials = a.trials or M["eval"]["trials_per_config"]
    seeds = M["eval"]["seeds"]
    kw = json.loads(a.agent_kw)
    jobs, keys = [], []
    for c in names:
        for s in seeds:
            for i in range(trials):
                jobs.append((a.agent, a.hand, a.ckpt, M["configs"][c], 1_000_000 * (s + 1) + i, kw))
                keys.append((c, s))
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(run_episode, jobs, chunksize=2)
    report = dict(label=a.label, agent=a.agent, hand=a.hand, ckpt=a.ckpt, trials=trials, seeds=seeds,
                  wall_s=time.time() - t0, configs={})
    for c in names:
        by_seed = {s: [r for r, k in zip(res, keys) if k == (c, s)] for s in seeds}
        report["configs"][c] = dict(summary=aggregate(by_seed), episodes=[e for v in by_seed.values() for e in v])
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"{a.label}: {len(res)} episodes in {time.time() - t0:.0f}s")
    for c in names:
        s = report["configs"][c]["summary"]
        print(f"  {c:18s} success {s['success']['mean']:.3f}±{s['success']['std']:.3f}  grasp {s['grasp_success']['mean']:.2f}"
              f"  handover {s['handover_success']['mean']:.2f}  drop {s['drop']['mean']:.2f}"
              f"  tip {s['tip_err_mm']['mean']:.1f}mm  wrist {s['wrist_err_mm']['mean']:.1f}mm")


if __name__ == "__main__":
    main()
