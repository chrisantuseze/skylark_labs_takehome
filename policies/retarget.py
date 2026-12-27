"""Stage B: run the frozen Dex3 source policy on the Revo2 robot through a retargeting layer.

Correspondence (configs/correspondence.yaml, report table):
  wrist/palm  Both palm sites share one convention (centroid of the finger-root links, wrist_yaw
              frame axes: x = finger direction, y = depth below the palm). 'opt' and 'chain' also
              preserve the *grasp frame*: the source policy controls a virtual Dex3 palm placed
              `depth_offset` above the Revo2 palm, the difference of the two hands' aperture-grasp
              depths (configs/grasp_postures.json: Dex3 8.5 cm, Revo2 7.5 cm -> 1 cm).
  fingertips  Dex3 thumb/index/middle -> Revo2 thumb/index/middle. Ring and pinky have no
              counterpart: 'follow' (track the middle finger's flexion) or 'tuck' (stay open).
  joints      naive: name/normalised-range linear map, per joint.
              opt:   fingertip-position least squares over the 6 Revo2 actuators (coupled distal
                     joints included through the model's equality constraints), with
                     thumb->finger vector terms (dex-retargeting "vector" style).
              chain: grasp-synergy correspondence: the Dex3 command is projected onto the Dex3
                     aperture chain (configs/grasp_postures.json; 8 cm -> 0.5 cm thumb-finger
                     aperture) and the Revo2 command is the Revo2 chain posture at the same
                     progress (squeeze past the chain end carried over in radians).
  contacts    Dex3 thumb/index/middle tip touch <- Revo2 thumb/index/max(middle, ring, pinky).
  obs (inv.)  Revo2 state -> the Dex3 observation the source policy expects: hand joints by the
              inverse map (naive: inverse linear map; opt: least squares of Dex3 fingertips onto
              the measured Revo2 fingertips), Dex3 fingertip features by Dex3 forward kinematics
              of that configuration, palm-relative features re-expressed in the virtual palm frame.
  actions     Dex3 action -> Revo2 action every control step (50 Hz); the env's actuator
              velocity limits apply as for every policy.
"""
from __future__ import annotations

import mujoco
import numpy as np
from scipy.optimize import least_squares

from envs.handover import CONTROL_DT, MAX_DPOS, MAX_DROT, SIDES, HandoverEnv

# naive joint correspondence (Revo2 actuator <- Dex3 actuators, averaged over normalised range)
# Dex3 actuator order: thumb_0 (rotation), thumb_1, thumb_2, index_0, index_1, middle_0, middle_1
NAIVE_MAP = {
    "thumb_metacarpal": [0],        # thumb rotation / opposition
    "thumb_proximal": [1, 2],       # thumb flexion (Dex3 thumb_2 flexes negative: sign handled below)
    "index_proximal": [3, 4],
    "middle_proximal": [5, 6],
    "ring_proximal": [5, 6],        # follow the middle finger
    "pinky_proximal": [5, 6],
}


class HandKin:
    """Palm-frame fingertip forward kinematics for one hand model (respects joint couplings)."""

    def __init__(self, env: HandoverEnv):
        self.env, self.m = env, env.model
        self.d = mujoco.MjData(self.m)
        self.eqs = [(self.m.jnt_qposadr[self.m.eq_obj1id[e]], self.m.jnt_qposadr[self.m.eq_obj2id[e]],
                     self.m.eq_data[e][:2]) for e in range(self.m.neq) if self.m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT]
        mujoco.mj_kinematics(self.m, self.d)
        self.lo = {s: self.m.actuator_ctrlrange[env.hand_act[s]][:, 0] for s in SIDES}
        self.hi = {s: self.m.actuator_ctrlrange[env.hand_act[s]][:, 1] for s in SIDES}

    def tips(self, side: str, q: np.ndarray) -> np.ndarray:
        d = self.d
        d.qpos[self.env.hand_qadr[side]] = q
        for dep, src, (off, mult) in self.eqs:
            d.qpos[dep] = off + mult * d.qpos[src]
        mujoco.mj_kinematics(self.m, d)
        pp = d.site_xpos[self.env.palm_sid[side]]
        R = d.site_xmat[self.env.palm_sid[side]].reshape(3, 3)
        return np.array([R.T @ (d.site_xpos[t] - pp) for t in self.env.tip_sid[side]])

    def norm(self, side, q):
        return (np.asarray(q) - self.lo[side]) / (self.hi[side] - self.lo[side])

    def denorm(self, side, u):
        return self.lo[side] + np.clip(u, 0, 1) * (self.hi[side] - self.lo[side])


def _vec_residual(tips, tgt, w_pos, w_vec):
    r = [w_pos[:, None] * (tips - tgt)]
    if w_vec > 0:                      # thumb -> finger vectors (opposition geometry)
        r.append(w_vec * ((tips[1:3] - tips[0]) - (tgt[1:3] - tgt[0])))
    return np.concatenate([x.ravel() for x in r])


def chain_project(chain: list[np.ndarray], q: np.ndarray) -> tuple[float, float]:
    """Project q onto a posture chain: (progress in links, squeeze past the last posture along
    the last link's direction, in rad)."""
    best_e, best_k = 1e9, 0.0
    for i in range(len(chain) - 1):
        d = chain[i + 1] - chain[i]
        u = float(np.clip((q - chain[i]) @ d / (d @ d), 0.0, 1.0))
        e = float(np.linalg.norm(chain[i] + u * d - q))
        if e < best_e:
            best_e, best_k = e, i + u
    d = chain[-1] - chain[-2]
    sq = max(0.0, float((q - chain[-1]) @ d / np.linalg.norm(d))) if best_k >= len(chain) - 1.001 else 0.0
    return best_k, sq


def chain_point(chain: list[np.ndarray], k: float, sq: float = 0.0) -> np.ndarray:
    k = float(np.clip(k, 0, len(chain) - 1))
    i = min(int(k), len(chain) - 2)
    q = chain[i] + (k - i) * (chain[i + 1] - chain[i])
    if sq > 0:
        d = chain[-1] - chain[-2]
        q = q + sq * d / np.linalg.norm(d)
    return q


class Retargeter:
    def __init__(self, env_tgt: HandoverEnv, mode: str = "opt", rp: str = "follow", depth_offset: float | None = None,
                 contact_aware: bool = False, grip_offset: float = 0.0, palm_offset=None,
                 hold_offset=None, held_object: bool = False, echo_free: bool = False, grasp_frame: bool = False,
                 hold_frame: str = "configs/dex3_hold_frame.json"):
        import json, pathlib
        assert env_tgt.hand == "revo2"
        self.env = env_tgt
        self.src_env = HandoverEnv("dex3")          # kinematics + observation layout of the source robot
        self.kt, self.ks = HandKin(env_tgt), HandKin(self.src_env)
        self.mode, self.rp = mode, rp
        # contact-aware inverse map (chain): while the Revo2 hand holds the object, the source policy
        # is shown a closed Dex3 hand. Dex3 fingers reach the chain end on the bar (measured progress
        # 7.8-8.0 of 8) and the policy learned to squeeze and lift on that cue; Revo2 fingers stall on
        # the bar at about 6, so a pure joint-state map never shows the cue and the policy keeps closing.
        self.contact_aware = contact_aware
        # chain option: extra squeeze (rad, along the Revo2 chain's last link) added once the source
        # command reaches the end of its chain; a static grip calibration between the two hands
        self.grip_offset = grip_offset
        import json, pathlib
        post = json.loads((pathlib.Path(__file__).resolve().parents[1] / "configs" / "grasp_postures.json").read_text())
        if depth_offset is None:      # grasp-frame correspondence: difference of the aperture-grasp depths
            depth_offset = 0.0 if mode == "naive" else \
                post["dex3"]["right"]["aperture"]["depth"] - post["revo2"]["right"]["aperture"]["depth"]
        self.chain = {h: {s: [np.array(c["q"]) for c in post[h][s]["aperture"]["chain"]] for s in SIDES}
                      for h in ("dex3", "revo2")}
        # virtual Dex3 palm -> Revo2 palm offset, in each palm frame (the left palm frame is mirrored:
        # its depth axis is -y)
        self.off = {"right": np.array([0.0, depth_offset, 0.0]), "left": np.array([0.0, -depth_offset, 0.0])}
        # held-object correspondence: while exactly one hand holds the object, report the object at the
        # pose a Dex3 hand holds it in (palm-frame pose calibrated from Dex3 source rollouts only,
        # configs/dex3_hold_frame.json). Revo2's opposed thumb twists the bar 30-55 deg in the grip; the
        # source policy steers the carry from the object pose and would keep correcting that twist.
        self.held = None
        # grasp-frame virtual palm: when a hand closes on the object, freeze the transform between the
        # real Revo2 palm and the palm of a Dex3 hand holding this object at the Dex3 canonical pose;
        # while holding, the source sees (and steers) that virtual palm, and the object pose stays true
        self.grasp_frame = grasp_frame
        self.gf = {s: None for s in SIDES}
        if held_object or grasp_frame:
            hf = json.loads((pathlib.Path(__file__).resolve().parents[1] / hold_frame).read_text())   # per-source calibration
            self.held = {s: (np.array(hf[s]["pos"]), np.array(hf[s]["rot"])) for s in SIDES}
            self.held_q = {s: np.array(hf[s]["hand_q"]) for s in SIDES}
        # free-space hand state: with no fingertip contact a position-servoed Dex3 hand sits at its
        # (rate-limited) command, so report that instead of the chain round trip, which drops the
        # off-chain components of the source's pre-shapes
        self.echo_free = echo_free
        self.q_echo = {s: None for s in SIDES}
        # hold-frame offset: where each hand actually holds the bar differs from the pre-grasp aperture
        # centre (Revo2's opposition grip pulls the bar ~2 cm); used for observations while holding
        self.hold_off = None
        if hold_offset is not None:
            x, y, z = hold_offset
            self.hold_off = {"right": np.array([x, y, z]), "left": np.array([x, -y, z])}
        if palm_offset is not None:   # full grasp-frame offset (right palm frame, m); the left frame is mirrored in y
            x, y, z = palm_offset
            self.off = {"right": np.array([x, y, z]), "left": np.array([x, -y, z])}
        self.Lt, self.Ls = env_tgt.obs_layout(), self.src_env.obs_layout()
        self.src_dim = self.Ls["phase_clock"].stop
        names_t = [env_tgt.model.actuator(a).name for a in env_tgt.hand_act["right"]]
        self.naive_idx = [NAIVE_MAP[n.replace("act_right_", "").replace("_joint", "")] for n in names_t]
        self.reset()

    def reset(self):
        self.q_echo = {s: None for s in SIDES}
        self.gf = {s: None for s in SIDES}
        self.q_src = {s: np.zeros(7) for s in SIDES}       # warm starts
        self.q_tgt = {s: np.zeros(6) for s in SIDES}
        self.des = {s: None for s in SIDES}

    # ------------------------------------------------------------------ joint maps
    def _src_u(self, s, q_src):
        u = self.ks.norm(s, q_src)
        u[2] = 1.0 - u[2]                                  # Dex3 thumb_2 flexes toward its lower limit
        return u

    def fwd_hand(self, s: str, q_src: np.ndarray) -> np.ndarray:
        """Dex3 hand joint targets -> Revo2 hand joint targets."""
        tgt = self.ks.tips(s, q_src) - self.off[s]                     # Dex3 tips, in the Revo2 palm frame
        if self.mode == "chain":
            k, sq = chain_project(self.chain["dex3"][s], q_src)
            if self.grip_offset and k >= len(self.chain["dex3"][s]) - 1.001:
                sq = sq + self.grip_offset
            q = np.clip(chain_point(self.chain["revo2"][s], k, sq), self.kt.lo[s], self.kt.hi[s])
            des = self.kt.tips(s, q)
            des[:3] = tgt
            self.des[s] = des
            return q
        if self.mode == "naive":
            u = self._src_u(s, q_src)
            q = self.kt.denorm(s, np.array([u[i].mean() for i in self.naive_idx]))
            des = self.kt.tips(s, q)
            des[:3] = tgt
            self.des[s] = des
            return q
        w = np.array([2.0, 1.0, 1.0])
        lo, hi = self.kt.lo[s], self.kt.hi[s]

        def res(q):
            t = self.kt.tips(s, q)
            r = _vec_residual(t[:3], tgt, w, 1.0)
            if self.rp == "follow":                          # ring/pinky flex like the middle finger
                r = np.concatenate([r, [0.3 * (q[4] - q[3]), 0.3 * (q[5] - q[3])]])
            else:                                            # tucked: stay at the open posture
                r = np.concatenate([r, [0.3 * (q[4] - lo[4]), 0.3 * (q[5] - lo[5])]])
            return r
        q0 = np.clip(self.q_tgt[s], lo, hi)
        sol = least_squares(res, q0, bounds=(lo, hi), diff_step=1e-3, max_nfev=40, xtol=1e-6)
        self.q_tgt[s] = sol.x
        tips = self.kt.tips(s, sol.x)
        des = tips.copy()
        des[:3] = tgt
        self.des[s] = des
        return sol.x

    def inv_hand(self, s: str, q_tgt: np.ndarray) -> np.ndarray:
        """Measured Revo2 hand joints -> the Dex3 hand configuration shown to the source policy."""
        if self.mode == "chain":
            k, sq = chain_project(self.chain["revo2"][s], q_tgt)
            if self.contact_aware and self.env.holding(s):
                if self.held is not None:     # measured Dex3 posture while holding (calibration)
                    return self.held_q[s].copy()
                k = len(self.chain["dex3"][s]) - 1
            return np.clip(chain_point(self.chain["dex3"][s], k, sq), self.ks.lo[s], self.ks.hi[s])
        if self.mode == "naive":
            u = self.kt.norm(s, q_tgt)
            us = np.zeros(7)
            cnt = np.zeros(7)
            for j, idx in enumerate(self.naive_idx[:4]):      # thumb x2, index, middle define Dex3 joints
                for i in idx:
                    us[i] += u[j]; cnt[i] += 1
            us = us / np.maximum(cnt, 1)
            us[2] = 1.0 - us[2]
            return self.ks.denorm(s, us)
        tgt = self.kt.tips(s, q_tgt)[:3] + self.off[s]
        lo, hi = self.ks.lo[s], self.ks.hi[s]
        sol = least_squares(lambda q: _vec_residual(self.ks.tips(s, q), tgt, np.array([2.0, 1.0, 1.0]), 1.0),
                            np.clip(self.q_src[s], lo, hi), bounds=(lo, hi), diff_step=1e-3, max_nfev=40, xtol=1e-6)
        self.q_src[s] = sol.x
        return sol.x

    # ------------------------------------------------------------------ obs / action
    def obs_to_source(self, obs: np.ndarray) -> np.ndarray:
        env, Lt, Ls = self.env, self.Lt, self.Ls
        out = np.zeros(self.src_dim, np.float32)
        for k in ("obj_pos", "obj_rot", "obj_vel", "target", "handover", "flags", "obj_extents", "phase", "phase_clock"):
            out[Ls[k]] = obs[Lt[k]]
        for s in SIDES:
            for k in ("arm_q", "arm_qd", "palm_rot", "target_drot"):
                out[Ls[f"{s}_{k}"]] = obs[Lt[f"{s}_{k}"]]
            pp, R = env.palm_pose(s)
            tp, tR = env.palm_target[s]
            off = self.off[s]
            if self.hold_off is not None and self.env.holding(s):
                off = self.hold_off[s]       # grip-frame correspondence while the object is held
            if self.grasp_frame:
                if env.holding(s):
                    if self.gf[s] is None:
                        po, Ro = env.obj_pose()
                        pos_c, R_c = self.held[s]
                        R_v = Ro @ R_c.T                         # Dex3 palm holding this object canonically
                        p_v = po - R_v @ pos_c
                        self.gf[s] = (R.T @ R_v, R.T @ (pp - p_v))   # (virtual-in-real rotation, offset in real frame)
                    Dv, off = self.gf[s]
                    out[Ls[f"{s}_palm_rot"]] = (R @ Dv)[:, :2].T.flatten()
                else:
                    self.gf[s] = None
            ro = R @ off
            out[Ls[f"{s}_palm_pos"]] = pp - ro                                       # virtual palm
            out[Ls[f"{s}_target_dpos"]] = 10.0 * ((tp - tR @ off) - (pp - ro))
            if self.grasp_frame and self.gf[s] is not None:
                po, _ = env.obj_pose()
                out[Ls[f"{s}_obj_in_palm"]] = (R @ self.gf[s][0]).T @ (po - (pp - ro))
            else:
                out[Ls[f"{s}_obj_in_palm"]] = obs[Lt[f"{s}_obj_in_palm"]] + off
            q_t = env.data.qpos[env.hand_qadr[s]]
            q_s = self.inv_hand(s, q_t)
            if self.echo_free and self.q_echo[s] is None:
                self.q_echo[s] = q_s.copy()
            touch = obs[Lt[f"{s}_touch"]]
            if self.echo_free and self.q_echo[s] is not None and not np.any(touch > 0):
                q_s = self.q_echo[s].copy()
            out[Ls[f"{s}_hand_q"]] = q_s
            out[Ls[f"{s}_tips_in_palm"]] = self.ks.tips(s, q_s).ravel()
            out[Ls[f"{s}_touch"]] = [touch[0], touch[1], touch[2:].max()]
        if self.held is not None and not self.grasp_frame:
            hr, hl = env.holding("right"), env.holding("left")
            if hr != hl:
                s = "right" if hr else "left"
                pos_c, R_c = self.held[s]
                pv = out[Ls[f"{s}_palm_pos"]].astype(np.float64)
                _, R = env.palm_pose(s)
                Ro = R @ R_c
                out[Ls["obj_pos"]] = pv + R @ pos_c
                out[Ls["obj_rot"]] = Ro[:, :2].T.flatten()
                out[Ls[f"{s}_obj_in_palm"]] = pos_c
        return out

    def action_to_target(self, a: np.ndarray) -> np.ndarray:
        env = self.env
        a = np.clip(np.asarray(a, np.float64), -1, 1)
        out = np.zeros(env.action_space.shape)
        ns, nt = 7, env.n_hand
        for i, s in enumerate(SIDES):
            seg = a[i * (6 + ns):(i + 1) * (6 + ns)]
            o = out[i * (6 + nt):(i + 1) * (6 + nt)]
            # palm: the virtual Dex3 palm follows the source action; rotating about the virtual palm
            # moves the Revo2 palm by (dR - I) R o
            _, tR = env.palm_target[s]
            w = seg[3:6]
            qd = np.zeros(4); dR = np.zeros(9)
            mujoco.mju_axisAngle2Quat(qd, w / (np.linalg.norm(w) + 1e-9), MAX_DROT * np.linalg.norm(w))
            mujoco.mju_quat2Mat(dR, qd)
            dR = dR.reshape(3, 3)
            off = self.gf[s][1] if (self.grasp_frame and self.gf[s] is not None) else self.off[s]
            o[:3] = seg[:3] + ((dR - np.eye(3)) @ tR @ off) / MAX_DPOS
            o[3:6] = w
            lo, hi = self.ks.lo[s], self.ks.hi[s]
            q_src = lo + 0.5 * (seg[6:] + 1) * (hi - lo)
            if self.echo_free:              # Dex3 hand ctrl as the source env would rate-limit it
                step = self.src_env.hand_vmax[s] * CONTROL_DT
                qe = self.q_echo[s] if self.q_echo[s] is not None else q_src
                self.q_echo[s] = qe + np.clip(q_src - qe, -step, step)
            q_tgt = self.fwd_hand(s, q_src)
            o[6:] = env.hand_action_from_q(s, q_tgt)
        return np.clip(out, -1, 1).astype(np.float32)


class RetargetAgent:
    """Stage B: frozen Dex3 source policy + retargeting layer, no fine-tuning."""

    def __init__(self, hand, ckpt, mode="opt", rp="follow", depth_offset=None, contact_aware=False, grip_offset=0.0,
                 palm_offset=None, hold_offset=None, held_object=False, echo_free=False, grasp_frame=False,
                 hold_frame="configs/dex3_hold_frame.json", **kw):
        import torch
        from policies.mlp import MLPPolicy
        torch.set_num_threads(1)
        assert hand == "revo2"
        from policies.chunk_dit import load_source
        self.pol = load_source(ckpt)
        assert self.pol.meta["hand"] == "dex3"
        self.kw = dict(mode=mode, rp=rp, depth_offset=depth_offset, contact_aware=contact_aware, grip_offset=grip_offset,
                       palm_offset=palm_offset, hold_offset=hold_offset, held_object=held_object,
                       echo_free=echo_free, grasp_frame=grasp_frame, hold_frame=hold_frame)
        self.rt = None

    def reset(self, env):
        self.env = env
        if self.rt is None:
            self.rt = Retargeter(env, **self.kw)
        self.rt.reset()
        if hasattr(self.pol, "reset"):                    # DiT source: history + action queue per episode
            self.pol.reset(int(getattr(self, "seed", 0)))

    def act(self, obs):
        return self.rt.action_to_target(self.pol.act(self.rt.obs_to_source(obs)))

    def desired_tips(self, side):
        return self.rt.des[side]


class HybridAgent(RetargetAgent):
    """Diagnostic only (never a reported stage): Stage B with one channel taken from the Revo2 scripted
    controller. channel_from_expert = "hand" (source drives the palms, expert the fingers) or "palm"."""

    def __init__(self, hand, ckpt, channel_from_expert="hand", **kw):
        super().__init__(hand, ckpt, **kw)
        self.which = channel_from_expert

    def reset(self, env):
        from policies.expert import HandoverExpert
        super().reset(env)
        self.ex = HandoverExpert(env)
        self.ex.reset()

    def act(self, obs):
        a = super().act(obs)
        e = self.ex.act()
        n = self.env.n_hand
        for o in (0, 6 + n):
            sl = slice(o + 6, o + 6 + n) if self.which == "hand" else slice(o, o + 6)
            a[sl] = e[sl]
        return a


STAGE_AGENTS = {"retarget": RetargetAgent, "hybrid": HybridAgent}      # picked up by scripts/eval_policy.py
