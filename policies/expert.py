"""Privileged scripted expert for the bimanual handover (Stage 0 demonstrations + DAgger labels).

Closed-loop: every step it reads the simulator state (object pose, palm poses, contact flags)
and its own per-hand stage, then outputs an action in the env's native action space. Stage
transitions are triggered by state conditions (positions reached, grasp detected), with
timeouts and re-grasp as fall-backs. Because of this it can label states it did not visit
itself, which DAgger needs.

Grasp: an aperture grasp from above (configs/grasp_postures.json, "aperture"): the hand is
opened to an 8 cm thumb-finger aperture at 8.5 cm depth below the palm, lowered so the bar
lies inside it (fingers in front, thumb behind), then closed along a precomputed chain of
postures (8 cm -> 0.5 cm aperture at constant depth) and squeezed slightly past the end.

Right hand:  approach -> descend -> close -> lift (carry object to handover point) -> hold
             -> release -> retreat
Left hand:   wait -> approach -> descend -> close -> hold -> carry (to above target)
             -> lower -> release -> retreat
"""
from __future__ import annotations

import dataclasses
import json
import pathlib

import mujoco
import numpy as np

from envs.handover import CONTROL_DT, GRASP_OFFSET, MAX_DPOS, MAX_DROT, SIDES, HandoverEnv

ROOT = pathlib.Path(__file__).resolve().parents[1]


@dataclasses.dataclass
class ExpertParams:
    dx: float = 0.005          # aperture centre offset from the grasp point, along the bar's normal (m)
    ddz: float = -0.01         # extra palm height relative to the aperture depth (m; <0 = deeper)
    squeeze: float = 0.15      # extrapolation past the last chain posture (rad, along its direction)
    link_steps: int = 6        # control steps per chain link while closing
    approach_h: float = 0.07   # pre-grasp height above the grasp pose (m)
    speed: float = 0.6         # fraction of MAX_DPOS / MAX_DROT used
    handover_jitter: tuple = (0.0, 0.0, 0.0)

    @classmethod
    def for_object(cls, obj: str, hand: str = "dex3") -> "ExpertParams":
        """Nominal per-object grasp parameters (privileged: the expert knows the object)."""
        dx, ddz, sq = _grasp_table(hand, obj)["nominal"]
        return cls(dx=dx, ddz=ddz, squeeze=sq)

    @classmethod
    def sample(cls, rng: np.random.Generator, obj: str = "_default", hand: str = "dex3") -> "ExpertParams":
        """Demonstration diversity: jitter around the object's nominal grasp, random speeds."""
        g = _grasp_table(hand, obj)
        dx, ddz, sq = g["nominal"]
        jx, jz, js = g["jitter"]
        return cls(dx=dx + rng.uniform(-jx, jx), ddz=ddz + rng.uniform(-jz, jz),
                   squeeze=max(0.0, sq + rng.uniform(-js, js)),
                   link_steps=int(rng.integers(5, 9)), approach_h=rng.uniform(0.06, 0.08),
                   speed=rng.uniform(0.5, 0.7), handover_jitter=tuple(rng.uniform(-0.01, 0.01, 3)))


RELEASE_AFTER_STEPS = 15   # right-hand release: steps into the both-hold phase (0.3 s)

# Per-object grasp parameters (dx, ddz, squeeze) from expert sweeps under the training
# randomisation (results/expert_sweep.md); jitter = half-width of the demo sampling range.
# Squeeze raised by 0.2 rad after the rotation anti-windup fix: most remaining failures were the
# bar slipping in the left hand after the right released (expert 86.7% -> 93.8%; median peak
# contact force 11.6 N, below the 15 N excess-force threshold; +0.45 gave 95.4% at 14.2 N).
OBJ_GRASP = {
    "bar":       dict(nominal=(0.005, -0.01, 0.35), jitter=(0.003, 0.004, 0.1)),
    "plank":     dict(nominal=(0.0, -0.01, 0.4), jitter=(0.003, 0.004, 0.1)),
    "rod":       dict(nominal=(0.005, -0.02, 0.35), jitter=(0.002, 0.002, 0.1)),
    "thick_rod": dict(nominal=(0.005, -0.02, 0.35), jitter=(0.002, 0.002, 0.1)),
    "_default":  dict(nominal=(0.005, -0.015, 0.35), jitter=(0.002, 0.002, 0.1)),
}


# Revo2 (reference controller only; never used to train the Revo2 policy's base): one setting for
# all objects from a sweep with the opposition aperture chain (32 episodes per setting; 84% at the
# best setting vs 0% with the Dex3 settings).
HAND_GRASP = {"revo2": dict(nominal=(0.0, -0.02, 0.5), jitter=(0.003, 0.004, 0.1))}


def _grasp_table(hand: str, obj: str) -> dict:
    return HAND_GRASP.get(hand) or OBJ_GRASP.get(obj, OBJ_GRASP["_default"])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rot_err(R_goal: np.ndarray, R: np.ndarray) -> np.ndarray:
    q = np.zeros(4); mujoco.mju_mat2Quat(q, (R_goal @ R.T).flatten())
    v = np.zeros(3); mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def yaw_of(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


class HandoverExpert:
    def __init__(self, env: HandoverEnv, params: ExpertParams | None = None,
                 rng: np.random.Generator | None = None):
        """params: fixed parameters; else per-object nominal parameters, or (with rng)
        per-object parameters re-sampled at every reset()."""
        self.env = env
        self.fixed, self.rng = params, rng
        self.p = params or ExpertParams()
        post = json.loads((ROOT / "configs" / "grasp_postures.json").read_text())[env.hand]
        ap = post["right"]["aperture"]
        self.depth, self.xc = ap["depth"], ap["xc"]
        self.chain = {s: [np.array(c["q"]) for c in post[s]["aperture"]["chain"]] for s in SIDES}
        self.lim = {s: env.model.actuator_ctrlrange[env.hand_act[s]].T for s in SIDES}
        self.reset()

    def reset(self):
        env = self.env
        if self.fixed is None:
            self.p = (ExpertParams.sample(self.rng, env.obj, env.hand) if self.rng is not None
                      else ExpertParams.for_object(env.obj, env.hand))
        self.stage = {"right": "approach", "left": "wait"}
        self.t_stage = {"right": 0, "left": 0}
        self.retries = {"right": 0, "left": 0}
        self.R0 = {s: env.palm_target[s][1].copy() for s in SIDES}    # palm-down start orientation
        self.start = {s: env.palm_target[s][0].copy() for s in SIDES}
        self.hold_count = {s: 0 for s in SIDES}
        self.lift_ref = None

    # ------------------------------------------------------------------ geometry
    def grasp_frame(self) -> tuple[np.ndarray, np.ndarray]:
        """Rotation taking world y onto the object's long axis (pointing to +y), minimal, so it
        carries the object's yaw *and* pitch (a sagging bar in the other hand is grasped along
        its actual axis)."""
        obj, Ro = self.env.obj_pose()
        a = Ro[:, 1] if Ro[1, 1] >= 0 else -Ro[:, 1]
        y = np.array([0.0, 1.0, 0.0])
        v, c = np.cross(y, a), float(y @ a)
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return obj, np.eye(3) + K + K @ K / (1.0 + c)

    def grasp_goal(self, s: str) -> tuple[np.ndarray, np.ndarray]:
        obj, Ra = self.grasp_frame()
        sign = -1.0 if s == "right" else 1.0
        gp = obj + Ra @ np.array([0.0, sign * GRASP_OFFSET, 0.0])
        # aperture centre dx along the bar's normal, palm `depth` above the bar along the tilted vertical
        return gp + Ra @ np.array([self.p.dx - self.xc, 0.0, self.depth + self.p.ddz]), Ra @ self.R0[s]

    def chain_progress(self, s: str, q: np.ndarray | None = None) -> float:
        """Closing progress of the hand (measured joint positions by default) along the posture
        chain, in chain-link units (0 = fully open aperture, len-1 = fully closed)."""
        ch = self.chain[s]
        q = self.env.data.qpos[self.env.hand_qadr[s]] if q is None else q
        best_e, best_k = 1e9, 0.0
        for i in range(len(ch) - 1):
            d = ch[i + 1] - ch[i]
            u = float(np.clip((q - ch[i]) @ d / (d @ d), 0.0, 1.0))
            e = float(np.linalg.norm(ch[i] + u * d - q))
            if e < best_e:
                best_e, best_k = e, i + u
        return best_k

    def hand_q(self, s: str, t_close: int | None) -> np.ndarray:
        """Open aperture when t_close is None, else the posture t_close steps into closing.
        State-aware: while closing or holding, the command is never more open than the hand
        already is (a timer-only command told a hand the student had closed early to re-open,
        which poisoned DAgger labels: 24.5% of holding steps under student roll-in)."""
        ch = self.chain[s]
        if t_close is None:
            return ch[0]
        k = max(t_close / self.p.link_steps, self.chain_progress(s))
        if k < len(ch) - 1:
            i = int(k)
            return ch[i] + (k - i) * (ch[i + 1] - ch[i])
        d = ch[-1] - ch[-2]
        frac = min(1.0, (k - len(ch) + 1) / 2)          # ramp the squeeze in over 2 links
        return np.clip(ch[-1] + frac * self.p.squeeze * d / np.linalg.norm(d), *self.lim[s])

    def closed_steps(self) -> int:
        return int(self.p.link_steps * (len(self.chain["right"]) + 1))

    def _resync(self, obj):
        """Re-derive the stage from the state when another controller (the DAgger student) has
        moved the task ahead of the expert's stage machine, so labels stay a function of state."""
        env = self.env
        for s in SIDES:
            st = self.stage[s]
            if st in ("approach", "descend") and env.holding(s) and \
                    (s == "right" or self.stage["right"] in ("hold", "lift")):
                self._set(s, "close")
                self.t_stage[s] = self.closed_steps()          # closing is done: confirm the hold
        if self.stage["right"] in ("approach", "descend", "close") and env.holding("right") \
                and self.lift_ref is None and self.hold_count["right"] >= 5:
            z0 = env.lift_z0
            if obj[2] > z0 + 0.03:                              # student already lifted it
                self._set("right", "lift")
                self.lift_ref = (env.palm_pose("right")[0].copy(), np.array([obj[0], obj[1], z0]))

    def _set(self, s, stage):
        self.stage[s] = stage
        self.t_stage[s] = 0

    # ------------------------------------------------------------------ policy
    def act(self) -> np.ndarray:
        env = self.env
        obj, Ro = env.obj_pose()
        hp = env.data.site_xpos[env.handover_sid] + np.array(self.p.handover_jitter)
        goals = {}
        for s in SIDES:
            self.t_stage[s] += 1
            self.hold_count[s] = self.hold_count[s] + 1 if env.holding(s) else 0
        self._resync(obj)
        tclose = {}
        # ---------------- right hand
        s, st, t = "right", self.stage["right"], self.t_stage["right"]
        tgt, R_t = env.palm_target[s]
        g, Rg = self.grasp_goal(s)
        close = False
        if st == "approach":
            goal = self._approach_goal(s, g + [0, 0, self.p.approach_h], Rg)
            if self._reached(s, (g + [0, 0, self.p.approach_h], Rg), 0.01, 0.1) or t > 150:
                self._set(s, "descend")
        elif st == "descend":
            goal = (g, Rg)
            if self._reached(s, goal, 0.006, 0.08) or t > 75:
                self._set(s, "close")
        elif st == "close":
            goal, close = (g, Rg), True
            tclose[s] = t
            if t > self.closed_steps() and self.hold_count[s] >= 5:
                self._set(s, "lift")
                self.lift_ref = (env.palm_pose(s)[0].copy(), obj.copy())
            elif t > self.closed_steps() + 30:  # grasp failed: re-open and retry
                self.retries[s] += 1
                self._set(s, "approach")
        elif st == "lift":
            close = True
            pp, _ = env.palm_pose(s)
            # abort if the palm rose > 3 cm but the object did not follow (lost grasp)
            if self.lift_ref is not None and pp[2] - self.lift_ref[0][2] > 0.03 and \
                    obj[2] - self.lift_ref[1][2] < 0.01:
                self.retries[s] += 1
                self._set(s, "approach")
            # first straight up, then carry the object centre to the handover point
            z0 = self.lift_ref[1][2] if self.lift_ref is not None else obj[2]
            obj_goal = obj + [0, 0, 0.06] if obj[2] < z0 + 0.05 else hp
            _, Rp = env.palm_pose(s)        # relative to the measured palm: no target wind-up
            goal = (pp + (obj_goal - obj), rot_z(-yaw_of(Ro) * 0.2) @ Rp)   # gently de-rotate the bar
            if np.linalg.norm(obj - hp) < 0.015:
                self._set(s, "hold")
        elif st == "hold":
            close = True
            goal = (tgt, R_t)
            # observable trigger (phase + time in phase are in the observation): release once the
            # left hand has finished closing and both hands have held the object for 0.3 s
            from envs.handover import PHASES
            if self.stage["left"] in ("hold", "carry", "lower", "release", "retreat") and \
                    PHASES[env.phase] == "both_hold" and env.phase_t >= RELEASE_AFTER_STEPS:
                self._set(s, "release")
        elif st == "release":
            goal = (tgt, R_t)
            if t > 20:
                self._set(s, "retreat")
        else:  # retreat
            pp, _ = env.palm_pose(s)
            goal = (self.start[s] if t > 25 else pp + [0, -0.02, 0.04], self.R0[s])
        goals[s] = (goal, close)

        # ---------------- left hand
        s, st, t = "left", self.stage["left"], self.t_stage["left"]
        tgt, R_t = env.palm_target[s]
        g, Rg = self.grasp_goal(s)
        close = False
        if st == "wait":
            # pre-position above the handover point as soon as the right hand has lifted the
            # object clear, so the right hand holds the (cantilevered) object for less time
            lifted = self.lift_ref is not None and obj[2] > self.lift_ref[1][2] + 0.04
            if self.stage["right"] in ("hold",) or (self.stage["right"] == "lift" and lifted):
                hp_grasp = hp + np.array([self.p.dx - self.xc, GRASP_OFFSET, self.depth + self.p.ddz])
                goal = self._approach_goal(s, hp_grasp + [0, 0, self.p.approach_h], self.R0[s])
                if self.stage["right"] == "hold" or np.linalg.norm(obj - hp) < 0.03:
                    self._set(s, "approach")
            else:
                goal = (self.start[s], self.R0[s])
        elif st == "approach":
            goal = self._approach_goal(s, g + [0, 0, self.p.approach_h], Rg)
            if self._reached(s, (g + [0, 0, self.p.approach_h], Rg), 0.01, 0.1) or t > 150:
                self._set(s, "descend")
        elif st == "descend":
            goal = (g, Rg)
            if self._reached(s, goal, 0.006, 0.08) or t > 75:
                self._set(s, "close")
        elif st == "close":
            goal, close = (g, Rg), True
            tclose[s] = t
            if t > self.closed_steps() and self.hold_count[s] >= 5:
                self._set(s, "hold")
            elif t > self.closed_steps() + 30:
                self.retries[s] += 1
                self._set(s, "approach")
        elif st == "hold":
            goal, close = (tgt, R_t), True
            if self.stage["right"] == "retreat" and not env.touching("right"):
                self._set(s, "carry")
        elif st == "carry":
            close = True
            pp, _ = env.palm_pose(s)
            obj_goal = env.target_pos() + [0, 0, 0.03]
            goal = (pp + (obj_goal - obj), R_t)
            if np.linalg.norm(obj - obj_goal) < 0.012:
                self._set(s, "lower")
        elif st == "lower":
            close = True
            pp, _ = env.palm_pose(s)
            obj_goal = env.target_pos() + [0, 0, 0.002]
            goal = (pp + (obj_goal - obj), R_t)
            if env._obj_table or t > 60:
                self._set(s, "release")
        elif st == "release":
            goal = (tgt, R_t)
            if t > 20:
                self._set(s, "retreat")
        else:
            pp, _ = env.palm_pose(s)
            goal = (pp + [0, 0, 0.04], R_t)
        goals[s] = (goal, close)
        return self._to_action(goals, tclose)

    def _approach_goal(self, s, above, R):
        """Rise vertically to the approach height before moving horizontally, so the
        pre-shaped fingers (8.5-10 cm below the palm) never sweep through the object."""
        pp, _ = self.env.palm_pose(s)
        if pp[2] < above[2] - 0.015 and np.linalg.norm(pp[:2] - above[:2]) > 0.03:
            return np.array([pp[0], pp[1], above[2]]), R
        return above, R

    def _reached(self, s, goal, tol_p, tol_r) -> bool:
        pp, R = self.env.palm_pose(s)
        return np.linalg.norm(goal[0] - pp) < tol_p and np.linalg.norm(rot_err(goal[1], R)) < tol_r

    def _to_action(self, goals, tclose) -> np.ndarray:
        env = self.env
        nh = env.n_hand
        a = np.zeros(env.action_space.shape)
        for i, s in enumerate(SIDES):
            (gp, gR), close = goals[s]
            tp, tR = env.palm_target[s]
            seg = slice(i * (6 + nh), (i + 1) * (6 + nh))
            v = np.zeros(6 + nh)
            v[:3] = np.clip((np.asarray(gp) - tp) / MAX_DPOS, -self.p.speed, self.p.speed)
            v[3:6] = np.clip(rot_err(gR, tR) / MAX_DROT, -self.p.speed, self.p.speed)
            q = self.hand_q(s, tclose.get(s, 10**6) if close else None)
            v[6:] = env.hand_action_from_q(s, q)
            a[seg] = v
        return a.astype(np.float32)


def rollout(env: HandoverEnv, expert: HandoverExpert, seed: int, config=None, noise: float = 0.0,
            record: bool = False, frames: list | None = None):
    """Run one episode with the expert. With noise > 0, executes noisy actions (DART-style)
    while recording the clean expert label. Returns (info, transitions)."""
    opts = {"config": config} if config is not None else None
    obs, info = env.reset(seed=seed, options=opts)
    expert.reset()
    rng = np.random.default_rng(seed + 10_000)
    traj = []
    done = False
    while not done:
        a = expert.act()
        exec_a = np.clip(a + rng.normal(0, noise, a.shape), -1, 1) if noise > 0 else a
        if record:
            traj.append((obs, a))
        obs, r, term, trunc, info = env.step(exec_a)
        if frames is not None:
            frames.append(env.render())
        done = term or trunc
    info["expert_stage"] = dict(expert.stage)
    info["retries"] = dict(expert.retries)
    return info, traj
