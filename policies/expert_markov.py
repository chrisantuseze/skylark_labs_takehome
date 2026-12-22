"""Markovian (memoryless) handover expert: every label is a function of the current state.

Why: the original HandoverExpert (policies/expert.py) keeps a per-hand stage machine with
timers, retry counters and a lift reference. When the DAgger student drives, that hidden
state lags the scene (e.g. the left hand is told to keep waiting after the student has
already released with the right), so the labels on student-visited states are inconsistent
and DAgger degrades the student (DEVIATIONS.md L12).

Here each hand's stage is re-derived at every step from quantities the policy also observes:
the task phase and time in phase (env.phase, env.phase_t), contact/holding flags, palm and
object poses, and the hand's measured closing progress along the posture chain. The goals,
grasp geometry and posture chains are those of HandoverExpert.

Closing is a function of the hand state too: the command leads the measured chain progress
by `lead` links, and once the hand holds the object it is the fully squeezed posture.
"""
from __future__ import annotations

import numpy as np

from envs.handover import GRASP_OFFSET, PHASES, SIDES
from policies.expert import HandoverExpert, RELEASE_AFTER_STEPS, rot_err, rot_z, yaw_of


class MarkovExpert(HandoverExpert):
    lead = 1.0            # closing command leads the measured chain progress (links)
    tol_close = 0.008     # palm within this of the grasp pose -> close (m)
    tol_rot = 0.12
    release_after = 35    # right releases this many steps into both_hold (left squeeze built up)

    def __init__(self, env, params=None, rng=None):
        super().__init__(env, params, rng)
        # calibrate the thumb-to-fingers aperture of every chain posture (monotone along the chain);
        # closing progress is read from the measured fingertips, not by projecting joint angles
        # onto the chain (that projection jumps between links and briefly re-opened the hand)
        import mujoco
        m = env.model
        d = mujoco.MjData(m)
        self.ap_cal = {}
        for s in SIDES:
            vals = []
            for c in self.chain[s]:
                d.qpos[env.hand_qadr[s]] = c
                mujoco.mj_kinematics(m, d)
                vals.append(self._aperture(s, d))
            self.ap_cal[s] = np.array(vals)

    def _aperture(self, s, d=None):
        d = self.env.data if d is None else d
        tips = [d.site_xpos[i] for i in self.env.tip_sid[s]]
        return float(np.linalg.norm(tips[0] - np.mean(tips[1:], axis=0)))

    def chain_progress(self, s, q=None):
        cal = self.ap_cal[s]                                   # decreasing along the chain
        return float(np.interp(-self._aperture(s), -cal, np.arange(len(cal))))

    def reset(self):
        super().reset()
        self.stage = {"right": "approach", "left": "wait"}      # diagnostic only, recomputed each step

    # --------------------------------------------------------------- helpers
    def _n_links(self, s):
        return len(self.chain[s]) - 1


    commit_k = 2.0       # closing progress past which the command is the full squeeze
    squeeze_steps = 25   # steps after the grasp phase starts (holding detected) before moving on;
                         # the phase clock is observed, so this stays a function of the observation

    def _grip(self, s):
        """Holding, robust to one-step contact flicker: holding, or touching with the hand closed."""
        return self.env.holding(s) or (self.env.touching(s) and self.chain_progress(s) >= 1.5)

    def _hand_cmd(self, s, mode):
        """mode: 'open' | 'close' (lead the measured progress; full squeeze once holding)."""
        if mode == "open":
            return self.chain[s][0]
        if self._grip(s) or self.chain_progress(s) >= self.commit_k:
            k = 10**6                     # committed: full squeeze (immune to contact flicker)
        else:
            k = (self.chain_progress(s) + self.lead) * self.p.link_steps
        return self.hand_q(s, int(round(k)))

    def _seek(self, s, g, Rg, approach_ok=True):
        """Approach -> descend -> close toward grasp pose (g, Rg), decided from the state."""
        env = self.env
        pp, R = env.palm_pose(s)
        above = g + [0, 0, self.p.approach_h]
        e_rot = np.linalg.norm(rot_err(Rg, R))
        prog = self.chain_progress(s)
        at_goal = np.linalg.norm(g - pp) < self.tol_close and e_rot < self.tol_rot
        touching = env.touching(s)
        # failed grasp: hand (nearly) closed but not holding -> open while rising
        dist = np.linalg.norm(g - pp)
        # failed grasp: hand (nearly) closed without holding, or pushed far off the grasp pose
        if prog > 1.0 and not self._grip(s) and (prog >= self._n_links(s) - 0.3 or dist > 0.025):
            return (pp + [0, 0, 0.02], Rg), "open", "regrasp"
        if at_goal or prog > 1.0 or (touching and dist < 0.02):
            return (g, Rg), "close", "close"
        aligned_xy = np.linalg.norm((pp - g)[:2]) < 0.012 and e_rot < 0.15 and pp[2] > g[2] - 0.005
        if aligned_xy:
            return (g, Rg), "open", "descend"
        return self._approach_goal(s, above, Rg), "open", "approach"

    # ----------------------------------------------------------------- policy
    def act(self) -> np.ndarray:
        env = self.env
        obj, Ro = env.obj_pose()
        hp = env.data.site_xpos[env.handover_sid] + np.array(self.p.handover_jitter)
        P, pt = PHASES[env.phase], env.phase_t
        z0 = env.lift_z0
        goals, hands = {}, {}

        # ---------------- right hand
        s = "right"
        tgt, R_t = env.palm_target[s]
        pp, _ = env.palm_pose(s)
        hr = self._grip(s)
        if P == "release_R" and self.chain_progress(s) > 1.5 and pt < 25:
            goal, hand, st = (tgt, R_t), "open", "release"          # open fully before moving away
        elif P in ("release_R", "place", "done") or (P == "both_hold" and not hr and not env.touching(s)):
            # retreat: first up and back, clear of the object, then to the start pose
            near = pp[2] < obj[2] + 0.12 and np.linalg.norm((pp - obj)[:2]) < 0.15
            goal = ((pp + [0, -0.02, 0.04]) if near else self.start[s], self.R0[s])
            hand, st = "open", "retreat"
        elif P == "both_hold":
            if self._grip("left") and pt >= self.release_after:
                goal, hand, st = (tgt, R_t), "open", "release"
            else:
                goal, hand, st = (tgt, R_t), "close", "hold"
        elif hr and (P == "lift" or obj[2] > z0 + 0.01):
            # carry: straight up first, then the object centre to the handover point
            obj_goal = obj + [0, 0, 0.06] if obj[2] < z0 + 0.05 else hp
            if np.linalg.norm(obj - hp) < 0.015:
                goal, st = (tgt, R_t), "hold"
            else:
                goal, st = (pp + (obj_goal - obj), rot_z(-yaw_of(Ro) * 0.2) @ R_t), "lift"
            hand = "close"
        elif hr and P == "grasp_R" and pt >= self.squeeze_steps:
            goal, hand, st = (pp + [0, 0, 0.03], R_t), "close", "lift"     # closed on the object: lift
        elif P in ("reach", "grasp_R", "lift"):
            g, Rg = self.grasp_goal(s)
            goal, hand, st = self._seek(s, g, Rg)
        else:
            goal, hand, st = (tgt, R_t), "open", "idle"
        goals[s], hands[s] = goal, hand
        self.stage[s] = st

        # ---------------- left hand
        s = "left"
        tgt, R_t = env.palm_target[s]
        pp, _ = env.palm_pose(s)
        hl = self._grip(s)
        g, Rg = self.grasp_goal(s)
        hp_grasp = hp + np.array([self.p.dx - self.xc, GRASP_OFFSET, self.depth + self.p.ddz])
        if P in ("reach", "grasp_R") or (P == "lift" and not env.touching("right")):
            goal, hand, st = (self.start[s], self.R0[s]), "open", "wait"
        elif P == "lift":
            near_hp = np.linalg.norm(obj - hp) < 0.03
            engaged = np.linalg.norm(pp - (g + [0, 0, self.p.approach_h])) < 0.03 or \
                np.linalg.norm((pp - g)[:2]) < 0.015
            if near_hp or engaged:
                goal, hand, st = self._seek(s, g, Rg)
            elif obj[2] > z0 + 0.04:
                goal = self._approach_goal(s, hp_grasp + [0, 0, self.p.approach_h], self.R0[s])
                hand, st = "open", "wait"
            else:
                goal, hand, st = (self.start[s], self.R0[s]), "open", "wait"
        elif P == "both_hold":
            if hl and pt >= self.squeeze_steps:
                goal, hand, st = (tgt, R_t), "close", "hold"
            else:
                goal, hand, st = (g, Rg), "close", "close"
        elif P in ("release_R", "place") and hl and not env._obj_table:
            if P == "release_R" and (pt < 20 or env.touching("right")):
                goal, hand, st = (tgt, R_t), "close", "hold"       # let the right fingers clear
            else:
                above = env.target_pos() + [0, 0, 0.03]
                if np.linalg.norm((obj - above)[:2]) > 0.012 and obj[2] > above[2] - 0.01:
                    goal, st = (pp + (above - obj), R_t), "carry"
                else:
                    low = env.target_pos() + [0, 0, 0.002]
                    goal, st = (pp + (low - obj), R_t), "lower"
                hand = "close"
        elif P in ("release_R", "place", "done"):
            # object on the stand (or lost): open, then rise
            if self.chain_progress(s) > 0.5 and env.touching(s):
                goal, hand, st = (tgt, R_t), "open", "release"
            else:
                goal, hand, st = (pp + [0, 0, 0.04], R_t), "open", "retreat"
        else:
            goal, hand, st = (tgt, R_t), "open", "idle"
        goals[s], hands[s] = goal, hand
        self.stage[s] = st
        return self._to_action_m(goals, hands)

    def _to_action_m(self, goals, hands) -> np.ndarray:
        env = self.env
        nh = env.n_hand
        from envs.handover import MAX_DPOS, MAX_DROT
        a = np.zeros(env.action_space.shape)
        for i, s in enumerate(SIDES):
            gp, gR = goals[s]
            tp, tR = env.palm_target[s]
            v = np.zeros(6 + nh)
            v[:3] = np.clip((np.asarray(gp) - tp) / MAX_DPOS, -self.p.speed, self.p.speed)
            v[3:6] = np.clip(rot_err(gR, tR) / MAX_DROT, -self.p.speed, self.p.speed)
            v[6:] = env.hand_action_from_q(s, self._hand_cmd(s, hands[s]))
            a[i * (6 + nh):(i + 1) * (6 + nh)] = v
        return a.astype(np.float32)
