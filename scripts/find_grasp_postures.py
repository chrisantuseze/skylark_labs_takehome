"""Kinematic search for grasp postures (pre-grasp and pinch) for each hand and side.

Right hand:
  pinch    = joint configuration minimising |thumb - index| + |thumb - middle| (fingertips in
             the palm frame); the hand is commanded toward it to close on the object
  pregrasp = fingers nearly straight, thumb tip as close to the palm plane as possible, so the
             open hand can be lowered over an object without the thumb hitting the table
  hook     = pre-shape for a top-down grasp of a thin bar: index/middle tips ~5 cm in front of
             and ~9.5 cm below the palm (fingers pointing down, in front of the bar), thumb
             tucked behind and up. The hand descends with the bar between fingers and thumb, then
             closes toward `pinch`. Without it the curling fingers land on top of the bar.
  aperture = the grasp actually used by the expert: a chain of postures, each with the finger
             tips (mean of index/middle) at (xc + a/2, D) and the thumb tip at (xc - a/2, D) in
             the palm's (forward, depth) plane, for apertures a = 6 cm ... 0.5 cm, thumb opposing
             midway between index and middle. A bar is lowered into the open aperture and the
             hand closes along the chain (fingers in front, thumb behind). Each link of the chain
             is refined from the previous one, so joint-space interpolation along it is smooth.
             D = 8.5 cm for Dex3; for Revo2 the deepest reachable D is ~5.5 cm (shorter fingers).
Left hand: exact joint mirror of the right posture, q_left = MIRROR_SIGN * q_right. For Dex3 the
           left joint ranges are the right ranges negated except thumb_0. The fingertip error
           of this rule against the geometric mirror is measured and stored (Dex3: ~4 mm max,
           from small left/right asymmetries in Unitree's meshes).

Usage: python scripts/find_grasp_postures.py -> configs/grasp_postures.json
"""
import json
import pathlib
import sys

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from envs.handover import HandoverEnv  # noqa: E402

MIRROR = np.diag([1.0, -1.0, 1.0])     # right palm frame -> left palm frame
APERTURE_DEPTH = {"dex3": 0.085, "revo2": 0.075}
# Revo2 (Dec 22): the first search used 0.055 and all four fingers, warm-started from one random
# start; it converged to a thumb 9 cm lateral to the fingers (no opposition; Stage B 'chain'
# could not lift). Revo2 now uses index+middle for the aperture (ring/pinky follow the middle),
# a stronger lateral-centring weight and a second start with the thumb metacarpal fully rotated,
# which opposes the thumb under the palm. The pinch is diagonal (thumb tip ~9 cm, fingertips ~6 cm
# below the palm); 0.075 is the depth of the pinch centre.
APERTURES = [0.08, 0.07, 0.06, 0.05, 0.04, 0.03, 0.02, 0.01, 0.005]
MIRROR_SIGN = {"dex3": np.array([1, -1, -1, -1, -1, -1, -1.0]), "revo2": np.ones(6)}


class HandFK:
    def __init__(self, env: HandoverEnv, side: str):
        self.m, self.env, self.side = env.model, env, side
        self.d = mujoco.MjData(self.m)
        self.qadr = env.hand_qadr[side]
        self.range = self.m.actuator_ctrlrange[env.hand_act[side]]
        self.eqs = [(self.m.jnt_qposadr[self.m.eq_obj1id[e]], self.m.jnt_qposadr[self.m.eq_obj2id[e]],
                     self.m.eq_data[e][:2]) for e in range(self.m.neq)
                    if self.m.eq_type[e] == mujoco.mjtEq.mjEQ_JOINT]

    def tips(self, q: np.ndarray) -> np.ndarray:
        d = self.d
        d.qpos[self.qadr] = q
        for dep, src, (off, mult) in self.eqs:
            d.qpos[dep] = off + mult * d.qpos[src]
        mujoco.mj_kinematics(self.m, d)
        pp = d.site_xpos[self.env.palm_sid[self.side]]
        R = d.site_xmat[self.env.palm_sid[self.side]].reshape(3, 3)
        return np.array([R.T @ (d.site_xpos[t] - pp) for t in self.env.tip_sid[self.side]])

    def sample(self, n, rng):
        return rng.uniform(self.range[:, 0], self.range[:, 1], (n, len(self.qadr)))

    def refine(self, cost, q0, rng, iters=3000, sigma=0.05):
        """Simple stochastic hill-climbing within joint limits."""
        best_q, best_c = q0.copy(), cost(q0)
        for i in range(iters):
            q = np.clip(best_q + rng.normal(0, sigma * (1 - i / iters) + 1e-3, best_q.shape),
                        self.range[:, 0], self.range[:, 1])
            c = cost(q)
            if c < best_c:
                best_q, best_c = q, c
        return best_q, best_c


def search(hand: str, seed: int = 0) -> dict:
    env = HandoverEnv(hand)
    rng = np.random.default_rng(seed)
    R, L = HandFK(env, "right"), HandFK(env, "left")

    def pinch_cost(q):
        t = R.tips(q)
        return np.linalg.norm(t[0] - t[1]) + np.linalg.norm(t[0] - t[2])

    n_thumb = 3 if hand == "dex3" else 2          # leading joints belong to the thumb

    def pre_cost(q):
        t = R.tips(q)
        # thumb tip depth below the palm (palm-frame +y) + keep the fingers straight
        return t[0][1] + 0.05 * np.abs(q[n_thumb:]).sum()

    def hook_cost(q):
        t = R.tips(q)
        fingers = sum(abs(t[k][0] - 0.05) + abs(t[k][1] - 0.095) for k in (1, 2))
        thumb = max(0.0, t[0][0] + 0.03) + max(0.0, t[0][1] - 0.04)   # x <= -3 cm, depth <= 4 cm
        return fingers + 2.0 * thumb

    out = {"right": {}, "left": {}}
    Q = R.sample(20000, rng)

    # --- aperture family ---------------------------------------------------------------------
    D, xc = APERTURE_DEPTH[hand], 0.0
    fi = list(range(1, R.tips(Q[0]).shape[0]))
    opp = [1, 2]                                   # thumb opposes index and middle

    revo2 = hand == "revo2"
    if revo2:
        fi = [1, 2]

    def ap_cost(a):
        def c(q):
            t = R.tips(q)
            f = t[fi][:, :2]
            cost = np.abs(f[:, 0] - (xc + a / 2)).sum() + np.abs(f[:, 1] - D).sum()
            cost += 2 * (abs(t[0][0] - (xc - a / 2)) + abs(t[0][1] - D))
            cost += (2.0 if revo2 else 0.5) * abs(t[0][2] - t[opp][:, 2].mean())   # thumb laterally centred
            if revo2:                                              # ring/pinky flex like the middle finger
                cost += 0.2 * (abs(q[4] - q[3]) + abs(q[5] - q[3]))
            return cost
        return c
    chain, q_prev = [], None
    for a in APERTURES:
        cost = ap_cost(a)
        if q_prev is None:
            c = np.array([cost(q) for q in Q])
            q0 = Q[np.argmin(c)]
        else:
            q0 = q_prev
        q, val = R.refine(cost, q0, rng, iters=4000, sigma=0.03 if q_prev is not None else 0.05)
        if revo2:                                                  # second start: thumb fully opposed
            q1 = q0.copy(); q1[0] = R.range[0, 1]
            q1, v1 = R.refine(cost, q1, rng, iters=4000, sigma=0.03 if q_prev is not None else 0.05)
            if v1 < val:
                q, val = q1, v1
        t = R.tips(q)
        chain.append(dict(aperture=a, q=q.round(4).tolist(), cost=float(val),
                          thumb=t[0].round(4).tolist(), fingers=t[fi].mean(0).round(4).tolist()))
        q_prev = q
    out["right"]["aperture"] = dict(depth=D, xc=xc, chain=chain)
    out["left"]["aperture"] = dict(depth=D, xc=xc, chain=[
        dict(aperture=c["aperture"], q=(MIRROR_SIGN[hand] * np.array(c["q"])).round(4).tolist(),
             mirror_err_m=float(np.linalg.norm(L.tips(MIRROR_SIGN[hand] * np.array(c["q"]))
                                               - R.tips(np.array(c["q"])) @ MIRROR.T, axis=1).max()))
        for c in chain])
    for name, cost in (("pinch", pinch_cost), ("pregrasp", pre_cost), ("hook", hook_cost)):
        c = np.array([cost(q) for q in Q])
        q, val = R.refine(cost, Q[np.argmin(c)], rng)
        out["right"][name] = dict(q=q.round(4).tolist(), cost=float(val), tips=R.tips(q).round(4).tolist())
        ql = MIRROR_SIGN[hand] * q
        err = float(np.linalg.norm(L.tips(ql) - R.tips(q) @ MIRROR.T, axis=1).max())
        out["left"][name] = dict(q=ql.round(4).tolist(), mirror_err_m=err, tips=L.tips(ql).round(4).tolist())
    rng2 = np.random.default_rng(seed + 1)
    out["mirror_rule"] = dict(sign=MIRROR_SIGN[hand].tolist(), max_err_m_over_500_random=float(max(
        np.linalg.norm(L.tips(MIRROR_SIGN[hand] * x) - R.tips(x) @ MIRROR.T, axis=1).max()
        for x in R.sample(500, rng2))))
    env.close()
    return out


def main():
    res = {h: search(h) for h in ("dex3", "revo2")}
    path = ROOT / "configs" / "grasp_postures.json"
    path.write_text(json.dumps(res, indent=2))
    for hand, sides in res.items():
        print(hand, "mirror rule max err %.1f mm" % (sides["mirror_rule"]["max_err_m_over_500_random"] * 1000))
        for side, posts in sides.items():
            if side == "mirror_rule":
                continue
            for name, v in posts.items():
                if name == "aperture":
                    for c in v["chain"]:
                        e = (f"cost {c['cost']*1000:.1f}mm thumb {np.round(np.array(c['thumb'])*100, 1)} "
                             f"fingers {np.round(np.array(c['fingers'])*100, 1)}") if "cost" in c else \
                            f"mirror err {c['mirror_err_m']*1000:.1f}mm"
                        print(f"{hand} {side:5s} aperture {c['aperture']*100:3.1f}cm q={c['q']} {e}")
                    continue
                extra = f"cost {v['cost']*1000:.1f}mm" if "cost" in v else f"mirror err {v['mirror_err_m']*1000:.1f}mm"
                print(f"{hand} {side:5s} {name:8s} q={v['q']}  {extra}")
    print("wrote", path)


if __name__ == "__main__":
    main()
