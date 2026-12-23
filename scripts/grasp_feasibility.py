"""Grasp feasibility sweep (Day 1): can each hand lift the bar's right end with a scripted grasp?

Palm goes above the right grasp point (offset dx, dz, wrist yaw), hand closes from a pre-grasp
posture toward a closing posture, then lifts 10 cm. Reports lift height per configuration.

  python scripts/grasp_feasibility.py dex3 pinch     # Dex3: pre-grasp -> thumb-index pinch
  python scripts/grasp_feasibility.py revo2 power    # Revo2: open -> all fingers to 60-90% range
Postures came from a kinematic search over the hand joint space (see results/analysis/grasp_feasibility.md).
Set OMP_NUM_THREADS=1 (spawned workers x BLAS threads otherwise oversubscribe the CPU).
"""
import itertools
import pathlib
import sys
from multiprocessing import Pool

import mujoco
import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from envs.handover import GRASP_OFFSET, MAX_DPOS, HandoverEnv  # noqa: E402

POSTURES = {  # right hand; from the kinematic search
    "dex3": dict(pre=[-0.75, -0.54, -1.71, 0.07, 0.15, 0.14, 0.10],
                 pinch=[-0.49, -0.40, -0.73, 1.12, 0.88, 1.04, 1.02]),
    "revo2": dict(pre=[0.07, 0.23, 0.89, 0.02, 0.05, 0.08],
                  pinch=[1.35, 0.79, 1.14, 1.20, 0.57, 0.88]),
}
POWER = {"revo2": dict(pre=[0, 0, 0, 0, 0, 0], pinch=[1.518, 1.047, 1.466, 1.466, 1.466, 1.466])}
_env = {}


def run(args):
    hand, mode, yaw, dx, dz, alpha, obj, seed = args
    if hand not in _env:
        _env[hand] = HandoverEnv(hand)
    env = _env[hand]
    env.reset(seed=seed, options={"config": {"objects": [obj]}})
    m, d = env.model, env.data
    seg = 6 + env.n_hand
    if mode == "power":
        pre, pinch = np.array(POWER[hand]["pre"]), np.array(POWER[hand]["pinch"])
    elif mode == "json":        # postures the expert uses (configs/grasp_postures.json)
        import json
        pj = json.loads((pathlib.Path(__file__).resolve().parents[1] / "configs" / "grasp_postures.json").read_text())
        pre, pinch = np.array(pj[hand]["right"]["pregrasp"]["q"]), np.array(pj[hand]["right"]["pinch"]["q"])
    else:
        pre, pinch = np.array(POSTURES[hand]["pre"]), np.array(POSTURES[hand]["pinch"])
    pre_a = env.hand_action_from_q("right", pre)
    close_a = env.hand_action_from_q("right", pre + alpha * (pinch - pre))
    b = env.obj_bid[env.obj]
    z0 = d.xpos[b][2]
    c, si = np.cos(yaw), np.sin(yaw)
    R_t = np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]]) @ d.site_xmat[env.palm_sid["right"]].reshape(3, 3).copy()

    def act(target, hand_a):
        a = np.zeros(env.action_space.shape)
        a[seg + 6:] = env.hand_open_action("left")
        a[:3] = np.clip((target - d.site_xpos[env.palm_sid["right"]]) / MAX_DPOS, -1, 1)
        R = d.site_xmat[env.palm_sid["right"]].reshape(3, 3)
        qe = np.zeros(4); mujoco.mju_mat2Quat(qe, (R_t @ R.T).flatten())
        er = np.zeros(3); mujoco.mju_quat2Vel(er, qe, 1.0)
        a[3:6] = np.clip(er / 0.08, -1, 1)
        a[6:seg] = hand_a
        return a

    g0 = d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.array([0, -GRASP_OFFSET, 0])
    at = g0 + np.array([dx, 0, dz])
    for _ in range(60): env.step(act(at + [0, 0, 0.06], pre_a))
    for _ in range(30): env.step(act(at, pre_a))
    for _ in range(30): env.step(act(at, close_a))
    for _ in range(40): _, _, _, _, info = env.step(act(at + [0, 0, 0.10], close_a))
    lift = d.xpos[b][2] - z0
    return args, lift, info["phase"], sorted(env._touch["right"]), info["events"]["hand_table_steps"]


if __name__ == "__main__":
    hand, mode = sys.argv[1], sys.argv[2]
    objects = sys.argv[3].split(",") if len(sys.argv) > 3 else ["bar"]
    if len(sys.argv) > 4 and sys.argv[4] == "fine":     # per-object grid at yaw 0 only
        grid = list(itertools.product([hand], [mode], [0.0], [-0.04, -0.03, -0.02, -0.01, 0.0, 0.01],
                                      [0.06, 0.07, 0.08, 0.09, 0.10], [0.9, 1.0, 1.15], objects, [0]))
    else:
        alphas = [0.6, 0.9] if mode == "power" else [1.0, 1.3]
        grid = list(itertools.product([hand], [mode], [0.0, -np.pi / 2, np.pi / 2], [-0.04, -0.02, 0.0, 0.02],
                                      [0.03, 0.045, 0.065, 0.08, 0.095], alphas, objects, [0]))
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(32) as p:
        res = p.map(run, grid)
    ok = [r for r in res if r[1] > 0.05]
    print(f"{hand}: {len(ok)}/{len(res)} configs lift the object > 5 cm")
    for o in objects:
        ro = [r for r in res if r[0][6] == o]
        good = [r for r in ro if r[1] > 0.05 and r[4] == 0]
        print(f"  {o:10s}: {sum(r[1] > 0.05 for r in ro)}/{len(ro)} lift, {len(good)} with no hand-table contact; "
              f"clean (dx, dz, alpha): {[(r[0][3], r[0][4], r[0][5]) for r in good][:8]}")
    for (h, md, yaw, dx, dz, al, o, s), lift, ph, t, ht in sorted(res, key=lambda r: -r[1])[:10]:
        print(f"  yaw {np.degrees(yaw):+4.0f} dx {dx:+.2f} dz {dz:.3f} alpha {al}: lift {lift*100:5.1f} cm  "
              f"{ph:9s} touch={','.join(x[:2] for x in t)} hand_table={ht}")
