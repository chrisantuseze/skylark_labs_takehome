"""Dex3 canonical held-object pose in the palm frame (source-side calibration: Stage A rollouts only)."""
import sys, json; R=str(__import__("pathlib").Path(__file__).resolve().parents[1]); sys.path[:0]=[R, R+"/scripts"]
import numpy as np
from envs.handover import HandoverEnv, PHASES
from policies.mlp import MLPPolicy
from eval_expert import load_config
pol = MLPPolicy.load(R+"/checkpoints/dex3_source_v3.pt"); cfg = load_config("train")
env = HandoverEnv("dex3"); P = {"right": [], "left": []}; M = {"right": [], "left": []}; Q = {"right": [], "left": []}
for sd in range(40):
    obs,_ = env.reset(seed=900_000+sd, options={"config": cfg}); done=False; t=0
    while not done and t<600:
        ph = PHASES[env.phase]
        for s, phs in (("right", ("lift",)), ("left", ("place",))):
            if ph in phs and env.holding(s):
                pp, Rp = env.palm_pose(s); po, Ro = env.obj_pose()
                P[s].append(Rp.T @ (po - pp)); M[s].append(Rp.T @ Ro); Q[s].append(env.data.qpos[env.hand_qadr[s]].copy())
        obs,_,te,tr,_ = env.step(pol.act(obs)); done = te or tr; t += 1
out = {}
for s in P:
    Mm = np.mean(M[s], 0); U, _, Vt = np.linalg.svd(Mm); Rc = U @ Vt
    out[s] = dict(pos=np.median(P[s], 0).tolist(), rot=Rc.tolist(), hand_q=np.median(Q[s], 0).tolist(), n=len(P[s]))
    print(s, len(P[s]), np.round(np.median(P[s], 0) * 100, 1), np.round(Rc, 2).tolist())
json.dump(out, open(R + "/configs/dex3_hold_frame.json", "w"), indent=1)
