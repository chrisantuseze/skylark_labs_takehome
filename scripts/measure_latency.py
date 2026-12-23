"""M4: per-step policy latency (single CPU thread) for Stages A, B and C; writes results/latency_M4.json."""
import sys, time, json, pathlib; _R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(_R), str(_R / "scripts")]
import numpy as np, torch; torch.set_num_threads(1)
from envs.handover import HandoverEnv
from eval_expert import load_config
from policies.retarget import RetargetAgent
from policies.residual import ResidualBCAgent, ResidualAgent
from policies.mlp import MLPPolicy
R = str(__import__("pathlib").Path(__file__).resolve().parents[1]) + "/"
out = {}
for name, hand, mk in [("stageA_source", "dex3", None), ("stageB_chain_contact", "revo2", lambda: RetargetAgent("revo2", R + "checkpoints/dex3_source_v3.pt", mode="chain", contact_aware=True)),
                       ("stageB_grasp_frame (final Stage B)", "revo2", lambda: RetargetAgent("revo2", R + "checkpoints/dex3_source_v3.pt", mode="chain", contact_aware=True, grasp_frame=True)),
                       ("stageC_ppo_distilled (side experiment)", "revo2", lambda: ResidualAgent("revo2", R + "checkpoints/dex3_source_v3.pt", residual=R + "checkpoints/experiments/revo2_gf_ppo_distilled", mode="chain", contact_aware=True, grasp_frame=True)),
                       ("stageC_ppo_residual seed 0 (final Stage C, released)", "revo2", lambda: ResidualAgent("revo2", R + "checkpoints/dex3_source_v3.pt", residual=R + "checkpoints/revo2_gf_ppo_s0", mode="chain", contact_aware=True, grasp_frame=True)),
                       ("stageC_ppo_ensemble of 3 (side experiment)", "revo2", lambda: ResidualAgent("revo2", R + "checkpoints/dex3_source_v3.pt", residual=[R + f"checkpoints/revo2_gf_ppo_s{i}" for i in range(3)], mode="chain", contact_aware=True, grasp_frame=True)),
                       ("stageC_residual_dagger (comparison)", "revo2", lambda: ResidualBCAgent("revo2", R + "checkpoints/dex3_source_v3.pt", residual=R + "checkpoints/experiments/revo2_residual_bc"))]:
    env = HandoverEnv(hand); obs, _ = env.reset(seed=1_000_001, options={"config": load_config("C1_nominal")})
    if mk is None:
        pol = MLPPolicy.load(R + "checkpoints/dex3_source_v3.pt"); act = pol.act
    else:
        ag = mk(); ag.reset(env); act = ag.act
    ts, tsim = [], []
    for t in range(300):
        t0 = time.perf_counter(); a = act(obs); ts.append(time.perf_counter() - t0)
        t0 = time.perf_counter(); obs, r, te, tr, info = env.step(a); tsim.append(time.perf_counter() - t0)
        if te or tr: obs, _ = env.reset(seed=1_000_002 + t, options={"config": load_config("C1_nominal")}); (None if mk is None else ag.reset(env))
    ts = np.array(ts[10:]) * 1e3
    out[name] = dict(policy_ms_median=float(np.median(ts)), policy_ms_p99=float(np.percentile(ts, 99)), sim_step_ms_median=float(np.median(tsim) * 1e3), control_period_ms=20.0)
    print(name, out[name])
json.dump(out, open(R + "results/latency_M4.json", "w"), indent=1)
