"""M4 for the DiT design: per-step latency on one CPU thread for Stages A, B and C; writes results/latency_M4_dit.json.
The DiT runs its network once per 8-step action chunk, so the worst step (one network call, 5 flow steps)
is reported next to the median step."""
import sys, os, time, json, pathlib; _R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(_R), str(_R / "scripts")]
os.environ.setdefault("DIT_FLOW_STEPS", "5")
import numpy as np, torch; torch.set_num_threads(1)
from envs.handover import HandoverEnv
from eval_expert import load_config
from policies.retarget import RetargetAgent
from policies.chunk_dit import load_source
R = str(_R) + "/"
TR = json.loads((_R / "configs" / "translator_dit.json").read_text())
out = {}
for name, hand, mk in [("A: DiT source on Dex3", "dex3", None),
                       ("B: DiT source + DiT translator", "revo2", lambda: RetargetAgent("revo2", R + "checkpoints/dex3_source_dit.pt", **TR)),
                       ("C: fine-tuned DiT + DiT translator (released, seed 0)", "revo2", lambda: RetargetAgent("revo2", R + "checkpoints/revo2_dit_dppo_tdit/policy.pt", **TR))]:
    env = HandoverEnv(hand); obs, _ = env.reset(seed=1_000_001, options={"config": load_config("C1_nominal")})
    if mk is None:
        pol = load_source(R + "checkpoints/dex3_source_dit.pt"); pol.reset(0); act = pol.act
    else:
        ag = mk(); ag.reset(env); act = ag.act
    ts = []
    for t in range(400):
        t0 = time.perf_counter(); a = act(obs); ts.append(time.perf_counter() - t0)
        obs, r, te, tr, info = env.step(a)
        if te or tr:
            obs, _ = env.reset(seed=1_000_002 + t, options={"config": load_config("C1_nominal")})
            (pol.reset(t) if mk is None else ag.reset(env))
    ts = np.array(ts[16:]) * 1e3
    out[name] = dict(policy_ms_median=float(np.median(ts)), policy_ms_p99=float(np.percentile(ts, 99)),
                     policy_ms_max=float(ts.max()), control_period_ms=20.0, flow_steps=int(os.environ["DIT_FLOW_STEPS"]))
    print(name, {k: round(v, 2) for k, v in out[name].items()})
json.dump(out, open(R + "results/latency_M4_dit.json", "w"), indent=1)
