"""How far the fine-tuned DiT (Stage C) is from the source, in weights and in behaviour.
Weights: frozen modules must be bit-identical; trained modules report ||W_ft - W_src|| / ||W_src||.
Behaviour: on the fine-tuned policy's own Revo2 rollouts (C1-C5, 6 episodes each), every executed chunk is compared
with the chunk the source computes from the same observation history and the same noise draw; the share is
||a_ft - a_src|| / ||a_ft||, split into palm (6 per hand) and finger (7 per hand) commands.
Writes results/analysis/preservation_dit.json."""
import sys, os, json, pathlib; _R = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(_R), str(_R / "scripts")]
os.environ.setdefault("DIT_FLOW_STEPS", "5")
import numpy as np, torch; torch.set_num_threads(4)
from envs.handover import HandoverEnv
from eval_expert import load_config
from policies.retarget import Retargeter
from policies.chunk_dit import DiTSource

SRC, FT = str(_R / "checkpoints/dex3_source_dit.pt"), str(_R / (sys.argv[1] if len(sys.argv) > 1 else "checkpoints/revo2_dit_dppo_tdit/policy.pt"))
TR = json.loads((_R / "configs" / "translator_dit.json").read_text())
s_sd = torch.load(SRC, map_location="cpu", weights_only=False)["state_dict"]
f_sd = torch.load(FT, map_location="cpu", weights_only=False)["state_dict"]
mods = {}
for k, v in s_sd.items():
    if not torch.is_floating_point(v) or k == "obs_mask":
        continue
    top = ".".join(k.split(".")[:2]) if k.startswith("blocks.") else k.split(".")[0]
    d = mods.setdefault(top, dict(n=0, dw=0.0, w=0.0, identical=True))
    d["n"] += v.numel(); d["dw"] += float(((f_sd[k] - v) ** 2).sum()); d["w"] += float((v ** 2).sum())
    d["identical"] &= bool(torch.equal(f_sd[k], v))
weights = {m: dict(params=d["n"], identical=d["identical"], rel_change=(d["dw"] / max(d["w"], 1e-12)) ** 0.5) for m, d in mods.items()}
for m, d in weights.items():
    print(f"{m:12s} {d['params']:>9,d}  {'frozen (bit-identical)' if d['identical'] else 'trained, rel. change %.3f' % d['rel_change']}")

src, ft = DiTSource(SRC), DiTSource(FT)
PALM = np.r_[0:6, 13:19]; FING = np.r_[6:13, 19:26]
dp, dfi, ap_, af_ = [], [], [], []
for cfg_name in ["C1_nominal", "C2_pose_shift", "C3_physics_shift", "C4_heldout_object", "C5_heldout_pose"]:
    cfg = load_config(cfg_name)
    for ep in range(6):
        seed = 1_000_000 + ep
        env = HandoverEnv("revo2"); obs, _ = env.reset(seed=seed, options={"config": cfg}); rt = Retargeter(env, **TR)
        ft.reset(seed); src.reset(seed)
        for t in range(600):
            o = rt.obs_to_source(obs)
            new_chunk = not ft.queue
            a = ft.act(o)
            if new_chunk:     # the source on the same history and the same noise draw (sigma of the fine-tuned model)
                idx = [len(ft.buf) - 1 - ft.stride * j for j in range(ft.m.K - 1, -1, -1)]
                h = torch.as_tensor(np.stack([ft.buf[i] for i in idx]))[None]
                g = torch.Generator(); g.manual_seed(seed * 1000 + t)
                g2 = torch.Generator(); g2.manual_seed(seed * 1000 + t)
                with torch.no_grad():
                    cf = ft.m.sample(h, ft.flow_steps, g, ft.sigma, ft.noisy)[0, :ft.exec].numpy()
                    cs = src.m.sample(h, src.flow_steps, g2, ft.sigma, ft.noisy)[0, :ft.exec].numpy()
                cf, cs = np.clip(cf, -1, 1), np.clip(cs, -1, 1)
                dp.append(np.linalg.norm(cf[:, PALM] - cs[:, PALM])); ap_.append(np.linalg.norm(cf[:, PALM]))
                dfi.append(np.linalg.norm(cf[:, FING] - cs[:, FING])); af_.append(np.linalg.norm(cf[:, FING]))
            obs, r, te, tr, info = env.step(rt.action_to_target(a))
            if te or tr:
                break
beh = dict(palm_share=float(np.sum(dp) / np.sum(ap_)), finger_share=float(np.sum(dfi) / np.sum(af_)),
           total_share=float(np.sqrt(np.sum(np.square(dp)) + np.sum(np.square(dfi))) / np.sqrt(np.sum(np.square(ap_)) + np.sum(np.square(af_)))),
           chunks=len(dp))
print("behaviour", {k: round(v, 3) if isinstance(v, float) else v for k, v in beh.items()})
out = _R / "results" / "analysis" / "preservation_dit.json"
out.write_text(json.dumps(dict(source=str(pathlib.Path(SRC).relative_to(_R)), fine_tuned=str(pathlib.Path(FT).relative_to(_R)), weights=weights, behaviour=beh), indent=1))
