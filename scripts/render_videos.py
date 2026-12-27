"""Labeled side-by-side demo videos: the same episode (configuration + seed) run by several stages.

Each panel shows one stage on its own robot; the overlay gives the stage, the configuration, the
episode seed, time, task phase, and the outcome at the end. Episodes are the first evaluation
episodes of each configuration (seed 1_000_000 + i, i = 0..n-1: the evaluation matrix's own seeds,
not picked by outcome).

Rendering runs on the CPU (Mesa llvmpipe through EGL), so it leaves the GPUs alone.

Usage:
  OMP_NUM_THREADS=1 python scripts/render_videos.py --set appendix_mlp/before_after --configs C1_nominal --n 1
Output: results/videos/<set>/<config>_ep<i>.mp4
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SRC = "checkpoints/dex3_source_v3.pt"         # MLP source (appendix sets)
DIT = "checkpoints/dex3_source_dit.pt"        # DiT source (main design)
TDIT = json.loads((ROOT / "configs" / "translator_dit.json").read_text())
# panel = (label, agent, hand, ckpt, agent kwargs)
SETS = {
    "appendix_mlp/before_after": [
        ("Stage A: Dex3 source policy", "source", "dex3", SRC, {}),
        ("Stage B before: retargeting, joint-state map", "retarget", "revo2", SRC, {"mode": "chain", "contact_aware": True}),
        ("Stage B after: + grasp-frame retargeting", "retarget", "revo2", SRC,
         {"mode": "chain", "contact_aware": True, "grasp_frame": True}),
    ],
    "stages": [   # the main design: DiT source, DiT translator, fine-tuned last layers (seed 0)
        ("Stage A: Dex3 DiT source policy", "source", "dex3", DIT, {}),
        ("Stage B: DiT translator only", "retarget", "revo2", DIT, TDIT),
        ("Stage C: last layers fine-tuned (seed 0)", "retarget", "revo2", "checkpoints/revo2_dit_dppo_tdit/policy.pt", TDIT),
    ],
    "appendix_mlp/stages": [
        ("Stage A: Dex3 source policy", "source", "dex3", SRC, {}),
        ("Stage B: retargeting only (grasp frame)", "retarget", "revo2", SRC,
         {"mode": "chain", "contact_aware": True, "grasp_frame": True}),
        ("Stage C: + PPO residual (seed 0)", "residual", "revo2", SRC,
         {"residual": "checkpoints/revo2_gf_ppo_s0", "mode": "chain", "contact_aware": True, "grasp_frame": True}),
    ],
    # side experiment (not the deployed system): the 3-seed ensemble distilled into one network.
    # Rendered output kept in results/videos/appendix_mlp/stages_distilled/ and appendix_mlp/stages_ensemble/.
    "appendix_mlp/stages_distilled": [
        ("Stage A: Dex3 source policy", "source", "dex3", SRC, {}),
        ("Stage B: retargeting only (grasp frame)", "retarget", "revo2", SRC,
         {"mode": "chain", "contact_aware": True, "grasp_frame": True}),
        ("Stage C: + PPO residual (single model)", "residual", "revo2", SRC,
         {"residual": "checkpoints/experiments/revo2_gf_ppo_distilled", "mode": "chain", "contact_aware": True, "grasp_frame": True}),
    ],
}
W, H, EVERY = 480, 360, 2          # 50 Hz control, every 2nd step -> 25 fps real time


def env_setup():
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("DIT_FLOW_STEPS", "5")
    mesa = "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
    if os.path.exists(mesa):
        os.environ.setdefault("__EGL_VENDOR_LIBRARY_FILENAMES", mesa)   # software rendering, no GPU
        os.environ.setdefault("EGL_PLATFORM", "surfaceless")


def run(args):
    label, agent_name, hand, ckpt, kw, cfg_name, seed = args
    env_setup()
    import numpy as np
    from envs.handover import PHASES, HandoverEnv
    from eval_expert import load_config
    from eval_policy import AGENTS, _load_stage_agents
    _load_stage_agents()
    import yaml
    M = yaml.safe_load((ROOT / "configs" / "eval_matrix.yaml").read_text())
    M["configs"].update(yaml.safe_load((ROOT / "configs" / "heldout_extended.yaml").read_text())["configs"])
    env = HandoverEnv(hand, render_size=(H, W))
    agent = AGENTS[agent_name](hand=hand, ckpt=str(ROOT / ckpt), **kw)
    obs, info = env.reset(seed=seed, options={"config": M["configs"][cfg_name]})
    agent.seed = seed                     # DiT sources seed their sampling noise per episode
    agent.reset(env)
    import mujoco
    rend = mujoco.Renderer(env.model, H, W)
    cam = mujoco.MjvCamera()
    po, _ = env.obj_pose()
    cam.lookat[:] = 0.5 * (po + np.asarray(env.target_pos())) + np.array([0.0, 0.0, 0.12])
    cam.distance, cam.azimuth, cam.elevation = 0.95, 180.0, -28.0

    def grab():
        rend.update_scene(env.data, cam)
        return rend.render().copy()
    frames, meta, done, t = [], [], False, 0
    while not done:
        if t % EVERY == 0:
            frames.append(grab()); meta.append((t * 0.02, PHASES[env.phase]))
        obs, r, te, tr, info = env.step(agent.act(obs))
        done = te or tr
        t += 1
    frames.append(grab()); meta.append((t * 0.02, PHASES[env.phase]))
    out = "SUCCESS" if info["success"] else (f"DROPPED ({env.events.get('dropped_phase')})" if env.events.get("drop")
                                            else f"FAILED (stuck in {PHASES[env.phase]})")
    return label, hand, np.stack(frames), meta, out, env.obj


def annotate(frame, lines, banner=None, ok=None):
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    im = Image.fromarray(frame); d = ImageDraw.Draw(im)
    try:
        f = ImageFont.truetype("DejaVuSans.ttf", 15); fb = ImageFont.truetype("DejaVuSans-Bold.ttf", 22)
    except OSError:
        f = fb = ImageFont.load_default()
    y = 6
    for i, s in enumerate(lines):
        d.rectangle([4, y - 2, 8 + d.textlength(s, font=f), y + 17], fill=(0, 0, 0))
        d.text((6, y), s, fill=(255, 255, 255) if i else (255, 220, 120), font=f); y += 20
    if banner:
        col = (20, 140, 60) if ok else (180, 40, 40)
        tw = d.textlength(banner, font=fb)
        d.rectangle([(W - tw) / 2 - 10, H - 44, (W + tw) / 2 + 10, H - 12], fill=col)
        d.text(((W - tw) / 2, H - 42), banner, fill=(255, 255, 255), font=fb)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="stages", choices=list(SETS))
    ap.add_argument("--configs", default="C1_nominal,C2_pose_shift,C3_physics_shift,C4_heldout_object,C5_heldout_pose")
    ap.add_argument("--n", type=int, default=1, help="episodes per configuration")
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    env_setup()
    import imageio.v2 as imageio
    import numpy as np
    outdir = ROOT / "results" / "videos" / a.set
    outdir.mkdir(parents=True, exist_ok=True)
    panels = SETS[a.set]
    jobs = [(*p, c, 1_000_000 + i) for c in a.configs.split(",") for i in range(a.n) for p in panels]
    with mp.get_context("spawn").Pool(a.procs) as pool:
        res = pool.map(run, jobs, chunksize=1)
    index = []
    for j in range(0, len(res), len(panels)):
        group, (cfg, seed) = res[j:j + len(panels)], jobs[j][5:7]
        n = max(len(g[2]) for g in group) + 25          # hold the last frame for 1 s
        cols = []
        for label, hand, fr, meta, out, obj in group:
            col = []
            for k in range(n):
                i = min(k, len(fr) - 1); ts, ph = meta[i]
                col.append(annotate(fr[i], [label, f"{hand} | {cfg} | seed {seed} | {obj}", f"t = {ts:4.1f} s   phase: {ph}"],
                                    banner=out if k >= len(fr) - 1 else None, ok=out == "SUCCESS"))
            cols.append(col)
        path = outdir / f"{cfg}_ep{seed - 1_000_000}.mp4"
        imageio.mimwrite(path, [np.concatenate([c[k] for c in cols], axis=1) for k in range(n)], fps=25, quality=7,
                         macro_block_size=8)
        index.append(dict(file=path.name, config=cfg, seed=seed, panels=[dict(stage=g[0], outcome=g[4]) for g in group]))
        print(path.name, [g[4] for g in group], flush=True)
    (outdir / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
