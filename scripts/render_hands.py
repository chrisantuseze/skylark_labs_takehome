"""Headless render of both embodiments (open and closed hands), close-up on the right hand.

Usage: MUJOCO_GL=egl python scripts/render_hands.py   -> results/analysis/hands_compare.png
"""
import os
import pathlib

os.environ.setdefault("MUJOCO_GL", "egl")
import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
FINGER_KEYS = ("hand_", "thumb", "index", "middle", "ring", "pinky")


def render(hand: str, closure: float, w=480, h=480) -> np.ndarray:
    m = mujoco.MjModel.from_xml_path(str(ROOT / "assets" / "build" / f"g1_{hand}.xml"))
    d = mujoco.MjData(m)
    # raise right arm in front of the body so the hand is visible
    pose = {"right_shoulder_pitch_joint": -0.9, "right_elbow_joint": 0.6}
    for a in range(m.nu):
        n = m.actuator(a).name.removeprefix("act_")
        lo, hi = m.actuator_ctrlrange[a]
        if n in pose:
            d.ctrl[a] = pose[n]
        elif any(k in n for k in FINGER_KEYS):
            # "closed" = move toward the limit farthest from 0 (handles sign flips L/R)
            d.ctrl[a] = closure * (hi if abs(hi) >= abs(lo) else lo)
    for _ in range(1500):
        mujoco.mj_step(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = d.site_xpos[m.site("right_palm").id]
    cam.distance, cam.azimuth, cam.elevation = 0.32, -60, -25
    with mujoco.Renderer(m, h, w) as r:
        r.update_scene(d, cam)
        return r.render()


def main():
    rows = [np.concatenate([render(h, c) for c in (0.0, 0.7)], axis=1) for h in ("dex3", "revo2")]
    out = ROOT / "results" / "analysis" / "hands_compare.png"
    imageio.imwrite(out, np.concatenate(rows, axis=0))
    print("wrote", out)


if __name__ == "__main__":
    main()
