"""Asset validation (PLAN.md Day 1, item 1.2). Run: pytest -q tests/test_assets.py"""
import json
import pathlib

import mujoco
import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "assets" / "build"
HANDS = ["dex3", "revo2"]


def load(hand):
    m = mujoco.MjModel.from_xml_path(str(BUILD / f"g1_{hand}.xml"))
    info = json.loads((BUILD / f"g1_{hand}.json").read_text())
    return m, mujoco.MjData(m), info


def hand_actuators(m):
    return [i for i in range(m.nu)
            if any(k in m.actuator(i).name for k in ("hand_", "thumb", "index", "middle", "ring", "pinky"))]


@pytest.mark.parametrize("hand", HANDS)
def test_hold_pose_stable(hand):
    """All PD targets at 0 -> model must stay put for 2 s without NaN or drift."""
    m, d, _ = load(hand)
    mujoco.mj_resetData(m, d)
    for _ in range(int(2.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    assert np.all(np.isfinite(d.qpos))
    assert np.max(np.abs(d.qvel)) < 0.5, f"max |qvel|={np.max(np.abs(d.qvel)):.3f}"


@pytest.mark.parametrize("hand", HANDS)
def test_hand_joint_sweep(hand):
    """Each active hand joint reaches >=85% of its commanded range."""
    m, d, _ = load(hand)
    for a in hand_actuators(m):
        jid = m.actuator_trnid[a, 0]
        lo, hi = m.jnt_range[jid]
        mujoco.mj_resetData(m, d)
        for target in (lo, hi):
            d.ctrl[a] = target
            for _ in range(500):
                mujoco.mj_step(m, d)
            q = d.qpos[m.jnt_qposadr[jid]]
            assert abs(q - target) < 0.15 * (hi - lo) + 1e-3, \
                f"{m.actuator(a).name}: target {target:.3f} reached {q:.3f}"


def test_revo2_couplings():
    """Distal joints follow URDF mimic ratio (q_dep = mult * q_src) when fingers close."""
    m, d, info = load("revo2")
    assert len(info["mimic_couplings"]) == 10
    # Close fingers and thumb in separate trials: closing both together makes the thumb hit
    # the index finger (real interference), and that contact load bends the soft coupling.
    for group in ("fingers", "thumb"):
        mujoco.mj_resetData(m, d)
        for a in hand_actuators(m):
            is_thumb = "thumb" in m.actuator(a).name
            if is_thumb == (group == "thumb"):
                d.ctrl[a] = 0.8 * m.actuator_ctrlrange[a, 1]
        for _ in range(1000):
            mujoco.mj_step(m, d)
        for c in info["mimic_couplings"]:
            qd = d.qpos[m.jnt_qposadr[m.joint(c["dependent"]).id]]
            qs = d.qpos[m.jnt_qposadr[m.joint(c["source"]).id]]
            assert abs(qd - (c["offset"] + c["multiplier"] * qs)) < 0.02, (group, c)


@pytest.mark.parametrize("hand", HANDS)
def test_sites_and_sensors(hand):
    m, d, info = load(hand)
    nf = 3 if hand == "dex3" else 5
    for side in ("left", "right"):
        assert m.site(f"{side}_palm").id >= 0
    assert m.nsensor == 2 * nf
