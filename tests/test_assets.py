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


def test_graft_matches_official_revo2():
    """The Revo2 hands grafted onto the Dex3 G1 body sit exactly where Unitree's official
    G1+Revo2 model puts them: fingertip/palm sites agree in the world frame over random
    arm + hand configurations (waist at 0; the two G1 revisions split the waist-shoulder
    offset differently but have the same shoulder position)."""
    ours = mujoco.MjModel.from_xml_path(str(BUILD / "g1_revo2.xml"))
    ref = mujoco.MjModel.from_xml_path(str(BUILD / "g1_revo2_official.xml"))
    do, dr = mujoco.MjData(ours), mujoco.MjData(ref)
    movable = [ours.joint(j).name for j in range(ours.njnt)
               if any(k in ours.joint(j).name for k in ("shoulder", "elbow", "wrist", "thumb", "index",
                                                          "middle", "ring", "pinky"))]
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        for n in movable:
            jo, jr = ours.joint(n), ref.joint(n)
            q = rng.uniform(*ours.jnt_range[jo.id])
            do.qpos[ours.jnt_qposadr[jo.id]] = q
            dr.qpos[ref.jnt_qposadr[jr.id]] = q
        mujoco.mj_kinematics(ours, do); mujoco.mj_kinematics(ref, dr)
        for s in range(ours.nsite):
            name = ours.site(s).name
            worst = max(worst, np.linalg.norm(do.site_xpos[s] - dr.site_xpos[ref.site(name).id]))
    assert worst < 1e-4, f"max site discrepancy {worst * 1000:.3f} mm"


def test_grafted_hand_inertia_matches_official():
    ours = mujoco.MjModel.from_xml_path(str(BUILD / "g1_revo2.xml"))
    ref = mujoco.MjModel.from_xml_path(str(BUILD / "g1_revo2_official.xml"))
    for b in range(ours.nbody):
        n = ours.body(b).name
        if any(k in n for k in ("thumb", "index", "middle", "ring", "pinky", "base")):
            assert np.isclose(ours.body_mass[b], ref.body_mass[ref.body(n).id]), n
            np.testing.assert_allclose(ours.body_inertia[b], ref.body_inertia[ref.body(n).id], rtol=1e-6)


def test_same_body_both_embodiments():
    """Stage A vs B differ only in the hands: identical non-hand bodies (mass, joint origins)."""
    a = mujoco.MjModel.from_xml_path(str(BUILD / "g1_dex3.xml"))
    b = mujoco.MjModel.from_xml_path(str(BUILD / "g1_revo2.xml"))
    for i in range(a.nbody):
        n = a.body(i).name
        if n == "world" or "hand" in n or "wrist_yaw" in n:   # wrist_yaw carries the fused palm
            continue
        j = b.body(n).id
        assert np.isclose(a.body_mass[i], b.body_mass[j]), n
        np.testing.assert_allclose(a.body_pos[i], b.body_pos[j], atol=1e-9)
