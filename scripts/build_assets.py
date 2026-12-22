"""Build simulation-ready MJCF models of a fixed-base G1_29DoF with either
Unitree Dex3-1 hands (source) or BrainCo Revo2 hands (target).

Starting point: Unitree's official URDFs in third_party/unitree_ros (BSD-3).

Hand replacement (requirement 1.2). Both embodiments share ONE G1 body, the one in
`g1_29dof_with_hand.urdf` (Dex3 model). For `revo2`, the Dex3 hand subtree under each
`*_wrist_yaw_link` (`*_hand_palm_link` and everything below it) is deleted, and the Revo2 hand
subtrees (`*_base2_link`, `*_base_link` and below: kinematics, collision meshes, inertials,
joint limits, torque limits) are grafted on at the mount transform Unitree uses in
`g1_29dof_mode_15_brainco_hand.urdf`. The wrist link is identical in both URDFs, so the
graft point is exact. Stage A and Stage B therefore differ ONLY in the hands. The official
combined model is also built (`revo2_official`) and `tests/test_assets.py` checks that the
grafted hand matches it.

Changes made here (each one is reported in report/ and THIRD_PARTY.md):
  * URDF <mimic> couplings  -> MuJoCo joint equality constraints (Revo2 distal joints).
  * zero-range "tip" revolute joints (e.g. limit [1,1] on left Revo2 tips) -> removed (welded).
  * position actuators: every body joint (legs/waist/arms) and every *active* hand joint.
  * fingertip + palm sites, fingertip touch sensors, joint position/velocity sensors.
  * leg/waist joints are held by stiff PD (fixed-base manipulation setting).

Usage:  python scripts/build_assets.py            # writes assets/build/g1_{dex3,revo2}.xml
"""
from __future__ import annotations

import argparse
import warnings
import json
import pathlib
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
TP = ROOT / "third_party" / "unitree_ros" / "robots"

HANDS = {
    "dex3": dict(
        urdf=TP / "g1_description" / "g1_29dof_with_hand.urdf",
        # active joints per side, in canonical order (thumb ... fingers)
        active=["hand_thumb_0_joint", "hand_thumb_1_joint", "hand_thumb_2_joint",
                "hand_index_0_joint", "hand_index_1_joint",
                "hand_middle_0_joint", "hand_middle_1_joint"],
        # body on which each fingertip site is placed (site pos computed from mesh extent)
        tips={"thumb": "hand_thumb_2_link", "index": "hand_index_1_link", "middle": "hand_middle_1_link"},
        finger_roots=["hand_thumb_0", "hand_index_0", "hand_middle_0"],
        # Unitree's Dex3 joint PD (xr_teleoperate robot_hand_unitree.py: kp=1.5, kd=0.2)
        kp=1.5, kv=0.2,
        body_urdf=TP / "g1_description" / "g1_29dof_with_hand.urdf", hand_urdf=None,
    ),
    "revo2": dict(
        urdf=TP / "g1_with_brainco_hand" / "g1_29dof_mode_15_brainco_hand.urdf",
        active=["thumb_metacarpal_joint", "thumb_proximal_joint",
                "index_proximal_joint", "middle_proximal_joint",
                "ring_proximal_joint", "pinky_proximal_joint"],
        tips={"thumb": "thumb_tip", "index": "index_tip", "middle": "middle_tip",
              "ring": "ring_tip", "pinky": "pinky_tip"},
        finger_roots=["thumb_metacarpal", "index_proximal", "middle_proximal", "ring_proximal", "pinky_proximal"],
        # Revo2 runs its own position servo; no joint gains are published. Assumed stiff
        # position servo; velocity limits come from the URDF and are applied by the env.
        kp=2.0, kv=0.05,
        body_urdf=TP / "g1_description" / "g1_29dof_with_hand.urdf",
        hand_urdf=TP / "g1_with_brainco_hand" / "g1_29dof_mode_15_brainco_hand.urdf",
    ),
}
# Unitree's combined G1+Revo2 model (slightly different G1 body revision), used only to
# validate the graft.
HANDS["revo2_official"] = dict(HANDS["revo2"], body_urdf=HANDS["revo2"]["hand_urdf"], hand_urdf=None)
BUILD_VARIANTS = ("dex3", "revo2", "revo2_official")
HAND_ROOTS = {"dex3": ["hand_palm_link"], "revo2": ["base2_link", "base_link"]}

BODY_KP = {"hip": 300.0, "knee": 300.0, "ankle": 100.0, "waist": 300.0,
           "shoulder": 120.0, "elbow": 80.0, "wrist": 40.0}


def urdf_mimics(urdf: pathlib.Path) -> list[tuple[str, str, float, float]]:
    out = []
    for j in ET.parse(urdf).getroot().findall("joint"):
        m = j.find("mimic")
        if m is not None:
            out.append((j.get("name"), m.get("joint"), float(m.get("multiplier", 1)), float(m.get("offset", 0))))
    return out


def urdf_velocity_limits(urdf: pathlib.Path) -> dict[str, float]:
    """Joint velocity limits (rad/s) from <limit velocity=...>. MuJoCo does not import or
    enforce these; the env rate-limits hand joint targets with them."""
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("velocity") is not None:
            out[j.get("name")] = float(lim.get("velocity"))
    return out


def find_body(spec_or_model, side: str, suffix: str):
    """Body '<side>_<suffix>' or '<side>_<suffix>_link', case-insensitive.

    Unitree's Revo2 URDF names left links '*_Link' and right links without the suffix."""
    want = {f"{side}_{suffix}".lower(), f"{side}_{suffix}_link".lower()}
    if isinstance(spec_or_model, mujoco.MjSpec):
        for b in spec_or_model.bodies:
            if b.name.lower() in want:
                return b
    else:
        for i in range(spec_or_model.nbody):
            if spec_or_model.body(i).name.lower() in want:
                return spec_or_model.body(i).name
    raise KeyError(f"{side}_{suffix}")


PALM_BODIES = ("hand_palm_link", "base_link", "base2_link")


def geom_vertices(model: mujoco.MjModel, g: int) -> np.ndarray:
    """Vertices of a mesh geom (or the 8 corners of a box geom) in its body's frame."""
    if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
    elif model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
        v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * model.geom_size[g]
    else:
        return np.zeros((0, 3))
    mat = np.zeros(9); mujoco.mju_quat2Mat(mat, model.geom_quat[g])
    return v @ mat.reshape(3, 3).T + model.geom_pos[g]


def fit_primitive(v: np.ndarray, kind: str) -> dict:
    """Principal-axis fit of a capsule (finger links) or box (palm) to mesh vertices."""
    c = v.mean(0)
    w, U = np.linalg.eigh(np.cov((v - c).T))
    U = U[:, ::-1]                                    # columns: major -> minor axis
    if np.linalg.det(U) < 0:
        U[:, 2] *= -1
    loc = (v - c) @ U
    if kind == "box":
        lo, hi = np.percentile(loc, 1, axis=0), np.percentile(loc, 99, axis=0)
        q = np.zeros(4); mujoco.mju_mat2Quat(q, U.flatten())
        return dict(type="box", pos=(c + U @ ((lo + hi) / 2)).tolist(), size=((hi - lo) / 2).tolist(), quat=q.tolist())
    t = loc[:, 0]
    rad = np.linalg.norm(loc[:, 1:], axis=1)
    r = float(np.percentile(rad, 90))
    a, b = np.percentile(t, 1) + r, np.percentile(t, 99) - r
    if b - a < 2e-3:                                  # short, fat link: sphere
        return dict(type="sphere", pos=(c + U[:, 0] * (a + b) / 2).tolist(), size=[r])
    return dict(type="capsule", fromto=(c + U[:, 0] * a).tolist() + (c + U[:, 0] * b).tolist(), size=[r])


def primitive_hand_collisions(spec: mujoco.MjSpec, raw: mujoco.MjModel, roots: list[str]) -> list[dict]:
    """Replace every collision geom of the hands with a fitted primitive (requirement 1.2:
    collision geometry). Mesh convex hulls fill in the concave finger pads and give
    flickering edge contacts in grasps; fitted capsules/boxes are standard in dexterous sim.
    Visual geoms (contype 0) are kept. The same procedure is applied to both hands."""
    log = []
    for side in ("left", "right"):
        hand_bodies = []
        for b in spec.bodies:
            base = b.name.lower().removeprefix(side + "_")
            if b.name.lower().startswith(side) and (base in PALM_BODIES or
                                                    any(base.startswith(r.lower()) for r in roots)):
                stack = [b]
                while stack:
                    x = stack.pop(); hand_bodies.append(x); stack.extend(x.bodies)
        for b in {x.name: x for x in hand_bodies}.values():
            bid = raw.body(b.name).id
            raw_geoms = [g for g in range(raw.ngeom) if raw.geom_bodyid[g] == bid]
            for sg, g in zip(b.geoms, raw_geoms):
                if sg.contype == 0 and sg.conaffinity == 0:
                    continue                          # visual geom
                v = geom_vertices(raw, g)
                if len(v) < 4:
                    continue
                if np.ptp(v, 0).max() < 3e-3:         # sub-mm marker mesh (Revo2 *_tip links)
                    sg.contype = sg.conaffinity = 0
                    log.append(dict(body=b.name, type="disabled_marker"))
                    continue
                kind = "box" if b.name.lower().removeprefix(side + "_") in PALM_BODIES else "capsule"
                fit = fit_primitive(v, kind)
                sg.meshname = ""
                if kind == "box":
                    sg.type = mujoco.mjtGeom.mjGEOM_BOX
                    sg.pos, sg.quat, sg.size = fit["pos"], fit["quat"], fit["size"]
                elif fit["type"] == "sphere":
                    sg.type = mujoco.mjtGeom.mjGEOM_SPHERE
                    sg.pos, sg.quat, sg.size = fit["pos"], [1, 0, 0, 0], fit["size"] + [0, 0]
                else:
                    sg.type = mujoco.mjtGeom.mjGEOM_CAPSULE
                    sg.fromto, sg.size = fit["fromto"], fit["size"] + [0, 0]
                sg.friction = [1.0, 0.01, 0.001]
                sg.condim = 4
                log.append(dict(body=b.name, **{k: np.round(v_, 4).tolist() if isinstance(v_, list) else v_
                                                for k, v_ in fit.items()}))
    return log


def palm_offset(model: mujoco.MjModel, wrist: str, roots: list[str]) -> np.ndarray:
    """Centroid of finger-root link origins, expressed in the wrist_yaw frame (at qpos0)."""
    d = mujoco.MjData(model)
    mujoco.mj_kinematics(model, d)
    w = model.body(wrist).id
    R = d.xmat[w].reshape(3, 3)
    pts = [R.T @ (d.xpos[model.body(r).id] - d.xpos[w]) for r in roots]
    return np.mean(pts, axis=0)


def tip_offset(model: mujoco.MjModel, body_name: str) -> np.ndarray:
    """Farthest mesh vertex of a link from its origin, in the link frame (fingertip estimate)."""
    bid = model.body(body_name).id
    best, best_d = np.zeros(3), 0.0
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != bid or model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
        R = model.geom_quat[g]
        mat = np.zeros(9); mujoco.mju_quat2Mat(mat, R)
        v = v @ mat.reshape(3, 3).T + model.geom_pos[g]
        d = np.linalg.norm(v, axis=1)
        i = int(np.argmax(d))
        if d[i] > best_d:
            best, best_d = v[i], d[i]
    return best


def load_urdf(urdf: pathlib.Path) -> mujoco.MjSpec:
    """URDF -> MjSpec with absolute mesh paths (MuJoCo 3.x strips URDF mesh dirs, 4.x keeps
    them; absolute paths work for both and survive grafting between specs)."""
    spec = mujoco.MjSpec.from_file(str(urdf))
    spec.compiler.meshdir = ""
    for mesh in spec.meshes:
        mesh.file = str(urdf.parent / "meshes" / pathlib.Path(mesh.file).name)
    return spec


def replace_hands(spec: mujoco.MjSpec, donor_urdf: pathlib.Path) -> list[dict]:
    """Delete the Dex3 hands under each wrist_yaw_link and graft the donor's hands there."""
    donor = load_urdf(donor_urdf)
    # attach_body copies all donor mesh assets; prefix their names to avoid clashes with the
    # body model's identically named meshes (body/joint names are left unchanged)
    for g in donor.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_MESH:
            g.meshname = "revo2_" + g.meshname
    for mesh in donor.meshes:
        mesh.name = "revo2_" + mesh.name
    log = []
    for side in ("left", "right"):
        wrist = find_body(spec, side, "wrist_yaw_link")
        for root in HAND_ROOTS["dex3"]:
            spec.delete(find_body(spec, side, root))
        dwrist = find_body(donor, side, "wrist_yaw_link")
        for child in list(dwrist.bodies):
            # frame at the wrist origin: the child keeps its own pos/quat (the mount transform)
            wrist.add_frame().attach_body(child, "", "")
            log.append(dict(side=side, body=child.name, mount_pos=list(child.pos), mount_quat=list(child.quat)))
    used = {g.meshname for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH}
    for mesh in list(spec.meshes):       # drop meshes nothing uses (removed Dex3 hands, donor body)
        if mesh.name not in used:
            spec.delete(mesh)
    return log


def build(hand: str, out_dir: pathlib.Path) -> dict:
    cfg = HANDS[hand]
    spec = load_urdf(cfg["body_urdf"])
    graft = replace_hands(spec, cfg["hand_urdf"]) if cfg["hand_urdf"] else []
    cfg = dict(cfg, urdf=cfg["hand_urdf"] or cfg["body_urdf"])   # mimics come from the hand's URDF
    spec.modelname = f"g1_29dof_{hand}"
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10.0

    raw_spec = spec.copy()
    raw_spec.compiler.fusestatic = False      # keep palm links as bodies (geom <-> spec mapping)
    raw = raw_spec.compile()  # for mesh-based fits and tip estimation (before edits)

    # 1) remove zero-range joints (degenerate 'tip' revolutes) -> welded links
    removed = []
    for j in list(spec.joints):
        lo, hi = j.range
        if j.type == mujoco.mjtJoint.mjJNT_HINGE and abs(hi - lo) < 1e-9:
            removed.append(j.name)
            spec.delete(j)

    jnames = {j.name for j in spec.joints}

    # 2) URDF mimic -> equality constraints  (q_dep = offset + mult * q_src)
    #    MuJoCo >= 4 already imports <mimic> as joint equalities; only add missing ones.
    mimics = []
    existing = {(e.name1, e.name2) for e in spec.equalities if e.type == mujoco.mjtEq.mjEQ_JOINT}
    for dep, src, mult, off in urdf_mimics(cfg["urdf"]):
        if (dep, src) in existing:
            mimics.append(dict(dependent=dep, source=src, multiplier=mult, offset=off, imported=True))
            continue
        if dep in jnames and src in jnames:
            eq = spec.add_equality(type=mujoco.mjtEq.mjEQ_JOINT, name1=dep, name2=src,
                                   solref=[0.005, 1.0])
            data = np.zeros(len(eq.data))  # 11 in MuJoCo 3.x, 12 in 4.x
            data[:2] = [off, mult]          # polycoef: q_dep = off + mult * q_src
            eq.data = data
            mimics.append(dict(dependent=dep, source=src, multiplier=mult, offset=off))

    # 3) actuators
    actuators = []
    hand_active = {f"{s}_{a}" for s in ("left", "right") for a in cfg["active"]}
    for j in spec.joints:
        if j.name in hand_active:
            kp, kv = cfg["kp"], cfg["kv"]
        elif any(k in j.name for k in BODY_KP):
            key = next(k for k in BODY_KP if k in j.name)
            kp = BODY_KP[key]; kv = 0.05 * kp
        else:
            continue  # passive / coupled hand joints
        a = spec.add_actuator(name=f"act_{j.name}", target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_position(kp=kp, kv=kv)
        a.ctrlrange = j.range
        a.ctrllimited = True
        # np.maximum: these are scalars in MuJoCo 3.x and arrays in 4.x
        j.armature = np.maximum(j.armature, 0.001 if j.name in hand_active else 0.01)
        j.damping = np.maximum(j.damping, 0.01 if j.name in hand_active else 0.5)
        actuators.append(j.name)

    # 3a) hand collision geometry -> fitted primitives (same procedure for both hands)
    roots = [r for r in cfg["finger_roots"]]
    prim_log = primitive_hand_collisions(spec, raw, roots)

    # 3b) self-collision: URDF meshes compile to convex hulls that overlap at qpos0
    #     (thumb links vs wrist_pitch / palm). Exclude hand-link <-> wrist/palm pairs only;
    #     finger-finger and hand-object contacts remain active.
    excludes = []
    for side in ("left", "right"):
        wrist_bodies = [find_body(spec, side, n).name for n in ("wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")]
        root_names = {find_body(raw, side, r + "_link") for r in cfg["finger_roots"]}
        hand_bodies = set()
        for b in spec.bodies:
            if b.name in root_names:
                stack = [b]
                while stack:
                    x = stack.pop(); hand_bodies.add(x.name); stack.extend(x.bodies)
        # non-finger bodies hanging off the wrist (e.g. Revo2 'base_link' housing)
        wy = find_body(spec, side, "wrist_yaw_link")
        stack = list(wy.bodies)
        while stack:
            x = stack.pop()
            if x.name not in hand_bodies:
                wrist_bodies.append(x.name); stack.extend(x.bodies)
        for hb in sorted(hand_bodies):
            for wb in wrist_bodies:
                spec.add_exclude(bodyname1=wb, bodyname2=hb)
                excludes.append([wb, hb])
    # ideal gravity compensation on arms + hands (stands in for the feed-forward term of the
    # real low-level controller; documented in report)
    for side in ("left", "right"):          # whole arm subtree, incl. hand housings
        stack = [find_body(spec, side, "shoulder_pitch_link")]
        while stack:
            b = stack.pop(); b.gravcomp = 1.0; stack.extend(b.bodies)

    # 4) sites + sensors
    sites = {}
    for side in ("left", "right"):
        wrist = find_body(spec, side, "wrist_yaw_link")
        roots = [find_body(raw, side, r + "_link") for r in cfg["finger_roots"]]
        poff = palm_offset(raw, wrist.name, roots)
        wrist.add_site(name=f"{side}_palm", pos=poff.tolist(), size=[0.01, 0, 0], rgba=[0, 0, 1, 0.3])
        sites[f"{side}_palm"] = dict(body=wrist.name, pos=np.round(poff, 4).tolist())
        for finger, link in cfg["tips"].items():
            body = find_body(spec, side, link)
            off = tip_offset(raw, body.name)
            name = f"{side}_{finger}_tip"
            body.add_site(name=name, pos=off.tolist(), size=[0.012, 0, 0],
                          type=mujoco.mjtGeom.mjGEOM_SPHERE, rgba=[1, 0, 0, 0.3])
            spec.add_sensor(name=f"touch_{name}", type=mujoco.mjtSensor.mjSENS_TOUCH,
                            objtype=mujoco.mjtObj.mjOBJ_SITE, objname=name)
            sites[name] = dict(body=body.name, pos=np.round(off, 4).tolist())

    model = spec.compile()
    out_dir.mkdir(parents=True, exist_ok=True)
    xml_path = out_dir / f"g1_{hand}.xml"
    xml_path.write_text(spec.to_xml())

    vel = urdf_velocity_limits(cfg["urdf"])
    hand_vel = {f"{s}_{a}": vel[f"{s}_{a}"] for s in ("left", "right") for a in cfg["active"]}
    info = dict(hand=hand, hand_velocity_limits=hand_vel, body_urdf=str(HANDS[hand]["body_urdf"].relative_to(ROOT)),
                hand_urdf=str(cfg["urdf"].relative_to(ROOT)), graft=graft, nq=model.nq, nu=model.nu,
                neq=model.neq, removed_zero_range_joints=removed, mimic_couplings=mimics,
                actuated_joints=actuators, sites=sites, contact_excludes=len(excludes),
                collision_primitives=prim_log)
    (out_dir / f"g1_{hand}.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    # empty attach prefix is intentional (names must match the URDF); the XML round trip is
    # verified in tests/test_assets.py::test_xml_roundtrip
    warnings.filterwarnings("ignore", message="Attaching a spec with an empty prefix")
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "assets" / "build"))
    args = ap.parse_args()
    for hand in BUILD_VARIANTS:
        info = build(hand, pathlib.Path(args.out))
        print(f"{hand}: nq={info['nq']} nu={info['nu']} neq={info['neq']} "
              f"removed={len(info['removed_zero_range_joints'])} sites={len(info['sites'])}")


if __name__ == "__main__":
    main()
