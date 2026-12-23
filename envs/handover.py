"""Bimanual handover on a fixed-base Unitree G1_29DoF (MuJoCo).

Task: the right hand grasps an object on the table, transfers it to the left hand (both
hands holding it at some point, object never set down in between), the right hand releases,
and the left hand places it at a target zone. No teleportation: the object is only ever
moved by physics.

One class serves both embodiments (hand="dex3" | "revo2"). Its observation and action
spaces are the *native* spaces of that hand. Mapping between embodiments is the job of
the retargeting layer (retarget/), not of the environment.

Action (normalised to [-1, 1]), per side, right then left:
  d_palm_pos (3)  -> palm target position delta, up to MAX_DPOS per control step
  d_palm_rot (3)  -> palm target rotation delta (axis-angle), up to MAX_DROT per step
  hand (n_hand)   -> absolute hand joint targets, mapped linearly onto ctrlrange
Palm targets go through damped least-squares IK on the 7 arm joints -> PD joint targets.

Control 50 Hz, physics 500 Hz. Episodes last at most T_MAX seconds.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pathlib
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BUILD = ROOT / "assets" / "build"

CONTROL_DT = 0.02
T_MAX = 12.0
MAX_DPOS = 0.01      # m per control step (0.5 m/s)
MAX_DROT = 0.08      # rad per control step
TABLE_TOP = -0.05    # z of table surface (pelvis frame = world)
# Objects rest on a narrow stand under their middle (source) and are placed on a matching
# stand at the target, so the overhanging ends can be wrapped by either hand. On the bare
# table a 3-4 cm bar leaves no room under it and the hands can only pinch it from the side.
STAND_H = 0.04                       # stand height above the table (m)
STAND_HALF = (0.03, 0.025)           # stand half-extents (x, y): 6 cm deep, 5 cm wide
LIP = (0.0025, 0.006)                # cradle lips along both long edges: half-width, height (m);
                                     # stop released cylinders from rolling off
SUPPORT_TOP = TABLE_TOP + STAND_H
SIDES = ("right", "left")
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
              "wrist_roll", "wrist_pitch", "wrist_yaw")
HAND_ACTIVE = {
    "dex3": ("hand_thumb_0", "hand_thumb_1", "hand_thumb_2", "hand_index_0", "hand_index_1",
             "hand_middle_0", "hand_middle_1"),
    "revo2": ("thumb_metacarpal", "thumb_proximal", "index_proximal", "middle_proximal",
              "ring_proximal", "pinky_proximal"),
}
FINGERS = {"dex3": ("thumb", "index", "middle"),
           "revo2": ("thumb", "index", "middle", "ring", "pinky")}

# Object library: elongated objects lying on the table along the world y axis, so that the
# right hand can hold one end and the left hand the other during the handover.
# name -> (geom type, MuJoCo size, rest height of the centre above the table).
# Body frame: long axis = y, up = z (cylinders/capsules are rotated inside the body).
OBJECTS = {
    "bar":       ("box", (0.015, 0.12, 0.015), 0.015),
    "plank":     ("box", (0.012, 0.12, 0.022), 0.022),
    "rod":       ("cylinder", (0.015, 0.12), 0.015),
    "thick_rod": ("cylinder", (0.020, 0.11), 0.020),
    "capsule":   ("capsule", (0.018, 0.10), 0.018),   # held-out
    # Additional held-out objects (DEVIATIONS L24), added Dec 22 after the first test round. Each lies
    # outside the training family on one axis: a new shape class (ellipsoid: curved, tapering
    # cross-section), a thinner cross-section (rod radius 1.0 cm vs 1.3-2.3 cm in training) and a taller,
    # thinner box (6 cm tall, 2 cm thick vs at most 4.4 x 2.8 cm in training).
    "ellipsoid":  ("ellipsoid", (0.020, 0.12, 0.020), 0.020),
    "thin_rod":   ("cylinder", (0.010, 0.12), 0.010),
    "tall_plank": ("box", (0.010, 0.12, 0.030), 0.030),
}
TRAIN_OBJECTS = ("bar", "plank", "rod", "thick_rod")
HELDOUT_OBJECTS = ("capsule", "ellipsoid", "thin_rod", "tall_plank")
ROT_LEAD_MAX = 0.35   # max angle between the commanded and the actual palm orientation (rad)
GRASP_OFFSET = 0.07   # grasp points at +-7 cm along the long axis (right hand: -y end)


@dataclasses.dataclass
class TaskConfig:
    """One evaluation configuration (see configs/eval_matrix.yaml)."""
    objects: tuple[str, ...] = TRAIN_OBJECTS
    obj_xy: tuple[float, float] = (0.32, -0.10)
    obj_xy_noise: float = 0.0          # uniform +- (m)
    obj_yaw_range: tuple[float, float] = (0.0, 0.0)   # rad, sampled uniformly
    target_xy: tuple[float, float] = (0.30, 0.12)
    target_noise: float = 0.0
    mass_scale: tuple[float, float] = (1.0, 1.0)
    friction: tuple[float, float] = (1.0, 1.0)
    actuator_gain_scale: tuple[float, float] = (1.0, 1.0)
    obj_mass: float = 0.10
    size_scale: tuple[float, float] = (1.0, 1.0)     # cross-section (radius / width / height) scale
    length_scale: tuple[float, float] = (1.0, 1.0)   # long-axis scale

    @classmethod
    def from_dict(cls, d: dict) -> "TaskConfig":
        d = {k: (tuple(v) if isinstance(v, list) else v) for k, v in d.items()}
        return cls(**d)


def obj_half_extents(name: str, size=None) -> tuple[float, float, float]:
    """Axis-aligned half-extents in the object's frame (long axis = y). `size` overrides the
    nominal geom size (per-episode size randomisation)."""
    kind, nominal, _ = OBJECTS[name]
    size = nominal if size is None else size
    if kind in ("box", "ellipsoid"):
        return tuple(size[:3])
    r, h = size[0], size[1]
    return (r, h + (r if kind == "capsule" else 0.0), r)


PHASE_CLOCK_S = 3.0   # time-in-phase observation saturates after this many seconds

PHASES = ("reach", "grasp_R", "lift", "both_hold", "release_R", "place", "done")


class HandoverEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(1 / CONTROL_DT)}

    def __init__(self, hand: str = "dex3", config: TaskConfig | dict | None = None,
                 render_size: tuple[int, int] = (480, 640)):
        assert hand in HAND_ACTIVE
        self.hand = hand
        self.cfg = config if isinstance(config, TaskConfig) else TaskConfig.from_dict(config or {})
        self.model = self._load_scene()
        self.data = mujoco.MjData(self.model)
        self.n_sub = int(round(CONTROL_DT / self.model.opt.timestep))
        self._index_model()
        self._nominal = dict(mass=self.model.body_mass.copy(), inertia=self.model.body_inertia.copy(),
                             friction=self.model.geom_friction.copy(), gain=self.model.actuator_gainprm.copy(),
                             bias=self.model.actuator_biasprm.copy(), geom_size=self.model.geom_size.copy(),
                             geom_rbound=self.model.geom_rbound.copy(), geom_aabb=self.model.geom_aabb.copy())
        self.n_hand = len(HAND_ACTIVE[hand])
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2 * (6 + self.n_hand),), np.float32)
        self._render_size = render_size
        self._renderer = None
        self.reset(seed=0)
        obs_dim = self._obs().shape[0]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)

    # ------------------------------------------------------------------ scene
    def _load_scene(self) -> mujoco.MjModel:
        """Compiled scene, cached as one binary .mjb next to the robot MJCF.

        Compiling from XML reads ~70 STL meshes; with many parallel workers on a network
        filesystem that is slow and flaky, so workers load the cached binary instead.
        The cache is rebuilt whenever the robot MJCF or this file is newer than it."""
        cache = BUILD / f"scene_{self.hand}.mjb"
        deps = [BUILD / f"g1_{self.hand}.xml", pathlib.Path(__file__)]
        if cache.exists() and cache.stat().st_mtime > max(f.stat().st_mtime for f in deps):
            return mujoco.MjModel.from_binary_path(str(cache))
        model = self._build_scene()
        tmp = cache.with_suffix(f".{os.getpid()}.tmp")
        mujoco.mj_saveModel(model, str(tmp), None)
        os.replace(tmp, cache)          # atomic: concurrent workers never see a partial file
        return model

    def _build_scene(self) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(str(BUILD / f"g1_{self.hand}.xml"))
        wb = spec.worldbody
        spec.visual.headlight.ambient = [0.4, 0.4, 0.4]
        wb.add_light(pos=[0.5, 0, 1.5], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6])
        wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                    pos=[0, 0, -0.79], rgba=[0.3, 0.3, 0.35, 1])
        table = wb.add_body(name="table", pos=[0.40, 0.0, TABLE_TOP - 0.02])
        table.add_geom(name="table_top", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.20, 0.40, 0.02],
                       rgba=[0.55, 0.45, 0.35, 1], friction=[1.0, 0.005, 0.0001])
        for name, rgba in (("stand_src", [0.4, 0.4, 0.45, 1]), ("stand_tgt", [0.2, 0.6, 0.3, 1])):
            sb = wb.add_body(name=name, pos=[0.3, 0.0, TABLE_TOP])
            sb.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX,
                        size=[STAND_HALF[0], STAND_HALF[1], STAND_H / 2],
                        pos=[0, 0, STAND_H / 2], rgba=rgba, friction=[1.0, 0.005, 0.0001])
            for k, sx in enumerate((-1, 1)):
                sb.add_geom(name=f"{name}_lip{k}", type=mujoco.mjtGeom.mjGEOM_BOX,
                            size=[LIP[0], STAND_HALF[1], LIP[1] / 2],
                            pos=[sx * (STAND_HALF[0] - LIP[0]), 0, STAND_H + LIP[1] / 2], rgba=rgba,
                            friction=[1.0, 0.005, 0.0001])
        wb.add_site(name="target", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.001, 0],
                    pos=[0.30, 0.18, SUPPORT_TOP + 0.001], rgba=[0, 0.8, 0, 0.5])
        wb.add_site(name="handover_pt", size=[0.01, 0, 0], pos=[0.32, 0.0, 0.10], rgba=[1, 1, 0, 0.3])
        for i, (name, (gtype, size, _)) in enumerate(OBJECTS.items()):
            b = wb.add_body(name=f"obj_{name}", pos=[10.0 + i, 0, -0.75])
            b.add_freejoint(name=f"obj_{name}_free")
            along_y = [0.7071068, 0.7071068, 0, 0] if gtype in ("cylinder", "capsule") else [1, 0, 0, 0]
            b.add_geom(name=f"obj_{name}_geom", type=getattr(mujoco.mjtGeom, f"mjGEOM_{gtype.upper()}"),
                       quat=along_y,
                       size=list(size) + [0] * (3 - len(size)), mass=self.cfg.obj_mass,
                       condim=4, friction=[1.0, 0.01, 0.001], rgba=[0.9, 0.3, 0.2, 1],
                       solref=[0.004, 1.0])
        cam = wb.add_camera(name="front", pos=[1.05, 0.0, 0.45], mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY,
                            targetbody="table")
        cam.fovy = 50
        return spec.compile()

    def _index_model(self):
        m = self.model
        self.arm_jid = {s: [m.joint(f"{s}_{j}_joint").id for j in ARM_JOINTS] for s in SIDES}
        self.arm_qadr = {s: np.array([m.jnt_qposadr[j] for j in self.arm_jid[s]]) for s in SIDES}
        self.arm_dadr = {s: np.array([m.jnt_dofadr[j] for j in self.arm_jid[s]]) for s in SIDES}
        self.arm_act = {s: np.array([m.actuator(f"act_{s}_{j}_joint").id for j in ARM_JOINTS]) for s in SIDES}
        names = HAND_ACTIVE[self.hand]
        self.hand_act = {s: np.array([m.actuator(f"act_{s}_{j}_joint").id for j in names]) for s in SIDES}
        self.hand_qadr = {s: np.array([m.jnt_qposadr[m.actuator_trnid[a, 0]] for a in self.hand_act[s]])
                          for s in SIDES}
        # hand joint velocity limits from the URDF (rad/s), enforced as a target rate limit
        info = json.loads((BUILD / f"g1_{self.hand}.json").read_text())
        self.hand_vmax = {s: np.array([info["hand_velocity_limits"][f"{s}_{j}_joint"] for j in names])
                          for s in SIDES}
        self.palm_sid = {s: m.site(f"{s}_palm").id for s in SIDES}
        self.tip_sid = {s: [m.site(f"{s}_{f}_tip").id for f in FINGERS[self.hand]] for s in SIDES}
        self.touch_adr = {s: [m.sensor_adr[m.sensor(f"touch_{s}_{f}_tip").id] for f in FINGERS[self.hand]]
                          for s in SIDES}
        self.target_sid = m.site("target").id
        self.handover_sid = m.site("handover_pt").id
        self.table_gid = m.geom("table_top").id
        self.stand_gid = {k: m.geom(f"stand_{k}").id for k in ("src", "tgt")}
        self.stand_bid = {k: m.body(f"stand_{k}").id for k in ("src", "tgt")}
        self.stand_geoms = {k: {g for g in range(m.ngeom) if m.geom_bodyid[g] == self.stand_bid[k]}
                            for k in ("src", "tgt")}
        self.support_gids = {self.table_gid, *self.stand_geoms["src"], *self.stand_geoms["tgt"]}
        self.obj_bid = {n: m.body(f"obj_{n}").id for n in OBJECTS}
        self.obj_gid = {n: m.geom(f"obj_{n}_geom").id for n in OBJECTS}
        self.obj_qadr = {n: m.jnt_qposadr[m.joint(f"obj_{n}_free").id] for n in OBJECTS}
        self.obj_dadr = {n: m.jnt_dofadr[m.joint(f"obj_{n}_free").id] for n in OBJECTS}

        # geom -> (side, group) for contact classification; group in fingers + ("palm",)
        self.geom_group: dict[int, tuple[str, str]] = {}
        for g in range(m.ngeom):
            b = m.geom_bodyid[g]
            bname = m.body(b).name.lower()
            for s in SIDES:
                if not bname.startswith(s):
                    continue
                f = next((f for f in FINGERS[self.hand] if f in bname), None)
                if f is not None:
                    self.geom_group[g] = (s, f)
                elif any(k in bname for k in ("wrist_yaw", "base_link", "base2_link", "palm")):
                    self.geom_group[g] = (s, "palm")
                elif any(k in bname for k in ("wrist", "elbow", "shoulder")):
                    self.geom_group[g] = (s, "arm")
        self.q_nominal = self._solve_start_pose()

    # palm-down start ("handshake" palm frame rotated about x so the palm normal points down)
    START_PALM = {"right": ((0.24, -0.20, 0.16), -np.pi / 2), "left": ((0.24, 0.20, 0.16), np.pi / 2)}

    def _solve_start_pose(self) -> dict[str, np.ndarray]:
        """Kinematic IK for the start posture: each palm above its side of the table, palm
        down, fingers forward. Same targets for both embodiments, so episodes start from the
        same palm poses."""
        m = self.model
        d = mujoco.MjData(m)
        q_nom = {}
        for s in SIDES:
            qadr, dadr = self.arm_qadr[s], self.arm_dadr[s]
            rng = m.jnt_range[self.arm_jid[s]]
            d.qpos[qadr] = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]  # elbow bent seed
            e = np.zeros(6)
            target = np.array(self.START_PALM[s][0])
            ang = self.START_PALM[s][1]
            c, si = np.cos(ang), np.sin(ang)
            R_t = np.array([[1, 0, 0], [0, c, -si], [0, si, c]])
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            for _ in range(300):
                mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                sid = self.palm_sid[s]
                mujoco.mj_jacSite(m, d, jp, jr, sid)
                J = np.vstack([jp, jr])[:, dadr]
                R = d.site_xmat[sid].reshape(3, 3)
                qe = np.zeros(4); mujoco.mju_mat2Quat(qe, (R_t @ R.T).flatten())
                er = np.zeros(3); mujoco.mju_quat2Vel(er, qe, 1.0)
                e = np.concatenate([target - d.site_xpos[sid], er])
                dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
                d.qpos[qadr] = np.clip(d.qpos[qadr] + 0.5 * dq, rng[:, 0], rng[:, 1])
            q_nom[s] = d.qpos[qadr].copy()
            self.start_pose_err = getattr(self, "start_pose_err", {})
            self.start_pose_err[s] = float(np.linalg.norm(e[:3]))
        return q_nom

    # ------------------------------------------------------------------ reset
    def reset(self, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        m, d, rng = self.model, self.data, self.np_random
        if options and "config" in options:
            c = options["config"]
            self.cfg = c if isinstance(c, TaskConfig) else TaskConfig.from_dict(c)
        cfg = self.cfg
        mujoco.mj_resetData(m, d)
        # restore nominal physics, then randomise
        m.body_mass[:] = self._nominal["mass"]; m.body_inertia[:] = self._nominal["inertia"]
        m.geom_friction[:] = self._nominal["friction"]
        m.actuator_gainprm[:] = self._nominal["gain"]; m.actuator_biasprm[:] = self._nominal["bias"]
        m.geom_size[:] = self._nominal["geom_size"]; m.geom_rbound[:] = self._nominal["geom_rbound"]
        m.geom_aabb[:] = self._nominal["geom_aabb"]

        self.obj = cfg.objects[rng.integers(len(cfg.objects))]
        b, g = self.obj_bid[self.obj], self.obj_gid[self.obj]
        ms = rng.uniform(*cfg.mass_scale)
        m.body_mass[b] *= ms; m.body_inertia[b] *= ms
        m.geom_friction[g, 0] = rng.uniform(*cfg.friction)
        gs = rng.uniform(*cfg.actuator_gain_scale)
        for s in SIDES:
            for a in self.hand_act[s]:
                m.actuator_gainprm[a, 0] *= gs; m.actuator_biasprm[a, 1] *= gs

        # object size randomisation (cross-section and length), collision bounds kept consistent
        kind = OBJECTS[self.obj][0]
        sc, ln = rng.uniform(*cfg.size_scale), rng.uniform(*cfg.length_scale)
        if kind in ("box", "ellipsoid"):
            m.geom_size[g] *= [sc, ln, sc]
        else:
            m.geom_size[g, 0] *= sc; m.geom_size[g, 1] *= ln
        self.obj_extents = np.array(obj_half_extents(self.obj, m.geom_size[g]))
        # bounds in the geom frame (cylinders/capsules: axis = geom z)
        ext_geom = self.obj_extents if kind in ("box", "ellipsoid") else self.obj_extents[[0, 2, 1]]
        m.geom_aabb[g] = [0, 0, 0, *ext_geom]
        m.geom_rbound[g] = float(np.linalg.norm(ext_geom)) if kind == "box" else float(max(ext_geom)) if kind == "ellipsoid" else float(self.obj_extents[1] if kind == "capsule" else np.hypot(self.obj_extents[0], self.obj_extents[1]))
        # place active object on the support, park the rest
        half_h = self.obj_extents[2]
        xy = np.array(cfg.obj_xy) + rng.uniform(-cfg.obj_xy_noise, cfg.obj_xy_noise, 2)
        yaw = rng.uniform(*cfg.obj_yaw_range)
        for i, n in enumerate(OBJECTS):
            qa = self.obj_qadr[n]
            if n == self.obj:
                d.qpos[qa:qa + 3] = [xy[0], xy[1], SUPPORT_TOP + half_h + 0.001]
                d.qpos[qa + 3:qa + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            else:
                d.qpos[qa:qa + 3] = [10.0 + i, 0, -0.79 + 0.07]
                d.qpos[qa + 3:qa + 7] = [1, 0, 0, 0]
        txy = np.array(cfg.target_xy) + rng.uniform(-cfg.target_noise, cfg.target_noise, 2)
        m.site_pos[self.target_sid][:2] = txy
        # stands: source under the object's centre (same yaw), target under the target site
        m.body_pos[self.stand_bid["src"]][:2] = xy
        m.body_quat[self.stand_bid["src"]] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        m.body_pos[self.stand_bid["tgt"]][:2] = txy

        # arms at nominal pose, hands open
        for s in SIDES:
            d.qpos[self.arm_qadr[s]] = self.q_nominal[s]
            d.ctrl[self.arm_act[s]] = self.q_nominal[s]
            d.ctrl[self.hand_act[s]] = self._hand_open(s)
            d.qpos[self.hand_qadr[s]] = self._hand_open(s)
        mujoco.mj_forward(m, d)
        for _ in range(50):                      # settle
            mujoco.mj_step(m, d)
        self.palm_target = {s: (d.site_xpos[self.palm_sid[s]].copy(),
                                d.site_xmat[self.palm_sid[s]].reshape(3, 3).copy()) for s in SIDES}
        self.prev_action = np.zeros(self.action_space.shape, np.float32)
        self.t = 0
        self.phase = 0
        self.phase_t = 0                         # control steps since the current phase began
        self.lift_z0 = d.xpos[b][2]
        # contact flags of the settled scene (not the previous episode's last step)
        touch, _, _, ot, _ = self._contacts()
        self._touch, self._obj_table = touch, ot
        self.events = dict(drop=False, dropped_phase=None, hand_hand_steps=0, hand_table_steps=0,
                           max_contact_force=0.0, excess_force_steps=0, joint_limit_steps=0,
                           cmd_saturation_steps=0, phase_times={}, ik_err_pos=[], ik_err_rot=[])
        self._potential = self._phi()
        return self._obs(), self._info()

    def _hand_open(self, s):
        """Open hand = joint value closest to 0 within ctrlrange (all fingers extended)."""
        r = self.model.actuator_ctrlrange[self.hand_act[s]]
        return np.clip(0.0, r[:, 0], r[:, 1])

    def hand_action_from_q(self, s: str, q: np.ndarray) -> np.ndarray:
        """Inverse of the hand action map: joint targets (rad) -> normalised action in [-1, 1]."""
        r = self.model.actuator_ctrlrange[self.hand_act[s]]
        return np.clip(2 * (np.asarray(q) - r[:, 0]) / (r[:, 1] - r[:, 0]) - 1, -1, 1)

    def hand_open_action(self, s: str) -> np.ndarray:
        return self.hand_action_from_q(s, self._hand_open(s))

    # ------------------------------------------------------------------ control
    def _ik(self, s: str, pos_t: np.ndarray, rot_t: np.ndarray) -> np.ndarray:
        m, d = self.model, self.data
        sid = self.palm_sid[s]
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv))
        mujoco.mj_jacSite(m, d, jp, jr, sid)
        J = np.vstack([jp, jr])[:, self.arm_dadr[s]]
        e_pos = pos_t - d.site_xpos[sid]
        R = d.site_xmat[sid].reshape(3, 3)
        q_err = np.zeros(4); mujoco.mju_mat2Quat(q_err, (rot_t @ R.T).flatten())
        e_rot = np.zeros(3); mujoco.mju_quat2Vel(e_rot, q_err, 1.0)
        e = np.concatenate([e_pos, 0.5 * e_rot])
        lam = 0.05
        JJt = J @ J.T + lam ** 2 * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, e)
        # null-space pull toward nominal posture
        q = d.qpos[self.arm_qadr[s]]
        N = np.eye(7) - J.T @ np.linalg.solve(JJt, J)
        dq += N @ (0.05 * (self.q_nominal[s] - q))
        dq = np.clip(dq, -0.15, 0.15)
        self.events["ik_err_pos"].append(float(np.linalg.norm(e_pos)))
        self.events["ik_err_rot"].append(float(np.linalg.norm(e_rot)))
        rng = m.jnt_range[self.arm_jid[s]]
        return np.clip(q + dq, rng[:, 0], rng[:, 1])

    def step(self, action: np.ndarray):
        m, d = self.model, self.data
        a = np.clip(np.asarray(action, np.float64), -1, 1)
        nh = self.n_hand
        for i, s in enumerate(SIDES):
            seg = a[i * (6 + nh):(i + 1) * (6 + nh)]
            pos, R = self.palm_target[s]
            pos = pos + MAX_DPOS * seg[:3]
            dR = np.zeros(9); qd = np.zeros(4)
            mujoco.mju_axisAngle2Quat(qd, seg[3:6] / (np.linalg.norm(seg[3:6]) + 1e-9),
                                      MAX_DROT * np.linalg.norm(seg[3:6]))
            mujoco.mju_quat2Mat(dR, qd)
            R = dR.reshape(3, 3) @ R
            # keep the target within reach of the current palm (prevents wind-up)
            cur = d.site_xpos[self.palm_sid[s]]
            off = pos - cur
            if np.linalg.norm(off) > 0.05:
                pos = cur + 0.05 * off / np.linalg.norm(off)
            # same for orientation: an unreachable rotation target wound up to 60-100 deg from the
            # palm made the IK trade position for rotation (the arm sank while "lifting")
            Rc = d.site_xmat[self.palm_sid[s]].reshape(3, 3)
            qe = np.zeros(4); mujoco.mju_mat2Quat(qe, (R @ Rc.T).flatten())
            ve = np.zeros(3); mujoco.mju_quat2Vel(ve, qe, 1.0)
            ang = np.linalg.norm(ve)
            if ang > ROT_LEAD_MAX:
                qc = np.zeros(4)
                mujoco.mju_axisAngle2Quat(qc, ve / ang, ROT_LEAD_MAX)
                Rm = np.zeros(9); mujoco.mju_quat2Mat(Rm, qc)
                R = Rm.reshape(3, 3) @ Rc
            self.palm_target[s] = (pos, R)
            d.ctrl[self.arm_act[s]] = self._ik(s, pos, R)
            r = m.actuator_ctrlrange[self.hand_act[s]]
            want = r[:, 0] + 0.5 * (seg[6:] + 1) * (r[:, 1] - r[:, 0])
            step = self.hand_vmax[s] * CONTROL_DT          # actuator velocity limit
            d.ctrl[self.hand_act[s]] = d.ctrl[self.hand_act[s]] + np.clip(
                want - d.ctrl[self.hand_act[s]], -step, step)
        for _ in range(self.n_sub):
            mujoco.mj_step(m, d)
        self.t += 1
        self.phase_t += 1
        self._update_events()
        self._update_phase()

        phi = self._phi()
        reward = phi - self._potential
        self._potential = phi
        reward -= 0.01 * float(np.sum((a - self.prev_action) ** 2)) if self.prev_action is not None else 0.0
        self.prev_action = a.astype(np.float32)
        success = PHASES[self.phase] == "done"
        reward += 10.0 * success
        if self.events["drop"]:
            reward -= 2.0
        terminated = success or self.events["drop"]
        truncated = self.t * CONTROL_DT >= T_MAX
        return self._obs(), float(reward), terminated, truncated, self._info()

    # ------------------------------------------------------------------ state
    def _contacts(self):
        """Per-side set of finger groups touching the object; plus misc contact flags."""
        m, d = self.model, self.data
        og = self.obj_gid[self.obj]
        touch = {s: set() for s in SIDES}
        hand_hand = hand_table = obj_table = on_tgt = False
        max_f = 0.0
        f6 = np.zeros(6)
        for i in range(d.ncon):
            c = d.contact[i]
            g1, g2 = c.geom1, c.geom2
            a1, a2 = self.geom_group.get(g1), self.geom_group.get(g2)
            if og in (g1, g2):
                other = a2 if g1 == og else a1
                og2 = g2 if g1 == og else g1
                if other is not None and other[1] != "arm":
                    touch[other[0]].add(other[1])
                    mujoco.mj_contactForce(m, d, i, f6)
                    max_f = max(max_f, abs(f6[0]))
                if og2 in self.support_gids:
                    obj_table = True
                if og2 in self.stand_geoms["tgt"]:
                    on_tgt = True
            elif a1 and a2 and a1[0] != a2[0]:
                hand_hand = True
            elif (a1 and g2 in self.support_gids) or (a2 and g1 in self.support_gids):
                hand_table = True
        self._on_target_stand = on_tgt
        return touch, hand_hand, hand_table, obj_table, max_f

    @staticmethod
    def _holding(groups: set) -> bool:
        return ("thumb" in groups and len(groups) >= 2) or ("palm" in groups and len(groups) >= 3)

    def _update_events(self):
        touch, hh, ht, ot, max_f = self._contacts()
        self._touch, self._obj_table = touch, ot
        ev = self.events
        ev["hand_hand_steps"] += hh
        ev["hand_table_steps"] += ht
        ev["max_contact_force"] = max(ev["max_contact_force"], max_f)
        ev["excess_force_steps"] += max_f > 15.0
        self.last_max_f = max_f
        m, d = self.model, self.data
        for s in SIDES:
            for j in self.arm_jid[s]:
                lo, hi = m.jnt_range[j]
                q = d.qpos[m.jnt_qposadr[j]]
                if q < lo - 0.01 or q > hi + 0.01:
                    ev["joint_limit_steps"] += 1
                    break
            r = m.actuator_ctrlrange[self.hand_act[s]]
            if np.any(np.isclose(d.ctrl[self.hand_act[s]], r[:, 0]) & np.isclose(r[:, 0], r[:, 1])):
                ev["cmd_saturation_steps"] += 1
        obj_z = d.xpos[self.obj_bid[self.obj]][2]
        lifted_once = self.phase >= PHASES.index("lift")
        placing = PHASES[self.phase] in ("place", "done")
        # drop: object hits the table (or falls below it) after lift and before the place phase
        if lifted_once and not placing and (ot or obj_z < SUPPORT_TOP):
            ev["drop"] = True
            ev["dropped_phase"] = PHASES[self.phase]
        if obj_z < TABLE_TOP - 0.1:
            ev["drop"] = True
            ev["dropped_phase"] = ev["dropped_phase"] or PHASES[self.phase]

    def _update_phase(self):
        d = self.data
        hr, hl = self._holding(self._touch["right"]), self._holding(self._touch["left"])
        obj_p = d.xpos[self.obj_bid[self.obj]]
        lifted = obj_p[2] > self.lift_z0 + 0.03 and not self._obj_table
        name = PHASES[self.phase]
        nxt = None
        if name == "reach" and hr:
            nxt = "grasp_R"
        elif name == "grasp_R" and hr and lifted:
            nxt = "lift"
        elif name == "lift" and hr and hl:
            nxt = "both_hold"
        elif name == "both_hold" and hl and not self._touch["right"]:
            nxt = "release_R"
        elif name == "release_R" and hl and np.linalg.norm(obj_p[:2] - self._target_xy()) < 0.08:
            nxt = "place"
        elif name == "place" and self._placed():
            nxt = "done"
        if nxt:
            self.phase = PHASES.index(nxt)
            self.phase_t = 0
            self.events["phase_times"][nxt] = self.t * CONTROL_DT

    # ---------------------------------------------------------- helpers (expert, eval)
    def obj_pose(self) -> tuple[np.ndarray, np.ndarray]:
        b = self.obj_bid[self.obj]
        return self.data.xpos[b].copy(), self.data.xmat[b].reshape(3, 3).copy()

    def palm_pose(self, s: str) -> tuple[np.ndarray, np.ndarray]:
        sid = self.palm_sid[s]
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()

    def holding(self, s: str) -> bool:
        return self._holding(getattr(self, "_touch", {x: set() for x in SIDES})[s])

    def touching(self, s: str) -> bool:
        return bool(getattr(self, "_touch", {x: set() for x in SIDES})[s])

    def target_pos(self) -> np.ndarray:
        return np.array([*self._target_xy(), SUPPORT_TOP + self.obj_extents[2]])

    def _target_xy(self):
        return self.model.site_pos[self.target_sid][:2]

    def _placed(self) -> bool:
        d = self.data
        b = self.obj_bid[self.obj]
        p = d.xpos[b]
        v = d.cvel[b]
        R = d.xmat[b].reshape(3, 3)
        if OBJECTS[self.obj][0] in ("cylinder", "capsule", "ellipsoid"):
            upright = abs(R[2, 1]) < 0.26                    # long axis level within 15 deg (roll is a symmetry)
        else:
            upright = R[2, 2] > 0.9                          # box lies on its original face
        return (np.linalg.norm(p[:2] - self._target_xy()) < 0.03 and self._on_target_stand and upright
                and np.linalg.norm(v[3:]) < 0.05)

    def _phi(self) -> float:
        """Potential: phase index + within-phase progress in [0, 1)."""
        d = self.data
        name = PHASES[self.phase]
        obj = d.xpos[self.obj_bid[self.obj]]
        R_o = d.xmat[self.obj_bid[self.obj]].reshape(3, 3)
        up = np.array([0, 0, 0.03])
        gp_r = obj + R_o @ np.array([0, -GRASP_OFFSET, 0]) + up   # pre-grasp points above each end
        gp_l = obj + R_o @ np.array([0, GRASP_OFFSET, 0]) + up
        pr, pl = (d.site_xpos[self.palm_sid[s]] for s in SIDES)
        hpt = d.site_xpos[self.handover_sid]
        tgt = np.array([*self._target_xy(), SUPPORT_TOP + self.obj_extents[2]])
        if name == "reach":
            prog = 1 - np.tanh(8 * np.linalg.norm(pr - gp_r))
        elif name == "grasp_R":
            prog = np.clip((obj[2] - self.lift_z0) / 0.03, 0, 1)
        elif name == "lift":
            prog = 0.5 * (1 - np.tanh(8 * np.linalg.norm(obj - hpt))) + 0.5 * (1 - np.tanh(8 * np.linalg.norm(pl - gp_l)))
        elif name == "both_hold":
            prog = np.clip(np.linalg.norm(pr - obj) / 0.1, 0, 1)
        elif name == "release_R":
            prog = 1 - np.tanh(8 * np.linalg.norm(obj[:2] - tgt[:2]))
        elif name == "place":
            prog = 1 - np.tanh(10 * np.linalg.norm(obj - tgt))
        else:
            prog = 0.0
        return float(self.phase + 0.99 * prog)

    def _obs(self) -> np.ndarray:
        m, d = self.model, self.data
        parts = []
        b = self.obj_bid[self.obj]
        obj_p, obj_R = d.xpos[b], d.xmat[b].reshape(3, 3)
        for s in SIDES:
            parts += [d.qpos[self.arm_qadr[s]], 0.1 * d.qvel[self.arm_dadr[s]], d.qpos[self.hand_qadr[s]]]
            pp, pR = d.site_xpos[self.palm_sid[s]], d.site_xmat[self.palm_sid[s]].reshape(3, 3)
            parts += [pp, pR[:, :2].T.flatten()]
            # controller state: commanded palm target relative to the actual palm
            tp, tR = self.palm_target[s] if hasattr(self, "palm_target") else (pp, pR)
            qe = np.zeros(4); mujoco.mju_mat2Quat(qe, (tR @ pR.T).flatten())
            re = np.zeros(3); mujoco.mju_quat2Vel(re, qe, 1.0)
            parts += [10.0 * (tp - pp), re]
            parts += [pR.T @ (d.site_xpos[t] - pp) for t in self.tip_sid[s]]
            parts += [np.tanh(np.array([d.sensordata[a] for a in self.touch_adr[s]]))]
            parts += [pR.T @ (obj_p - pp)]
        v = np.zeros(6); mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, b, v, 0)
        parts += [obj_p, obj_R[:, :2].T.flatten(), 0.1 * v]
        parts += [np.array([*self._target_xy(), SUPPORT_TOP]), d.site_xpos[self.handover_sid]]
        touch = getattr(self, "_touch", {s: set() for s in SIDES})
        parts += [np.array([self._holding(touch["right"]), self._holding(touch["left"]),
                            float(getattr(self, "_obj_table", True))], dtype=np.float64)]
        # task context (embodiment-agnostic): object half-extents (x, y-length, z) and phase one-hot
        parts += [10.0 * self.obj_extents, np.eye(len(PHASES))[self.phase],
                  [min(1.0, self.phase_t * CONTROL_DT / PHASE_CLOCK_S)]]
        return np.concatenate([np.ravel(p) for p in parts]).astype(np.float32)

    def obs_layout(self) -> dict[str, slice]:
        """Named slices of the observation vector (mirrors _obs)."""
        names = []
        nt = len(self.tip_sid["right"])
        for s in SIDES:
            names += [(f"{s}_arm_q", 7), (f"{s}_arm_qd", 7), (f"{s}_hand_q", self.n_hand), (f"{s}_palm_pos", 3),
                      (f"{s}_palm_rot", 6), (f"{s}_target_dpos", 3), (f"{s}_target_drot", 3),
                      (f"{s}_tips_in_palm", 3 * nt), (f"{s}_touch", nt), (f"{s}_obj_in_palm", 3)]
        names += [("obj_pos", 3), ("obj_rot", 6), ("obj_vel", 6), ("target", 3), ("handover", 3),
                  ("flags", 3), ("obj_extents", 3), ("phase", len(PHASES)), ("phase_clock", 1)]
        out, i = {}, 0
        for n, k in names:
            out[n] = slice(i, i + k)
            i += k
        return out

    def _info(self) -> dict[str, Any]:
        return dict(phase=PHASES[self.phase], obj=self.obj, success=PHASES[self.phase] == "done",
                    t=self.t * CONTROL_DT, events=self.events)

    # ------------------------------------------------------------------ render
    def render(self, camera: str = "front") -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, *self._render_size)
        self._renderer.update_scene(self.data, camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
