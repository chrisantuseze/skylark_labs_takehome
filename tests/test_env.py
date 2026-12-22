"""Handover environment tests. Run: pytest -q tests/test_env.py"""
import numpy as np
import pytest

from envs.handover import OBJECTS, HandoverEnv, TaskConfig

HANDS = ["dex3", "revo2"]


@pytest.fixture(scope="module", params=HANDS)
def env(request):
    e = HandoverEnv(request.param)
    yield e
    e.close()


def test_spaces(env):
    nh = 7 if env.hand == "dex3" else 6
    assert env.action_space.shape == (2 * (6 + nh),)
    o, _ = env.reset(seed=0)
    assert o.shape == env.observation_space.shape and np.all(np.isfinite(o))


def test_reset_deterministic(env):
    o1, i1 = env.reset(seed=123)
    o2, i2 = env.reset(seed=123)
    assert i1["obj"] == i2["obj"]
    np.testing.assert_allclose(o1, o2, atol=1e-6)


def test_zero_action_is_passive(env):
    """No action -> palms hold their pose, object stays put, no contacts, no drop."""
    env.reset(seed=0)
    b = env.obj_bid[env.obj]
    p0 = env.data.xpos[b].copy()
    palm0 = env.data.site_xpos[env.palm_sid["right"]].copy()
    for _ in range(100):
        _, _, term, _, info = env.step(np.zeros(env.action_space.shape))
    assert not term and not info["events"]["drop"]
    assert np.linalg.norm(env.data.xpos[b] - p0) < 1e-3
    assert np.linalg.norm(env.data.site_xpos[env.palm_sid["right"]] - palm0) < 2e-3
    assert info["events"]["hand_table_steps"] == 0 and info["phase"] == "reach"


def test_palm_action_moves_palm(env):
    """+x palm action on the right arm for 5 steps -> palm settles ~5 * MAX_DPOS forward."""
    env.reset(seed=0)
    p0 = env.data.site_xpos[env.palm_sid["right"]].copy()
    hold = np.zeros(env.action_space.shape)
    seg = 6 + env.n_hand
    hold[6:seg] = env.hand_open_action("right")
    hold[seg + 6:] = env.hand_open_action("left")
    push = hold.copy(); push[0] = 1.0
    for _ in range(5):
        env.step(push)
    for _ in range(25):       # targets persist; let PD tracking settle
        env.step(hold)
    dx = env.data.site_xpos[env.palm_sid["right"]][0] - p0[0]
    assert 0.045 < dx < 0.055, dx


def test_randomisation_applied(env):
    cfg = TaskConfig(mass_scale=(2.0, 2.0), friction=(0.5, 0.5), obj_xy_noise=0.05)
    xs = []
    for s in range(5):
        env.reset(seed=s, options={"config": cfg})
        b, g = env.obj_bid[env.obj], env.obj_gid[env.obj]
        assert np.isclose(env.model.body_mass[b], 2.0 * env._nominal["mass"][b])
        assert np.isclose(env.model.geom_friction[g, 0], 0.5)
        xs.append(env.data.xpos[b][:2].copy())
    assert np.ptp(np.array(xs), axis=0).max() > 0.01
    env.reset(seed=0, options={"config": TaskConfig()})   # restore nominal for other tests


def test_only_active_object_on_table(env):
    env.reset(seed=0)
    for n in OBJECTS:
        x = env.data.xpos[env.obj_bid[n]][0]
        assert (x < 1.0) == (n == env.obj)
