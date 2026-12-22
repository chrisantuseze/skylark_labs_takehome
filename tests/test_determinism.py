"""A reused environment must reproduce an episode exactly (reset clears all per-episode state)."""
import numpy as np
import pytest

from envs.handover import HandoverEnv


@pytest.mark.parametrize("hand", ["dex3", "revo2"])
def test_reset_is_deterministic_and_layout_matches(hand):
    rng = np.random.default_rng(0)
    acts = rng.uniform(-0.5, 0.5, (40, HandoverEnv(hand).action_space.shape[0])).astype(np.float32)

    def run(env, seed):
        obs, _ = env.reset(seed=seed)
        out = [obs]
        for a in acts:
            obs, *_ = env.step(a)
            out.append(obs)
        return np.array(out)

    e1 = HandoverEnv(hand)
    a = run(e1, 5)
    e2 = HandoverEnv(hand)
    run(e2, 11)                       # a different episode first
    b = run(e2, 5)
    assert np.array_equal(a, b)
    assert max(s.stop for s in e1.obs_layout().values()) == a.shape[1]
