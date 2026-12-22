"""Derived (equivariant) features computed from the raw observation inside the policy.

The raw observation gives the palm and object orientations in the world frame (first two
columns of each rotation matrix). Whether the hand is aligned with the object depends only on
their *relative* orientation, which an MLP has to compute from two world-frame rotations; at a
held-out object yaw both inputs are out of distribution even when the relative pose is not.
These features hand the policy the relative quantities directly. They are deterministic
functions of the observation, so the environment's observation spec is unchanged.
"""
from __future__ import annotations

import torch


def _rot(cols6: torch.Tensor) -> torch.Tensor:
    """(..., 6) = [col0, col1] of a rotation matrix -> (..., 3, 3)."""
    c0, c1 = cols6[..., 0:3], cols6[..., 3:6]
    return torch.stack([c0, c1, torch.linalg.cross(c0, c1)], dim=-1)


def derived_features(obs: torch.Tensor, layout: dict) -> torch.Tensor:
    """Per side: object rotation in the palm frame (6), target and handover point in the palm
    frame (3 + 3). layout: {name: [start, stop]} from HandoverEnv.obs_layout()."""
    sl = {k: slice(*v) for k, v in layout.items()}
    Ro = _rot(obs[..., sl["obj_rot"]])
    out = []
    for s in ("right", "left"):
        Rp = _rot(obs[..., sl[f"{s}_palm_rot"]])
        RpT = Rp.transpose(-1, -2)
        Rrel = RpT @ Ro
        pp = obs[..., sl[f"{s}_palm_pos"]]
        out += [Rrel[..., :, 0], Rrel[..., :, 1],
                (RpT @ (obs[..., sl["target"]] - pp).unsqueeze(-1)).squeeze(-1),
                (RpT @ (obs[..., sl["handover"]] - pp).unsqueeze(-1)).squeeze(-1)]
    return torch.cat(out, dim=-1)


N_DERIVED = 24
