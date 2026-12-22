"""State-based MLP policy (Stage 0 source policy and the base of the Stage C residual).

The checkpoint is self-contained: weights, observation normalisation statistics, the action
layout and a metadata dict (embodiment, obs/action spec, control rate, task distribution,
training provenance) that doubles as the model card's machine-readable part.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import torch
import torch.nn as nn


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: tuple[int, ...] = (512, 512, 512),
                 layout: dict | None = None):
        """layout: obs layout ({name: [start, stop]}); if given, derived relative-pose features
        (policies/features.py) are appended to the observation inside the network."""
        super().__init__()
        from policies.features import N_DERIVED
        self.layout = layout
        in_dim = obs_dim + (N_DERIVED if layout else 0)
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.SiLU()]
            d = h
        layers += [nn.Linear(d, act_dim)]
        self.net = nn.Sequential(*layers)
        self.register_buffer("obs_mean", torch.zeros(in_dim))
        self.register_buffer("obs_std", torch.ones(in_dim))
        self.register_buffer("obs_mask", torch.ones(in_dim))     # 0 = feature ignored (held at its mean)
        self.obs_dim, self.act_dim, self.hidden = obs_dim, act_dim, tuple(hidden)

    def features(self, obs: torch.Tensor) -> torch.Tensor:
        if not self.layout:
            return obs
        from policies.features import derived_features
        return torch.cat([obs, derived_features(obs, self.layout)], dim=-1)

    def set_normalizer(self, obs: np.ndarray):
        with torch.no_grad():
            f = self.features(torch.as_tensor(obs[:200_000])).numpy() if self.layout else obs
        self.obs_mean.copy_(torch.as_tensor(f.mean(0)))
        self.obs_std.copy_(torch.as_tensor(f.std(0) + 1e-3))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        obs = self.features(obs)
        z = ((obs - self.obs_mean) / self.obs_std).clamp(-10, 10) * self.obs_mask
        return torch.tanh(self.net(z))

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        dev = self.obs_mean.device
        o = torch.as_tensor(np.asarray(obs, dtype=np.float32), device=dev)
        single = o.ndim == 1
        a = self(o[None] if single else o).cpu().numpy()
        return a[0] if single else a

    # ------------------------------------------------------------------ io
    def save(self, path: str | pathlib.Path, meta: dict):
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state_dict=self.state_dict(), obs_dim=self.obs_dim, act_dim=self.act_dim,
                        hidden=self.hidden, layout=self.layout, meta=meta), path)
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        path.with_suffix(".json").write_text(json.dumps(dict(meta, sha256=h), indent=1))
        return h

    @classmethod
    def load(cls, path: str | pathlib.Path, device: str = "cpu") -> "MLPPolicy":
        ck = torch.load(path, map_location=device, weights_only=False)
        pol = cls(ck["obs_dim"], ck["act_dim"], ck["hidden"], layout=ck.get("layout")).to(device)
        sd = dict(ck["state_dict"])
        sd.setdefault("obs_mask", torch.ones_like(pol.obs_mask))         # checkpoints from before the mask
        pol.load_state_dict(sd)
        pol.meta = ck["meta"]
        pol.eval()
        return pol
