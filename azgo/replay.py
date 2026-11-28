"""Fixed-size replay buffer with on-the-fly 8-fold symmetry augmentation."""

from __future__ import annotations

import numpy as np
import torch

from .features import augment_torch, policy_size


class ReplayBuffer:
    def __init__(
        self,
        capacity: int,
        size: int,
        in_channels: int,
        device: str | torch.device = "cuda",
        seed: int = 0,
        pass_action: bool = True,
    ) -> None:
        self.capacity = int(capacity)
        self.size = int(size)
        self.device = torch.device(device)
        self.pass_action = bool(pass_action)
        self.states = np.zeros((capacity, in_channels, size, size), dtype=np.uint8)
        self.policies = np.zeros((capacity, policy_size(size, pass_action)), dtype=np.float16)
        self.z = np.zeros(capacity, dtype=np.float16)
        self._len = 0
        self._pos = 0
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self._len

    def add(self, records) -> int:
        added = 0
        for rec in records:
            for i in range(len(rec.z)):
                self.states[self._pos] = rec.states[i]
                self.policies[self._pos] = rec.policies[i]
                self.z[self._pos] = rec.z[i]
                self._pos = (self._pos + 1) % self.capacity
                self._len = min(self._len + 1, self.capacity)
                added += 1
        return added

    def sample(self, batch_size: int, augment: bool = True):
        if batch_size > self._len:
            raise ValueError(f"buffer has {self._len} samples, requested {batch_size}")
        idx = self.rng.integers(0, self._len, size=batch_size)
        states = torch.from_numpy(self.states[idx].astype(np.float32))
        policies = torch.from_numpy(self.policies[idx].astype(np.float32))
        z = torch.from_numpy(self.z[idx].astype(np.float32))
        if augment:
            states, policies = augment_torch(states, policies, self.size, self.rng)
        return (
            states.to(self.device, non_blocking=True),
            policies.to(self.device, non_blocking=True),
            z.to(self.device, non_blocking=True),
        )
