"""Board -> neural network input planes, plus dihedral (8-fold) symmetry."""

from __future__ import annotations

import numpy as np
import torch

from .go import BLACK, EMPTY, PASS, WHITE, Board

NUM_PLANES = 4


def encode(board: Board) -> np.ndarray:
    """Return a ``(NUM_PLANES, size, size)`` float32 tensor.

    Planes: own stones, opponent stones, empty points, last move.
    ``own``/``opp`` are relative to the player to move, so the network is
    colour-symmetric and can be trained on both colours with one set of
    weights.
    """
    size = board.size
    out = np.zeros((NUM_PLANES, size, size), dtype=np.float32)
    grid = board.grid
    me = board.to_play
    out[0] = grid == me
    out[1] = grid == (3 - me)
    out[2] = grid == EMPTY
    if board.last_move is not None and board.last_move != PASS:
        out[3].flat[board.last_move] = 1.0
    return out


def encode_batch(boards: list[Board]) -> np.ndarray:
    return np.stack([encode(b) for b in boards], axis=0)


def policy_size(size: int, pass_action: bool = True) -> int:
    return size * size + (1 if pass_action else 0)


# --------------------------------------------------------------------- numpy
def dihedral_np(x: np.ndarray, k: int) -> np.ndarray:
    """Apply one of the 8 square symmetries (k = 0..7)."""
    k = int(k) % 8
    if k >= 4:
        x = np.flip(x, axis=-1)
        k -= 4
    if k:
        x = np.rot90(x, k, axes=(-2, -1))
    return x


def transform_policy_np(policy: np.ndarray, k: int, size: int) -> np.ndarray:
    board = policy[:-1].reshape(size, size)
    board = dihedral_np(board, k)
    return np.concatenate([board.reshape(-1), policy[-1:]])


# --------------------------------------------------------------------- torch
def dihedral_torch(x: torch.Tensor, k: int) -> torch.Tensor:
    k = int(k) % 8
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
        k -= 4
    if k:
        x = torch.rot90(x, k, dims=(-2, -1))
    return x


def augment_torch(
    states: torch.Tensor, policies: torch.Tensor, size: int, rng: np.random.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Randomly apply one of the 8 symmetries to every sample in a batch."""
    batch = states.shape[0]
    ks = rng.integers(0, 8, size=batch)
    out_s = states.clone()
    out_p = policies.clone()
    area = size * size
    for k in range(8):
        idx = np.nonzero(ks == k)[0]
        if len(idx) == 0:
            continue
        sel = torch.from_numpy(idx)
        out_s[sel] = dihedral_torch(states[sel], k)
        board = policies[sel][:, :area].reshape(len(idx), size, size)
        out_p[sel, :area] = dihedral_torch(board, k).reshape(len(idx), -1)
    return out_s, out_p
