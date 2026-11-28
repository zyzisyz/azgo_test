"""Small shared helpers: seeding, board formatting, move parsing, timing."""

from __future__ import annotations

import random
import re
import time

import numpy as np
import torch

from .go import BLACK, PASS, WHITE, Board


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_board(board: Board) -> str:
    size = board.size
    # Mirror the ASCII grid vertically so row ``size`` is on the bottom.
    header = "   " + " ".join(chr(ord("A") + i) for i in range(size))
    lines = [header]
    for r in range(size):
        cells = []
        for c in range(size):
            v = int(board.grid[r, c])
            cells.append("X" if v == BLACK else "O" if v == WHITE else ".")
        lines.append(f"{size - r:2d} " + " ".join(cells))
    lines.append(header)
    return "\n".join(lines)


_MOVE_RE = re.compile(r"^([a-zA-Z])(\d{1,2})$")


def parse_move(text: str, size: int) -> int | str:
    """Parse ``d4`` / ``pass`` / ``resign``. Returns index, PASS or 'resign'."""
    t = text.strip().lower()
    if t in ("pass", "p"):
        return PASS
    if t in ("resign", "quit", "q"):
        return "resign"
    m = _MOVE_RE.match(t)
    if not m:
        raise ValueError(f"cannot parse move: {text!r}")
    col = ord(m.group(1)) - ord("a")
    row_num = int(m.group(2))
    if not (0 <= col < size) or not (1 <= row_num <= size):
        raise ValueError(f"move out of board: {text!r}")
    row = size - row_num
    return row * size + col


def move_str(move: int, size: int) -> str:
    if move == PASS:
        return "pass"
    r, c = divmod(move, size)
    return f"{chr(ord('a') + c)}{size - r}"


def human_time(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, sec = divmod(seconds, 60)
    if minutes < 60:
        return f"{int(minutes)}m{int(sec):02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{int(hours)}h{int(minutes):02d}m"


class Timer:
    def __init__(self) -> None:
        self.t0 = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.t0

    def reset(self) -> None:
        self.t0 = time.perf_counter()
