"""Freestyle Gomoku (five-in-a-row) rules.

Same public API as :class:`azgo.go.Board`, so the MCTS / self-play / training
code can be reused unchanged apart from the pass action:

  * 15x15 board, black moves first
  * no captures, no ko, no scoring, no komi
  * five or more in a row (any of 4 directions) wins
  * a full board without a five is a draw

``komi`` and ``passes`` exist only to keep the duck-typed interface identical
to the Go board.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

BLACK, WHITE, EMPTY = 1, 2, 0
PASS = -1  # never legal in Gomoku, kept for API compatibility

_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

_ZOBRIST: dict[int, np.ndarray] = {}


class IllegalMove(ValueError):
    pass


def _zobrist(size: int) -> np.ndarray:
    table = _ZOBRIST.get(size)
    if table is None:
        rng = np.random.default_rng(0x600D + size)
        table = rng.integers(1, 2**63 - 1, size=(size * size, 3), dtype=np.int64)
        table[:, 0] = 0
        _ZOBRIST[size] = table
    return table


@dataclass(frozen=True)
class Undo:
    move: int
    color: int
    prev_to_play: int
    prev_last: int
    prev_move_count: int
    prev_winner: int


class GomokuBoard:
    __slots__ = (
        "size",
        "komi",
        "grid",
        "to_play",
        "passes",
        "move_count",
        "last_move",
        "_winner",
        "_hash",
    )

    def __init__(self, size: int = 15, komi: float = 0.0) -> None:
        self.size = int(size)
        self.komi = 0.0
        self.grid = np.zeros((self.size, self.size), dtype=np.int8)
        self.to_play = BLACK
        self.passes = 0
        self.move_count = 0
        self.last_move: int | None = None
        self._winner = 0
        self._hash = 0

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_ascii(
        cls, rows: Sequence[str], to_play: int = BLACK, komi: float = 0.0
    ) -> "GomokuBoard":
        size = len(rows)
        board = cls(size)
        for r, row in enumerate(rows):
            if len(row) != size:
                raise ValueError(f"row {r} has length {len(row)}, expected {size}")
            for c, ch in enumerate(row):
                if ch in "Xx#":
                    board.grid[r, c] = BLACK
                elif ch in "Oo":
                    board.grid[r, c] = WHITE
                elif ch in ". ":
                    continue
                else:
                    raise ValueError(f"bad cell {ch!r}")
        table = _zobrist(size)
        h = 0
        for idx in range(size * size):
            v = int(board.grid.flat[idx])
            if v:
                h ^= int(table[idx, v])
        board._hash = int(h)
        board.to_play = to_play
        return board

    def copy(self) -> "GomokuBoard":
        b = GomokuBoard.__new__(GomokuBoard)
        b.size = self.size
        b.komi = 0.0
        b.grid = self.grid.copy()
        b.to_play = self.to_play
        b.passes = self.passes
        b.move_count = self.move_count
        b.last_move = self.last_move
        b._winner = self._winner
        b._hash = self._hash
        return b

    # ------------------------------------------------------------- properties
    @property
    def n_points(self) -> int:
        return self.size * self.size

    @property
    def hash(self) -> int:
        return self._hash

    @property
    def winner(self) -> int:
        return self._winner

    def opponent(self) -> int:
        return 3 - self.to_play

    def is_terminal(self) -> bool:
        return self._winner != 0 or self.move_count >= self.n_points

    # ------------------------------------------------------------------ rules
    def _is_five(self, r: int, c: int, color: int) -> bool:
        """True if the stone at (r, c) completes a line of >= 5."""
        grid = self.grid
        for dr, dc in _DIRECTIONS:
            count = 1
            for sign in (1, -1):
                rr, cc = r + sign * dr, c + sign * dc
                while 0 <= rr < self.size and 0 <= cc < self.size and int(grid[rr, cc]) == color:
                    count += 1
                    rr += sign * dr
                    cc += sign * dc
            if count >= 5:
                return True
        return False

    def is_legal(self, move: int) -> bool:
        if self.is_terminal():
            return False
        if move < 0 or move >= self.n_points:
            return False
        return int(self.grid.flat[move]) == EMPTY

    def legal_mask(self) -> np.ndarray:
        if self.is_terminal():
            return np.zeros(self.n_points, dtype=bool)
        return (self.grid.reshape(-1) == EMPTY)

    def legal_moves(self) -> list[int]:
        return [int(i) for i in np.nonzero(self.legal_mask())[0]]

    def push(self, move: int) -> Undo:
        if self.is_terminal():
            raise IllegalMove("game is over")
        if move < 0 or move >= self.n_points:
            raise IllegalMove(f"move out of range: {move}")
        if int(self.grid.flat[move]) != EMPTY:
            raise IllegalMove("point already occupied")

        color = self.to_play
        r, c = divmod(move, self.size)
        self.grid[r, c] = color
        undo = Undo(
            move=move,
            color=color,
            prev_to_play=self.to_play,
            prev_last=-2 if self.last_move is None else self.last_move,
            prev_move_count=self.move_count,
            prev_winner=self._winner,
        )
        self._hash ^= int(_zobrist(self.size)[move, color])
        self.move_count += 1
        self.last_move = move
        self.to_play = 3 - color
        if self._is_five(r, c, color):
            self._winner = color
        return undo

    def pop(self, undo: Undo) -> None:
        r, c = divmod(undo.move, self.size)
        self.grid[r, c] = EMPTY
        self._hash ^= int(_zobrist(self.size)[undo.move, undo.color])
        self.to_play = undo.prev_to_play
        self.last_move = None if undo.prev_last == -2 else undo.prev_last
        self.move_count = undo.prev_move_count
        self._winner = undo.prev_winner

    def play_sequence(self, moves) -> "GomokuBoard":
        for mv in moves:
            self.push(int(mv))
        return self

    # ----------------------------------------------------------------- result
    def result(self) -> int:
        """+1 black wins, -1 white wins, 0 draw / game still running."""
        if self._winner == BLACK:
            return 1
        if self._winner == WHITE:
            return -1
        return 0

    def value_for(self, player: int) -> float:
        r = self.result()
        return float(r if player == BLACK else -r)

    # ----------------------------------------------------------------- display
    def as_ascii(self) -> str:
        chars = {BLACK: "X", WHITE: "O", EMPTY: "."}
        return "\n".join("".join(chars[int(v)] for v in row) for row in self.grid)

    def __str__(self) -> str:
        return self.as_ascii()
