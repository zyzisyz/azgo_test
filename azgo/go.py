"""Minimal Go rules engine (Tromp-Taylor flavour).

Rules implemented:
  * stones are placed on intersections, alternating colours, black first
  * groups with no liberties are captured
  * suicide is illegal
  * positional superko: the same board position may never occur twice
  * two consecutive passes end the game
  * area scoring (Chinese style), white receives ``komi``

Internally a point is a flat index ``row * size + col`` with row 0 at the
top.  ``PASS`` (-1) is kept out of the point index space; the search layer
maps it to the action ``size * size``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

BLACK, WHITE, EMPTY = 1, 2, 0
PASS = -1

_ZOBRIST: dict[int, np.ndarray] = {}


class IllegalMove(ValueError):
    """Raised when a move violates the rules."""


def _zobrist(size: int) -> np.ndarray:
    table = _ZOBRIST.get(size)
    if table is None:
        rng = np.random.default_rng(0xC0FFEE + size)
        table = rng.integers(1, 2**63 - 1, size=(size * size, 3), dtype=np.int64)
        table[:, 0] = 0  # EMPTY contributes nothing
        _ZOBRIST[size] = table
    return table


def _neighbors(size: int) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    for r in range(size):
        for c in range(size):
            ns = []
            if r > 0:
                ns.append((r - 1) * size + c)
            if r + 1 < size:
                ns.append((r + 1) * size + c)
            if c > 0:
                ns.append(r * size + c - 1)
            if c + 1 < size:
                ns.append(r * size + c + 1)
            out.append(tuple(ns))
    return out


@dataclass(frozen=True)
class Undo:
    """Enough information to reverse a single :meth:`Board.push`."""

    move: int
    color: int
    captured: tuple[int, ...]
    prev_hash: int
    prev_passes: int
    prev_to_play: int
    prev_last: int  # -2 means "no move yet"
    prev_move_count: int


class Board:
    """A Go board with positional superko and area scoring."""

    __slots__ = (
        "size",
        "komi",
        "grid",
        "to_play",
        "passes",
        "move_count",
        "last_move",
        "_hash",
        "_seen",
        "_hist",
        "_nbrs",
    )

    def __init__(self, size: int = 7, komi: float = 7.5) -> None:
        self.size = int(size)
        self.komi = float(komi)
        self.grid = np.zeros((self.size, self.size), dtype=np.int8)
        self.to_play = BLACK
        self.passes = 0
        self.move_count = 0
        self.last_move: int | None = None
        self._hash = 0
        self._seen: set[int] = {0}
        self._hist: list[int] = [0]
        self._nbrs = _neighbors(self.size)

    # ------------------------------------------------------------------ setup
    @classmethod
    def from_ascii(
        cls, rows: Sequence[str], to_play: int = BLACK, komi: float = 7.5
    ) -> "Board":
        """Build a board from strings; ``X``/``#`` black, ``O``/``o`` white."""
        size = len(rows)
        board = cls(size, komi)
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
        board._seen = {int(h)}
        board._hist = [int(h)]
        board.to_play = to_play
        return board

    def copy(self) -> "Board":
        b = Board.__new__(Board)
        b.size = self.size
        b.komi = self.komi
        b.grid = self.grid.copy()
        b.to_play = self.to_play
        b.passes = self.passes
        b.move_count = self.move_count
        b.last_move = self.last_move
        b._hash = self._hash
        b._seen = set(self._seen)
        b._hist = list(self._hist)
        b._nbrs = self._nbrs
        return b

    # ------------------------------------------------------------- properties
    @property
    def n_points(self) -> int:
        return self.size * self.size

    @property
    def hash(self) -> int:
        return self._hash

    def opponent(self) -> int:
        return 3 - self.to_play

    def is_terminal(self) -> bool:
        return self.passes >= 2

    # ------------------------------------------------------------------ rules
    def _group(self, point: int) -> tuple[list[int], set[int]]:
        """Return (stones, liberties) of the group containing ``point``."""
        flat = self.grid.flat
        color = int(flat[point])
        stones = [point]
        libs: set[int] = set()
        seen = {point}
        stack = [point]
        while stack:
            p = stack.pop()
            for q in self._nbrs[p]:
                v = int(flat[q])
                if v == EMPTY:
                    libs.add(q)
                elif v == color and q not in seen:
                    seen.add(q)
                    stones.append(q)
                    stack.append(q)
        return stones, libs

    def is_legal(self, move: int) -> bool:
        """Exact legality test (fast path for non-capturing moves)."""
        n = self.n_points
        if move < 0 or move >= n:
            return False
        flat = self.grid.flat
        if flat[move] != EMPTY:
            return False
        me = self.to_play
        opp = 3 - me

        # Capturing moves are the only ones that can repeat a previous
        # position, but even a move with an adjacent liberty can capture.
        # Detect the capture first, then verify exactly (push + pop).
        captures = False
        for q in self._nbrs[move]:
            if flat[q] == opp:
                _, libs = self._group(q)
                if len(libs) == 1:  # playing here captures this group
                    captures = True
                    break

        if captures:
            try:
                undo = self.push(move)
                self.pop(undo)
                return True
            except IllegalMove:
                return False

        # A non-capturing move can still recreate an earlier position (e.g.
        # replaying a stone that was captured in a ko fight), so check the
        # resulting hash explicitly -- it is O(1) for non-captures.
        h = int(self._hash) ^ int(_zobrist(self.size)[move, me])
        if h in self._seen:
            return False

        # Non-capturing: legal iff it has a liberty after placement.
        for q in self._nbrs[move]:
            if flat[q] == EMPTY:
                return True
        libs: set[int] = set()
        for q in self._nbrs[move]:
            if flat[q] == me:
                _, l = self._group(q)
                libs |= l
        libs.discard(move)  # this point is about to be filled
        return len(libs) > 0

    def _groups(self) -> tuple[np.ndarray, list[int]]:
        """Label every stone with a group id and record each group's liberties.

        One O(n) pass per position, shared by :meth:`legal_mask`, instead of a
        separate flood fill for every candidate move.
        """
        n = self.n_points
        flat = self.grid.flat
        gid = np.full(n, -1, dtype=np.int16)
        libs: list[int] = []
        for start in range(n):
            if int(flat[start]) == EMPTY or gid[start] >= 0:
                continue
            color = int(flat[start])
            group = len(libs)
            gid[start] = group
            stack = [start]
            lib_count = 0
            seen_libs: set[int] = set()
            while stack:
                p = stack.pop()
                for q in self._nbrs[p]:
                    v = int(flat[q])
                    if v == EMPTY:
                        if q not in seen_libs:
                            seen_libs.add(q)
                            lib_count += 1
                    elif v == color and gid[q] < 0:
                        gid[q] = group
                        stack.append(q)
            libs.append(lib_count)
        return gid, libs

    def legal_mask(self) -> np.ndarray:
        n = self.n_points
        mask = np.zeros(n, dtype=bool)
        flat = self.grid.flat
        me = self.to_play
        opp = 3 - me
        gid, libs = self._groups()
        table = _zobrist(self.size)
        seen = self._seen
        for mv in range(n):
            if int(flat[mv]) != EMPTY:
                continue
            empty_nb = False
            own_lib = False
            capture = False
            for q in self._nbrs[mv]:
                v = int(flat[q])
                if v == EMPTY:
                    empty_nb = True
                elif v == me:
                    if libs[int(gid[q])] >= 2:
                        own_lib = True
                elif libs[int(gid[q])] == 1:
                    capture = True
                    break
            if capture:
                # Rare: verify captures (and superko) exactly.
                try:
                    undo = self.push(mv)
                    self.pop(undo)
                    mask[mv] = True
                except IllegalMove:
                    pass
                continue
            if not empty_nb and not own_lib:
                continue  # suicide
            if (int(self._hash) ^ int(table[mv, me])) in seen:
                continue  # superko
            mask[mv] = True
        return mask

    def legal_moves(self) -> list[int]:
        return [int(i) for i in np.nonzero(self.legal_mask())[0]]

    def push(self, move: int) -> Undo:
        """Play a move; returns an undo token.  Raises :class:`IllegalMove`."""
        if move == PASS:
            undo = Undo(
                move=PASS,
                color=0,
                captured=(),
                prev_hash=self._hash,
                prev_passes=self.passes,
                prev_to_play=self.to_play,
                prev_last=-2 if self.last_move is None else self.last_move,
                prev_move_count=self.move_count,
            )
            self.passes += 1
            self.to_play = 3 - self.to_play
            self.last_move = PASS
            self.move_count += 1
            return undo

        n = self.n_points
        if move < 0 or move >= n:
            raise IllegalMove(f"move out of range: {move}")
        flat = self.grid.flat
        if flat[move] != EMPTY:
            raise IllegalMove("point already occupied")

        color = self.to_play
        opp = 3 - color
        r, c = divmod(move, self.size)
        self.grid[r, c] = color
        captured: list[int] = []

        has_empty = False
        adjacent_opp = False
        for q in self._nbrs[move]:
            v = int(self.grid.flat[q])
            if v == EMPTY:
                has_empty = True
            elif v == opp:
                adjacent_opp = True

        # Remove every adjacent opponent group that has no liberties left.
        if adjacent_opp:
            changed = True
            while changed:
                changed = False
                for q in self._nbrs[move]:
                    if int(self.grid.flat[q]) == opp:
                        stones, libs = self._group(q)
                        if not libs:
                            for s in stones:
                                rr, cc = divmod(s, self.size)
                                self.grid[rr, cc] = EMPTY
                            captured.extend(stones)
                            changed = True

        # Suicide is only possible when the move has no empty neighbour and
        # captured nothing (either would give the new group a liberty).
        if not has_empty and not captured and not self._group(move)[1]:
            for s in captured:
                rr, cc = divmod(s, self.size)
                self.grid[rr, cc] = opp
            self.grid[r, c] = EMPTY
            raise IllegalMove("suicide")

        table = _zobrist(self.size)
        h = int(self._hash) ^ int(table[move, color])
        for s in captured:
            h ^= int(table[s, opp])
        if h in self._seen:
            for s in captured:
                rr, cc = divmod(s, self.size)
                self.grid[rr, cc] = opp
            self.grid[r, c] = EMPTY
            raise IllegalMove("superko")

        undo = Undo(
            move=move,
            color=color,
            captured=tuple(captured),
            prev_hash=self._hash,
            prev_passes=self.passes,
            prev_to_play=self.to_play,
            prev_last=-2 if self.last_move is None else self.last_move,
            prev_move_count=self.move_count,
        )
        self._hash = h
        self._seen.add(h)
        self._hist.append(h)
        self.passes = 0
        self.to_play = opp
        self.last_move = move
        self.move_count += 1
        return undo

    def pop(self, undo: Undo) -> None:
        if undo.move == PASS:
            self.passes = undo.prev_passes
            self.to_play = undo.prev_to_play
            self.last_move = None if undo.prev_last == -2 else undo.prev_last
            self.move_count = undo.prev_move_count
            return

        r, c = divmod(undo.move, self.size)
        self.grid[r, c] = EMPTY
        for s in undo.captured:
            rr, cc = divmod(s, self.size)
            self.grid[rr, cc] = 3 - undo.color
        self._hash = undo.prev_hash
        self.passes = undo.prev_passes
        self.to_play = undo.prev_to_play
        self.last_move = None if undo.prev_last == -2 else undo.prev_last
        self.move_count = undo.prev_move_count
        self._seen.discard(self._hist.pop())

    def play_sequence(self, moves: Iterable[int]) -> "Board":
        for mv in moves:
            self.push(mv)
        return self

    # ----------------------------------------------------------------- scoring
    def score(self) -> float:
        """Area score from black's perspective (negative = white ahead)."""
        flat = self.grid.flat
        n = self.n_points
        visited = np.zeros(n, dtype=bool)
        black = white = 0
        for idx in range(n):
            if visited[idx]:
                continue
            v = int(flat[idx])
            if v == BLACK:
                black += 1
                visited[idx] = True
                continue
            if v == WHITE:
                white += 1
                visited[idx] = True
                continue
            # Flood fill an empty region and look at its border colours.
            region: list[int] = []
            border: set[int] = set()
            stack = [idx]
            visited[idx] = True
            while stack:
                p = stack.pop()
                region.append(p)
                for q in self._nbrs[p]:
                    w = int(flat[q])
                    if w == EMPTY:
                        if not visited[q]:
                            visited[q] = True
                            stack.append(q)
                    else:
                        border.add(w)
            if border == {BLACK}:
                black += len(region)
            elif border == {WHITE}:
                white += len(region)
        return float(black - white - self.komi)

    def result(self) -> int:
        """+1 black wins, -1 white wins, 0 draw (integer komi only)."""
        s = self.score()
        if abs(s) < 1e-9:
            return 0
        return 1 if s > 0 else -1

    def value_for(self, player: int) -> float:
        r = self.result()
        return float(r if player == BLACK else -r)

    # ----------------------------------------------------------------- display
    def as_ascii(self) -> str:
        chars = {BLACK: "X", WHITE: "O", EMPTY: "."}
        return "\n".join(
            "".join(chars[int(v)] for v in row) for row in self.grid
        )

    def __str__(self) -> str:
        return self.as_ascii()
