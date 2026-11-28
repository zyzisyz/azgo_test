"""Game factory: pick the rule set (Go or freestyle Gomoku) from config."""

from __future__ import annotations

from .config import GameConfig
from .go import Board as GoBoard
from .gomoku import GomokuBoard


def has_pass(game: GameConfig) -> bool:
    """Gomoku has no pass action; Go does."""
    return game.rules != "gomoku"


def make_board(game: GameConfig, size: int | None = None):
    size = int(game.size if size is None else size)
    if game.rules == "gomoku":
        return GomokuBoard(size)
    return GoBoard(size, game.komi)


def policy_size(game: GameConfig) -> int:
    return game.size * game.size + (1 if has_pass(game) else 0)
