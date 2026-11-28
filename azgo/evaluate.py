"""Evaluation matches against a random player or another checkpoint."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .games import make_board
from .go import BLACK, PASS, WHITE, Board
from .mcts import MCTS, Node


@dataclass
class MatchResult:
    games: int
    wins: int
    losses: int
    draws: int

    @property
    def winrate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    def __str__(self) -> str:
        return (
            f"{self.games} games: {self.wins}W {self.losses}L {self.draws}D "
            f"(winrate {self.winrate:.3f})"
        )


class _Slot:
    __slots__ = ("board", "net_color", "moves", "action")

    def __init__(self, board, net_color: int) -> None:
        self.board = board
        self.net_color = net_color
        self.moves = 0
        self.action: int | None = None


def _random_action(board: Board, rng: np.random.Generator, pass_action: bool) -> int:
    legal = board.legal_moves()
    if pass_action:
        legal = legal + [PASS]
    return int(legal[rng.integers(0, len(legal))])


def play_matches(
    net: torch.nn.Module,
    mcts_cfg,
    game_cfg,
    n_games: int,
    sims: int,
    device: str | torch.device = "cuda",
    opponent: str = "random",
    opponent_net: torch.nn.Module | None = None,
    amp: bool = True,
    seed: int = 0,
    pass_action: bool = True,
) -> MatchResult:
    if opponent not in ("random", "checkpoint"):
        raise ValueError("opponent must be 'random' or 'checkpoint'")
    if opponent == "checkpoint" and opponent_net is None:
        raise ValueError("opponent_net is required for a checkpoint match")

    rng = np.random.default_rng(seed)
    size = game_cfg.size
    max_moves = 2 * size * size
    mcts = MCTS(net, mcts_cfg, device, amp=amp, pass_action=pass_action)
    opp_mcts = (
        MCTS(opponent_net, mcts_cfg, device, amp=amp, pass_action=pass_action)
        if opponent_net is not None
        else None
    )

    slots = [
        _Slot(make_board(game_cfg), BLACK if i % 2 == 0 else WHITE)
        for i in range(n_games)
    ]
    won = lost = drawn = 0

    while slots:
        ours = [s for s in slots if s.board.to_play == s.net_color]
        theirs = [s for s in slots if s.board.to_play != s.net_color]

        if ours:
            roots = [Node(1.0) for _ in ours]
            mcts.search_batch(
                [s.board for s in ours], roots, sims=sims, add_noise=False, rng=rng
            )
            for slot, root in zip(ours, roots):
                slot.action = mcts.select_action(root, 0.0)

        if opp_mcts is not None and theirs:
            roots = [Node(1.0) for _ in theirs]
            opp_mcts.search_batch(
                [s.board for s in theirs], roots, sims=sims, add_noise=False, rng=rng
            )
            for slot, root in zip(theirs, roots):
                slot.action = opp_mcts.select_action(root, 0.0)

        nxt: list[_Slot] = []
        for slot in slots:
            if slot.board.to_play == slot.net_color:
                action = slot.action
            elif opp_mcts is not None:
                action = slot.action
            else:
                action = _random_action(slot.board, rng, pass_action)

            move = PASS if pass_action and action == size * size else int(action)
            slot.board.push(move)
            slot.moves += 1

            if slot.board.is_terminal() or slot.moves >= max_moves:
                res = slot.board.result()
                if res == 0:
                    drawn += 1
                elif (res > 0) == (slot.net_color == BLACK):
                    won += 1
                else:
                    lost += 1
            else:
                nxt.append(slot)
        slots = nxt

    return MatchResult(games=n_games, wins=won, losses=lost, draws=drawn)
