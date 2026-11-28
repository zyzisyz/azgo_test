"""Vectorised self-play: run many games in lockstep, one NN batch per sim."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch

from .config import Config
from .features import encode
from .games import make_board
from .go import BLACK, PASS
from .mcts import MCTS, Node


@dataclass
class GameRecord:
    states: np.ndarray  # (T, C, S, S) uint8
    policies: np.ndarray  # (T, S*S+1) float16
    players: np.ndarray  # (T,) int8
    z: np.ndarray  # (T,) float16
    moves: list[int]
    result: int


class _Slot:
    __slots__ = ("board", "root", "states", "policies", "players", "moves")

    def __init__(self, board) -> None:
        self.board = board
        self.root = Node(1.0)
        self.states: list[np.ndarray] = []
        self.policies: list[np.ndarray] = []
        self.players: list[int] = []
        self.moves: list[int] = []


class SelfPlayEngine:
    def __init__(
        self,
        net: torch.nn.Module,
        cfg: Config,
        device: str | torch.device = "cuda",
        seed: int = 0,
        amp: bool = True,
    ) -> None:
        self.net = net
        self.cfg = cfg
        self.game_cfg = cfg.game
        self.sp_cfg = cfg.selfplay
        self.mcts_cfg = cfg.mcts
        self.pass_action = cfg.game.rules != "gomoku"
        self.mcts = MCTS(net, cfg.mcts, device, amp=amp, pass_action=self.pass_action)
        self.rng = np.random.default_rng(seed)
        self.max_moves = (
            int(self.sp_cfg.max_moves)
            if self.sp_cfg.max_moves
            else 2 * self.game_cfg.size * self.game_cfg.size
        )

    def _new_slot(self) -> _Slot:
        return _Slot(make_board(self.game_cfg))

    def _finish(self, slot: _Slot) -> GameRecord:
        board = slot.board
        result = board.result()
        players = np.asarray(slot.players, dtype=np.int8)
        z = np.where(players == BLACK, result, -result).astype(np.float16)
        states = np.stack(slot.states, axis=0).astype(np.uint8)
        policies = np.stack(slot.policies, axis=0).astype(np.float16)
        return GameRecord(states, policies, players, z, list(slot.moves), result)

    def generate(
        self,
        num_games: int,
        slots: int | None = None,
        add_noise: bool = True,
        progress: Callable[[int, int], None] | None = None,
    ) -> list[GameRecord]:
        size = self.game_cfg.size
        action_pass = size * size
        slots = max(1, min(int(slots or num_games), num_games))
        active = [self._new_slot() for _ in range(slots)]
        records: list[GameRecord] = []
        temp_moves = int(self.sp_cfg.temp_moves)

        while len(records) < num_games:
            self.mcts.search_batch(
                [s.board for s in active],
                [s.root for s in active],
                sims=self.mcts_cfg.sims,
                add_noise=add_noise,
                rng=self.rng,
            )
            nxt: list[_Slot] = []
            for slot in active:
                visits = MCTS.visits(slot.root, size, self.pass_action)
                total = float(visits.sum())
                if total <= 0:
                    visits = np.ones_like(visits)
                    total = float(visits.size)
                pi = visits / total
                slot.states.append(encode(slot.board))
                slot.policies.append(pi.astype(np.float16))
                slot.players.append(slot.board.to_play)

                temperature = 1.0 if len(slot.moves) < temp_moves else 1e-3
                action = self.mcts.select_action(slot.root, temperature, self.rng)
                move = PASS if self.pass_action and action == action_pass else int(action)
                slot.moves.append(move)
                slot.board.push(move)
                slot.root = slot.root.children[action]

                if slot.board.is_terminal() or len(slot.moves) >= self.max_moves:
                    records.append(self._finish(slot))
                    if progress is not None:
                        progress(len(records), num_games)
                    if len(records) < num_games:
                        nxt.append(self._new_slot())
                else:
                    nxt.append(slot)
            active = nxt

        return records
