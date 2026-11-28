"""PUCT Monte-Carlo tree search with batched leaf evaluation.

A single :class:`MCTS` instance owns no board state: every call receives the
board(s) to search.  ``search_batch`` runs one search per board *in lockstep*,
so the neural network sees a batch of ``len(boards)`` leaf positions per
simulation step.  That is what makes self-play on a single consumer GPU fast.

Tree reuse: after a real move ``root = root.children[action]``; the child's
subtree already contains valid statistics because its position (and the
whole history that produced it) is unchanged.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .features import encode_batch, policy_size
from .go import PASS, Board


class Node:
    __slots__ = ("prior", "n", "w", "children", "expanded", "terminal", "terminal_value")

    def __init__(self, prior: float = 1.0) -> None:
        self.prior = float(prior)
        self.n = 0
        self.w = 0.0
        self.children: dict[int, "Node"] = {}
        self.expanded = False
        self.terminal = False
        self.terminal_value = 0.0

    def q(self) -> float:
        return self.w / self.n if self.n else 0.0


class MCTS:
    def __init__(
        self,
        net: torch.nn.Module,
        cfg: Any,
        device: str | torch.device,
        amp: bool = True,
        pass_action: bool = True,
    ) -> None:
        self.net = net
        self.cfg = cfg
        self.device = torch.device(device)
        self.amp = bool(amp) and self.device.type == "cuda"
        self.pass_action = bool(pass_action)

    # ------------------------------------------------------------- inference
    def _infer(self, boards: list[Board]) -> tuple[np.ndarray, np.ndarray]:
        states = torch.from_numpy(encode_batch(boards)).to(self.device)
        with torch.inference_mode():
            with torch.autocast(
                device_type=self.device.type, dtype=torch.bfloat16, enabled=self.amp
            ):
                logits, value = self.net(states)
        probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        values = value.float().cpu().numpy()
        return probs, values

    # --------------------------------------------------------------- tree ops
    def expand(self, node: Node, board: Board, priors: np.ndarray) -> None:
        size = board.size
        n = size * size
        mask = board.legal_mask()
        total = float(priors[:n][mask].sum())
        if self.pass_action:
            total += float(priors[n])
        if total <= 0:
            total = 1.0
        children: dict[int, Node] = {}
        for mv in np.nonzero(mask)[0]:
            children[int(mv)] = Node(float(priors[mv]) / total)
        if self.pass_action:
            children[PASS] = Node(float(priors[n]) / total)
        node.children = children
        node.expanded = True

    def _add_noise(self, node: Node, rng: np.random.Generator) -> None:
        if not node.children:
            return
        moves = list(node.children)
        noise = rng.dirichlet([self.cfg.dirichlet_alpha] * len(moves))
        eps = float(self.cfg.noise_eps)
        for mv, e in zip(moves, noise):
            child = node.children[mv]
            child.prior = (1.0 - eps) * child.prior + eps * float(e)

    def _select(self, node: Node) -> int:
        sqrt_n = math.sqrt(node.n + 1.0)
        best_mv = PASS
        best = -math.inf
        for mv, child in node.children.items():
            q = child.q()
            u = self.cfg.c_puct * child.prior * sqrt_n / (1.0 + child.n)
            s = q + u
            if s > best:
                best = s
                best_mv = mv
        return best_mv

    # ----------------------------------------------------------------- search
    def search_batch(
        self,
        boards: list[Board],
        roots: list[Node],
        sims: int | None = None,
        add_noise: bool = False,
        rng: np.random.Generator | None = None,
    ) -> None:
        if len(boards) != len(roots):
            raise ValueError("boards and roots must have the same length")
        if rng is None:
            rng = np.random.default_rng()
        sims = int(self.cfg.sims if sims is None else sims)

        # Lazily expand roots (new games or after an opponent move).
        todo = [i for i, r in enumerate(roots) if not r.expanded]
        if todo:
            live = [i for i in todo if not boards[i].is_terminal()]
            if live:
                probs, _ = self._infer([boards[i] for i in live])
                for j, i in enumerate(live):
                    self.expand(roots[i], boards[i], probs[j])
            for i in todo:
                if boards[i].is_terminal():
                    roots[i].terminal = True
                    roots[i].terminal_value = boards[i].value_for(boards[i].to_play)

        if add_noise:
            for root in roots:
                self._add_noise(root, rng)

        for _ in range(sims):
            entries: list[tuple[int, list[Node], list[Any], Node | None, float | None]] = []
            for i, board in enumerate(boards):
                node = roots[i]
                if node.terminal:
                    entries.append((i, [], [], None, node.terminal_value))
                    continue
                path: list[Node] = []
                undos: list[Any] = []
                while node.expanded:
                    mv = self._select(node)
                    undos.append(board.push(mv))
                    node = node.children[mv]
                    path.append(node)
                    if board.is_terminal():
                        node.terminal = True
                        node.terminal_value = board.value_for(board.to_play)
                        break
                entries.append(
                    (i, path, undos, node, node.terminal_value if node.terminal else None)
                )

            to_eval = [(k, e) for k, e in enumerate(entries) if e[4] is None]
            if to_eval:
                probs, values = self._infer([boards[e[0]] for _, e in to_eval])
                for j, (k, e) in enumerate(to_eval):
                    i, path, undos, node, _ = e
                    assert node is not None
                    self.expand(node, boards[i], probs[j])
                    entries[k] = (i, path, undos, node, float(values[j]))

            for i, path, undos, _node, value in entries:
                assert value is not None
                v = -float(value)
                for nd in reversed(path):
                    nd.n += 1
                    nd.w += v
                    v = -v
                roots[i].n += 1
                for undo in reversed(undos):
                    boards[i].pop(undo)

    # ------------------------------------------------------------- action pick
    def select_action(
        self, node: Node, temperature: float, rng: np.random.Generator | None = None
    ) -> int:
        if rng is None:
            rng = np.random.default_rng()
        moves = list(node.children)
        if not moves:
            raise RuntimeError("cannot select an action from an empty node")
        visits = np.array([node.children[m].n for m in moves], dtype=np.float64)
        if visits.sum() <= 0:
            priors = np.array([node.children[m].prior for m in moves], dtype=np.float64)
            if priors.sum() <= 0:
                priors = np.ones_like(priors)
            p = priors / priors.sum()
            if temperature <= 1e-3:
                return int(moves[int(p.argmax())])
            return int(rng.choice(moves, p=p))
        if temperature <= 1e-3:
            return int(moves[int(visits.argmax())])
        weights = visits ** (1.0 / float(temperature))
        p = weights / weights.sum()
        return int(rng.choice(moves, p=p))

    def best_action(self, board: Board, sims: int | None = None) -> int:
        """Search a single position and return the most visited action."""
        root = Node(1.0)
        self.search_batch([board], [root], sims=sims, add_noise=False)
        return self.select_action(root, 0.0)

    @staticmethod
    def visits(node: Node, size: int, pass_action: bool = True) -> np.ndarray:
        """Visit counts as an array of length ``size*size(+1)`` (pass last)."""
        out = np.zeros(policy_size(size, pass_action), dtype=np.float32)
        for mv, child in node.children.items():
            out[mv if mv >= 0 else size * size] = child.n
        return out
