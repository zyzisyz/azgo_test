"""Freestyle Gomoku rules + integration with the AlphaZero pipeline."""

import unittest

import numpy as np

from azgo.config import Config, GameConfig, MCTSConfig, NetConfig, SelfPlayConfig, TrainConfig
from azgo.gomoku import BLACK, EMPTY, WHITE, GomokuBoard, IllegalMove
from azgo.network import AZNet
from azgo.replay import ReplayBuffer
from azgo.selfplay import SelfPlayEngine


class TestGomokuRules(unittest.TestCase):
    def test_horizontal_win(self):
        board = GomokuBoard.from_ascii(
            [".....", ".....", "XXXX.", ".....", "....."]
        )
        self.assertFalse(board.is_terminal())
        board.push(14)  # (2,4)
        self.assertTrue(board.is_terminal())
        self.assertEqual(board.result(), 1)

    def test_vertical_win(self):
        board = GomokuBoard.from_ascii(
            ["..X..", "..X..", "..X..", "..X..", "....."]
        )
        board.push(22)  # (4,2)
        self.assertTrue(board.is_terminal())
        self.assertEqual(board.result(), 1)

    def test_diagonal_win(self):
        board = GomokuBoard.from_ascii(
            ["X....", ".X...", "..X..", "...X.", "....."]
        )
        board.push(24)  # (4,4)
        self.assertTrue(board.is_terminal())

    def test_overline_also_wins_freestyle(self):
        board = GomokuBoard.from_ascii(
            ["XXXXX..", ".......", ".......", ".......", ".......", ".......", "......."]
        )
        board.push(5)  # six in a row
        self.assertTrue(board.is_terminal())
        self.assertEqual(board.result(), 1)

    def test_four_is_not_terminal(self):
        board = GomokuBoard.from_ascii(["....", "....", "....", "XXXX"])
        self.assertFalse(board.is_terminal())

    def test_no_capture(self):
        board = GomokuBoard.from_ascii(
            [".X.", "XOX", ".X."], to_play=BLACK
        )
        self.assertEqual(int(board.grid[1, 1]), WHITE)
        board.push(0)  # black fills a corner; nothing is removed
        self.assertEqual(int(board.grid[1, 1]), WHITE)
        self.assertEqual(board.move_count, 1)

    def test_full_board_is_draw(self):
        board = GomokuBoard(3)  # five in a row impossible on 3x3
        for mv in range(9):
            board.push(mv)
        self.assertTrue(board.is_terminal())
        self.assertEqual(board.result(), 0)

    def test_legal_moves_and_terminal(self):
        board = GomokuBoard(5)
        self.assertEqual(len(board.legal_moves()), 25)
        u = board.push(12)
        self.assertEqual(len(board.legal_moves()), 24)
        board.pop(u)
        self.assertEqual(len(board.legal_moves()), 25)

    def test_push_after_win_is_illegal(self):
        board = GomokuBoard.from_ascii(["XXXX.", ".....", ".....", ".....", "....."])
        board.push(4)
        with self.assertRaises(IllegalMove):
            board.push(5)
        self.assertFalse(board.is_legal(5))

    def test_pop_restores_winner(self):
        board = GomokuBoard.from_ascii(["XXXX.", ".....", ".....", ".....", "....."])
        u = board.push(4)
        self.assertTrue(board.is_terminal())
        board.pop(u)
        self.assertFalse(board.is_terminal())
        self.assertEqual(board.result(), 0)
        self.assertEqual(board.move_count, 0)

    def test_copy_independent(self):
        board = GomokuBoard(5)
        board.push(12)
        clone = board.copy()
        clone.push(13)
        self.assertEqual(board.move_count, 1)
        self.assertEqual(clone.move_count, 2)


def gomoku_cfg(sims: int = 6) -> Config:
    return Config(
        game=GameConfig(rules="gomoku", size=5, komi=0.0),
        net=NetConfig(channels=16, blocks=2, in_channels=4, head_channels=8, value_hidden=32),
        mcts=MCTSConfig(sims=sims, c_puct=1.5, dirichlet_alpha=0.3, noise_eps=0.25),
        selfplay=SelfPlayConfig(games_per_iter=2, parallel_games=2, temp_moves=4),
        train=TrainConfig(iterations=1, steps_per_iter=2, batch_size=4, device="cpu", amp=False),
    )


class TestGomokuPipeline(unittest.TestCase):
    def test_selfplay_without_pass(self):
        cfg = gomoku_cfg()
        net = AZNet(board_size=5, channels=16, blocks=2, head_channels=8, value_hidden=32).eval()
        engine = SelfPlayEngine(net, cfg, device="cpu", seed=0, amp=False)
        records = engine.generate(2, slots=2)
        for rec in records:
            self.assertEqual(rec.policies.shape[1], 25)  # no pass dimension
            self.assertAlmostEqual(float(rec.policies[0].sum()), 1.0, places=3)
            self.assertIn(rec.result, (-1, 0, 1))
        # All moves must be legal board points.
        for rec in records:
            board = GomokuBoard(5)
            for mv in rec.moves:
                self.assertGreaterEqual(mv, 0)
                board.push(mv)
            self.assertTrue(board.is_terminal())

    def test_replay_buffer_policy_size(self):
        cfg = gomoku_cfg()
        net = AZNet(board_size=5, channels=16, blocks=2, head_channels=8, value_hidden=32).eval()
        engine = SelfPlayEngine(net, cfg, device="cpu", seed=0, amp=False)
        records = engine.generate(1, slots=1)
        buf = ReplayBuffer(32, 5, 4, "cpu", pass_action=False)
        buf.add(records)
        states, policies, z = buf.sample(4)
        self.assertEqual(tuple(policies.shape), (4, 25))
        self.assertEqual(tuple(states.shape), (4, 4, 5, 5))


if __name__ == "__main__":
    unittest.main()
