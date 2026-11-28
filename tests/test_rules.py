"""Rule engine tests: captures, suicide, ko/superko, scoring, push/pop."""

import unittest

import numpy as np

from azgo.go import BLACK, EMPTY, PASS, WHITE, Board, IllegalMove


class TestRules(unittest.TestCase):
    def test_capture_single_stone(self):
        board = Board.from_ascii(["O..", "...", "..."])
        board.push(1)  # black (0,1)
        board.push(PASS)  # white passes
        self.assertEqual(int(board.grid[0, 0]), WHITE)
        board.push(3)  # black (1,0) removes the white stone's last liberty
        self.assertEqual(int(board.grid[0, 0]), EMPTY)

    def test_capture_group(self):
        board = Board.from_ascii(["OO..", "XX..", "....", "...."])
        board.push(2)  # black (0,2) captures the two white stones
        self.assertEqual(int(board.grid[0, 0]), EMPTY)
        self.assertEqual(int(board.grid[0, 1]), EMPTY)

    def test_suicide_is_illegal(self):
        board = Board.from_ascii([".X.", "X..", "..."], to_play=WHITE)
        self.assertFalse(board.is_legal(0))
        with self.assertRaises(IllegalMove):
            board.push(0)

    def test_ko_superko(self):
        board = Board.from_ascii([".XO.", "XO.O", ".XO.", "...."])
        board.push(6)  # black (1,2) captures the white stone at (1,1)
        self.assertEqual(int(board.grid[1, 1]), EMPTY)
        # White recapturing would recreate the previous position: superko.
        self.assertFalse(board.is_legal(5))
        with self.assertRaises(IllegalMove):
            board.push(5)

    def test_occupied_point(self):
        board = Board(3)
        board.push(0)
        self.assertFalse(board.is_legal(0))
        with self.assertRaises(IllegalMove):
            board.push(0)

    def test_two_passes_end_game(self):
        board = Board(3, komi=0.5)
        board.push(PASS)
        self.assertFalse(board.is_terminal())
        board.push(PASS)
        self.assertTrue(board.is_terminal())
        self.assertAlmostEqual(board.score(), -0.5)
        self.assertEqual(board.result(), -1)

    def test_scoring(self):
        empty = Board(3, komi=0.0)
        self.assertAlmostEqual(empty.score(), 0.0)
        self.assertAlmostEqual(Board(3, komi=7.5).score(), -7.5)

        one_stone = Board.from_ascii(["...", "...", "..."], komi=0.0)
        one_stone.push(4)  # centre stone owns the whole empty region
        self.assertAlmostEqual(one_stone.score(), 9.0)
        self.assertEqual(one_stone.result(), 1)

    def test_push_pop_restores_state(self):
        board = Board(5, komi=7.5)
        h0 = board.hash
        u1 = board.push(12)
        self.assertNotEqual(board.hash, h0)
        u2 = board.push(13)
        board.pop(u2)
        self.assertEqual(board.move_count, 1)
        board.pop(u1)
        self.assertEqual(board.hash, h0)
        self.assertEqual(board.move_count, 0)
        self.assertEqual(board.to_play, BLACK)
        self.assertIsNone(board.last_move)

    def test_capture_undo_restores_stones(self):
        board = Board.from_ascii(["O..", "...", "..."])
        u1 = board.push(1)
        u2 = board.push(PASS)
        u3 = board.push(3)
        self.assertEqual(int(board.grid[0, 0]), EMPTY)
        board.pop(u3)
        self.assertEqual(int(board.grid[0, 0]), WHITE)
        board.pop(u2)
        board.pop(u1)
        self.assertEqual(int(board.grid[0, 1]), EMPTY)

    def test_from_ascii_hash_matches_play(self):
        played = Board(3)
        played.push(4)
        built = Board.from_ascii(["...", ".X.", "..."])
        self.assertEqual(played.hash, built.hash)

    def test_random_playout_consistency(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            board = Board(5, komi=4.5)
            moves = 0
            while not board.is_terminal() and moves < 400:
                legal = board.legal_moves()
                if not legal or rng.random() < 0.02:
                    mv = PASS
                else:
                    mv = int(legal[rng.integers(0, len(legal))])
                # Every point reported legal by the mask must be playable.
                if mv != PASS:
                    self.assertTrue(board.is_legal(mv))
                board.push(mv)
                moves += 1
            self.assertIn(board.result(), (-1, 0, 1))


if __name__ == "__main__":
    unittest.main()
