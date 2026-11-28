"""CLI helper tests: coordinate parsing, board rendering, SGF output."""

import unittest

from azgo.go import BLACK, PASS, WHITE, Board
from azgo.sgf import moves_to_sgf, result_string
from azgo.utils import format_board, move_str, parse_move


class TestCoordinates(unittest.TestCase):
    def test_parse_roundtrip(self):
        for size in (5, 7, 9):
            for mv in range(size * size):
                text = move_str(mv, size)
                self.assertEqual(parse_move(text, size), mv)

    def test_parse_corners(self):
        self.assertEqual(parse_move("a1", 7), 6 * 7 + 0)
        self.assertEqual(parse_move("g7", 7), 6)
        self.assertEqual(parse_move("A1", 7), 42)
        self.assertEqual(parse_move("pass", 7), PASS)

    def test_parse_errors(self):
        for bad in ("", "z9", "a0", "h1", "hello"):
            with self.assertRaises(ValueError):
                parse_move(bad, 7)
        self.assertEqual(parse_move("resign", 7), "resign")

    def test_format_board(self):
        board = Board(3)
        board.push(4)
        text = format_board(board)
        self.assertIn("A B C", text)
        self.assertIn("3 . . .", text)
        self.assertIn("X", text)


class TestSgf(unittest.TestCase):
    def test_sgf_structure(self):
        moves = [0, 8, PASS, 2]
        sgf = moves_to_sgf(3, 6.5, moves, result="B+1.0", name="t")
        self.assertTrue(sgf.startswith("(;GM[1]"))
        self.assertIn("SZ[3]", sgf)
        self.assertIn("KM[6.5]", sgf)
        self.assertIn("RE[B+1.0]", sgf)
        self.assertIn(";B[aa]", sgf)
        self.assertIn(";B[]", sgf)
        self.assertTrue(sgf.endswith(")"))

    def test_result_string(self):
        board = Board(3, komi=0.0)
        board.push(4)  # black owns everything -> +9
        self.assertTrue(result_string(board).startswith("B+"))
        empty = Board(3, komi=5.5)
        self.assertEqual(result_string(empty), "W+5.5")


if __name__ == "__main__":
    unittest.main()
