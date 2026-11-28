"""Minimal SGF writer (for eyeballing self-play games in any Go viewer)."""

from __future__ import annotations

from .go import PASS


def moves_to_sgf(
    size: int,
    komi: float,
    moves: list[int],
    result: str = "?",
    rules: str = "Chinese",
    name: str = "",
    gm: int = 1,
) -> str:
    head = (
        f"(;GM[{gm}]FF[4]CA[UTF-8]AP[azgo:1.0]SZ[{size}]KM[{komi}]"
        f"RU[{rules}]RE[{result}]"
    )
    if name:
        head += f"GN[{name}]"
    body = []
    for i, mv in enumerate(moves):
        color = "B" if i % 2 == 0 else "W"
        if mv == PASS:
            body.append(f";{color}[]")
        else:
            r, c = divmod(mv, size)
            body.append(f";{color}[{chr(97 + c)}{chr(97 + r)}]")
    return head + "".join(body) + ")"


def result_string(board) -> str:
    if not hasattr(board, "score"):  # Gomoku: no score, just a result
        r = board.result()
        return "B+R" if r > 0 else "W+R" if r < 0 else "Draw"
    s = board.score()
    if abs(s) < 1e-9:
        return "0"
    who = "B" if s > 0 else "W"
    return f"{who}+{abs(s):.1f}"
