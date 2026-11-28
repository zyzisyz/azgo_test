#!/usr/bin/env python3
"""Command line entry point.

Examples
--------
    python main.py train  --config configs/7x7.yaml
    python main.py eval   --config configs/7x7.yaml --checkpoint runs/7x7/best.pt
    python main.py play   --config configs/7x7.yaml --checkpoint runs/7x7/best.pt
    python main.py bench  --config configs/7x7.yaml
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np
import torch

from azgo.config import load_config
from azgo.evaluate import play_matches
from azgo.games import has_pass, make_board
from azgo.go import BLACK, PASS, WHITE
from azgo.mcts import MCTS
from azgo.network import load_net
from azgo.selfplay import SelfPlayEngine
from azgo.sgf import moves_to_sgf, result_string
from azgo.train import build_net, train
from azgo.utils import format_board, human_time, move_str, parse_move


def _device(cfg) -> torch.device:
    if cfg.train.device.startswith("cuda") and torch.cuda.is_available():
        return torch.device(cfg.train.device)
    return torch.device("cpu")


def cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.iterations is not None:
        cfg.train.iterations = args.iterations
    if args.minutes is not None:
        cfg.train.max_minutes = args.minutes
    if args.device:
        cfg.train.device = args.device
    if args.run_dir:
        cfg.train.run_dir = args.run_dir
    train(cfg, resume=args.resume)


def cmd_selfplay(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    if args.sims:
        cfg.mcts.sims = args.sims
    device = _device(cfg)
    net, _ = load_net(args.checkpoint, device)
    engine = SelfPlayEngine(net, cfg, device=device, seed=args.seed, amp=cfg.train.amp)
    records = engine.generate(
        args.games,
        slots=args.slots,
        add_noise=True,
        progress=lambda done, total: print(f"\r  games {done}/{total}", end="", flush=True),
    )
    print()

    os.makedirs(args.out, exist_ok=True)
    for i, rec in enumerate(records):
        board = make_board(cfg.game).play_sequence(rec.moves)
        is_gomoku = cfg.game.rules == "gomoku"
        sgf = moves_to_sgf(
            cfg.game.size,
            cfg.game.komi,
            rec.moves,
            result=result_string(board),
            rules="Gomoku" if is_gomoku else "Chinese",
            name=f"azgo selfplay {i}",
            gm=4 if is_gomoku else 1,
        )
        with open(os.path.join(args.out, f"game_{i:04d}.sgf"), "w", encoding="utf-8") as fh:
            fh.write(sgf)

    results = [rec.result for rec in records]
    print(
        f"saved {len(records)} games to {args.out} | "
        f"black wins {results.count(1)}, white wins {results.count(-1)}, draws {results.count(0)} | "
        f"avg length {np.mean([len(r.moves) for r in records]):.1f}"
    )


def cmd_eval(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    device = _device(cfg)
    net, _ = load_net(args.checkpoint, device)
    opponent_net = None
    if args.opponent == "checkpoint":
        if not args.opponent_checkpoint:
            raise SystemExit("--opponent-checkpoint is required for a checkpoint match")
        opponent_net, _ = load_net(args.opponent_checkpoint, device)
    res = play_matches(
        net,
        cfg.mcts,
        cfg.game,
        n_games=args.games,
        sims=args.sims or cfg.mcts.sims,
        device=device,
        opponent=args.opponent,
        opponent_net=opponent_net,
        amp=cfg.train.amp,
        seed=args.seed,
        pass_action=has_pass(cfg.game),
    )
    print(res)


def cmd_play(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    device = _device(cfg)
    net, _ = load_net(args.checkpoint, device)
    pass_action = has_pass(cfg.game)
    mcts = MCTS(net, cfg.mcts, device, amp=cfg.train.amp, pass_action=pass_action)
    board = make_board(cfg.game)
    human = BLACK if args.color.lower().startswith("b") else WHITE
    sims = args.sims or cfg.mcts.sims

    print(
        f"you play {'X (black)' if human == BLACK else 'O (white)'}; "
        f"komi {cfg.game.komi}; board {cfg.game.size}x{cfg.game.size}"
    )
    while not board.is_terminal():
        print(format_board(board))
        if board.to_play == human:
            move = None
            while move is None:
                try:
                    raw = input("your move (e.g. d4 / pass / resign): ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    return
                try:
                    parsed = parse_move(raw, cfg.game.size)
                except ValueError as exc:
                    print(f"  {exc}")
                    continue
                if parsed == "resign":
                    print("you resigned")
                    return
                if parsed == PASS and not pass_action:
                    print("  gomoku has no pass")
                    continue
                if parsed == PASS or board.is_legal(parsed):
                    move = parsed
                else:
                    print("  illegal move")
        else:
            move = mcts.best_action(board, sims=sims)
            print(f"AI plays {move_str(move, cfg.game.size)}")
        board.push(move)

    print(format_board(board))
    if pass_action:
        print(f"final score (black - white - komi): {board.score():+.1f}")
    print(f"result: {'black wins' if board.result() > 0 else 'white wins' if board.result() < 0 else 'draw'}")


def cmd_bench(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    device = _device(cfg)
    cfg.mcts.sims = args.sims or cfg.mcts.sims
    net = build_net(cfg).to(device).eval()
    amp = cfg.train.amp and device.type == "cuda"
    print(
        f"bench on {device} | board {cfg.game.size} | net "
        f"{cfg.net.channels}ch x {cfg.net.blocks}b ({net.num_params:,} params) | "
        f"sims {cfg.mcts.sims} | slots {args.slots}"
    )

    engine = SelfPlayEngine(net, cfg, device=device, seed=0, amp=amp)
    t0 = time.perf_counter()
    records = engine.generate(args.games, slots=args.slots)
    gen_s = time.perf_counter() - t0
    positions = sum(len(r.z) for r in records)
    evals = positions * cfg.mcts.sims
    print(
        f"self-play : {gen_s:.1f}s for {len(records)} games -> "
        f"{len(records) / gen_s:.2f} games/s, {positions / gen_s:.0f} pos/s, "
        f"~{evals / gen_s:.0f} NN evals/s"
    )

    from azgo.replay import ReplayBuffer

    buf = ReplayBuffer(
        cfg.train.buffer_size,
        cfg.game.size,
        cfg.net.in_channels,
        device,
        pass_action=has_pass(cfg.game),
    )
    buf.add(records)
    batch = min(args.batch, len(buf))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    net.train()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        states, policies, z = buf.sample(batch)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            logits, value = net(states)
        loss = torch.nn.functional.cross_entropy(logits.float(), policies) + torch.nn.functional.mse_loss(
            value.float(), z
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    train_s = time.perf_counter() - t0
    print(
        f"training  : {args.steps} steps @ batch {batch} -> {args.steps / train_s:.1f} steps/s, "
        f"{args.steps * batch / train_s:.0f} samples/s"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="azgo: AlphaGo Zero for small-board Go")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="run self-play + training")
    p.add_argument("--config", default="configs/7x7.yaml")
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--minutes", type=float, default=None, help="wall-clock budget in minutes")
    p.add_argument("--device", default=None)
    p.add_argument("--run-dir", default=None)
    p.add_argument("--resume", default=None)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("selfplay", help="generate self-play games with a checkpoint")
    p.add_argument("--config", default="configs/7x7.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--games", type=int, default=10)
    p.add_argument("--slots", type=int, default=8)
    p.add_argument("--sims", type=int, default=None)
    p.add_argument("--out", default="runs/selfplay")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_selfplay)

    p = sub.add_parser("eval", help="play evaluation games")
    p.add_argument("--config", default="configs/7x7.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--games", type=int, default=40)
    p.add_argument("--sims", type=int, default=None)
    p.add_argument("--opponent", choices=["random", "checkpoint"], default="random")
    p.add_argument("--opponent-checkpoint", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("play", help="play against the AI in the terminal")
    p.add_argument("--config", default="configs/7x7.yaml")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--sims", type=int, default=None)
    p.add_argument("--color", default="black", choices=["black", "white", "b", "w"])
    p.set_defaults(func=cmd_play)

    p = sub.add_parser("bench", help="measure self-play and training throughput")
    p.add_argument("--config", default="configs/7x7.yaml")
    p.add_argument("--games", type=int, default=16)
    p.add_argument("--slots", type=int, default=16)
    p.add_argument("--sims", type=int, default=None)
    p.add_argument("--steps", type=int, default=50)
    p.add_argument("--batch", type=int, default=128)
    p.set_defaults(func=cmd_bench)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
