"""AlphaGo Zero style training loop: self-play -> replay -> gradient steps."""

from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import asdict
from typing import Any

import torch
import torch.nn.functional as F

from .config import Config, save_config
from .evaluate import MatchResult, play_matches
from .network import AZNet
from .replay import ReplayBuffer
from .selfplay import SelfPlayEngine
from .utils import human_time, set_seed


def build_net(cfg: Config) -> AZNet:
    return AZNet(
        board_size=cfg.game.size,
        in_channels=cfg.net.in_channels,
        channels=cfg.net.channels,
        blocks=cfg.net.blocks,
        head_channels=cfg.net.head_channels,
        value_hidden=cfg.net.value_hidden,
        pass_action=cfg.game.rules != "gomoku",
    )


def _lr_at(step: int, cfg: Config) -> float:
    t = cfg.train
    if t.warmup_steps and step < t.warmup_steps:
        return t.lr * max(step, 1) / t.warmup_steps
    total = max(1, t.iterations * t.steps_per_iter)
    span = max(1, total - t.warmup_steps)
    p = min(1.0, max(0.0, (step - t.warmup_steps) / span))
    return t.lr_min + (t.lr - t.lr_min) * 0.5 * (1.0 + math.cos(math.pi * p))


def _save(path: str, net: AZNet, opt, cfg: Config, iteration: int, step: int, best: float) -> None:
    torch.save(
        {
            "net": net.state_dict(),
            "opt": opt.state_dict(),
            "iteration": iteration,
            "global_step": step,
            "best_winrate": best,
            "config": cfg.to_dict(),
        },
        path,
    )


def train(cfg: Config, resume: str | None = None) -> dict[str, Any]:
    t = cfg.train
    set_seed(t.seed)

    device = torch.device(t.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA unavailable, falling back to CPU")
        device = torch.device("cpu")
    amp = bool(t.amp) and device.type == "cuda"

    os.makedirs(t.run_dir, exist_ok=True)
    save_config(cfg, os.path.join(t.run_dir, "config.yaml"))
    log_path = os.path.join(t.run_dir, "log.csv")
    log_new = not (os.path.exists(log_path) and resume)

    net = build_net(cfg).to(device)
    print(
        f"board {cfg.game.size}x{cfg.game.size}  params {net.num_params:,}  "
        f"device {device}  amp {amp}"
    )

    opt = torch.optim.AdamW(net.parameters(), lr=t.lr, weight_decay=t.weight_decay)
    start_iter = 1
    global_step = 0
    best = 0.0
    if resume:
        ckpt = torch.load(resume, map_location="cpu", weights_only=False)
        net.load_state_dict(ckpt["net"])
        opt.load_state_dict(ckpt["opt"])
        start_iter = int(ckpt["iteration"]) + 1
        global_step = int(ckpt["global_step"])
        best = float(ckpt.get("best_winrate", 0.0))
        print(f"resumed from {resume} at iteration {start_iter - 1}")

    pass_action = cfg.game.rules != "gomoku"
    buffer = ReplayBuffer(
        t.buffer_size,
        cfg.game.size,
        cfg.net.in_channels,
        device=device,
        seed=t.seed + 1,
        pass_action=pass_action,
    )
    engine = SelfPlayEngine(net, cfg, device=device, seed=t.seed, amp=amp)

    log_fh = open(log_path, "a" if not log_new else "w", newline="", encoding="utf-8")
    log = csv.writer(log_fh)
    if log_new:
        log.writerow(
            [
                "iteration",
                "games",
                "positions",
                "buffer",
                "policy_loss",
                "value_loss",
                "lr",
                "gen_s",
                "train_s",
                "winrate_random",
                "elapsed_s",
            ]
        )

    start_time = time.perf_counter()
    last: dict[str, Any] = {}
    for iteration in range(start_iter, t.iterations + 1):
        net.eval()
        t0 = time.perf_counter()
        records = engine.generate(
            cfg.selfplay.games_per_iter,
            slots=cfg.selfplay.parallel_games,
            add_noise=True,
        )
        gen_s = time.perf_counter() - t0
        positions = buffer.add(records)

        net.train()
        t1 = time.perf_counter()
        sum_p = sum_v = 0.0
        steps_done = 0
        if len(buffer) >= t.batch_size:
            for _ in range(t.steps_per_iter):
                states, policies, z = buffer.sample(t.batch_size)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                    logits, value = net(states)
                logp = F.log_softmax(logits.float(), dim=-1)
                loss_p = -(policies * logp).sum(dim=-1).mean()
                loss_v = F.mse_loss(value.float(), z)
                loss = loss_p + loss_v
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if t.grad_clip:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), t.grad_clip)
                global_step += 1
                lr = _lr_at(global_step, cfg)
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.step()
                sum_p += float(loss_p.detach())
                sum_v += float(loss_v.detach())
                steps_done += 1
        train_s = time.perf_counter() - t1

        winrate: float | None = None
        if t.eval_every and iteration % t.eval_every == 0:
            net.eval()
            result: MatchResult = play_matches(
                net,
                cfg.mcts,
                cfg.game,
                n_games=t.eval_games,
                sims=t.eval_sims,
                device=device,
                opponent="random",
                amp=amp,
                seed=t.seed + iteration,
                pass_action=pass_action,
            )
            winrate = result.winrate
            if winrate >= best:
                best = winrate
                _save(
                    os.path.join(t.run_dir, "best.pt"),
                    net, opt, cfg, iteration, global_step, best,
                )
            print(f"  eval vs random: {result}")

        elapsed = time.perf_counter() - start_time
        _save(
            os.path.join(t.run_dir, "latest.pt"),
            net, opt, cfg, iteration, global_step, best,
        )
        if t.save_every and iteration % t.save_every == 0:
            _save(
                os.path.join(t.run_dir, f"iter_{iteration:04d}.pt"),
                net, opt, cfg, iteration, global_step, best,
            )

        avg_p = sum_p / steps_done if steps_done else 0.0
        avg_v = sum_v / steps_done if steps_done else 0.0
        lr_now = opt.param_groups[0]["lr"]
        log.writerow(
            [
                iteration,
                len(records),
                positions,
                len(buffer),
                f"{avg_p:.4f}",
                f"{avg_v:.4f}",
                f"{lr_now:.6f}",
                f"{gen_s:.2f}",
                f"{train_s:.2f}",
                "" if winrate is None else f"{winrate:.3f}",
                f"{elapsed:.1f}",
            ]
        )
        log_fh.flush()

        if iteration % max(1, t.log_every) == 0:
            print(
                f"iter {iteration:4d}/{t.iterations} | games {len(records):3d} "
                f"pos {positions:4d} buf {len(buffer):6d} | "
                f"p {avg_p:.3f} v {avg_v:.3f} lr {lr_now:.1e} | "
                f"gen {gen_s:.1f}s train {train_s:.1f}s | {human_time(elapsed)}"
            )

        last = {
            "iteration": iteration,
            "winrate_random": winrate,
            "best_winrate": best,
            "buffer": len(buffer),
            "elapsed": elapsed,
        }
        if t.max_minutes and elapsed >= t.max_minutes * 60:
            print(f"[stop] time budget {t.max_minutes:.0f} min reached")
            break

    log_fh.close()
    _save(
        os.path.join(t.run_dir, "latest.pt"),
        net, opt, cfg, last.get("iteration", start_iter), global_step, best,
    )
    print(f"done in {human_time(time.perf_counter() - start_time)}; run dir: {t.run_dir}")
    return last
