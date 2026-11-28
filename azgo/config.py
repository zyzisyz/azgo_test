"""Configuration dataclasses and YAML loading."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any

import yaml


@dataclass
class GameConfig:
    rules: str = "go"  # "go" | "gomoku" (freestyle, no forbidden moves)
    size: int = 7
    komi: float = 7.5


@dataclass
class NetConfig:
    channels: int = 64
    blocks: int = 4
    in_channels: int = 4
    head_channels: int = 32
    value_hidden: int = 128


@dataclass
class MCTSConfig:
    sims: int = 160
    c_puct: float = 2.0
    dirichlet_alpha: float = 0.3
    noise_eps: float = 0.25


@dataclass
class SelfPlayConfig:
    games_per_iter: int = 32
    parallel_games: int = 16
    temp_moves: int = 12
    max_moves: int = 0  # 0 -> 2 * size * size


@dataclass
class TrainConfig:
    iterations: int = 100
    steps_per_iter: int = 100
    batch_size: int = 128
    lr: float = 2e-3
    lr_min: float = 2e-4
    warmup_steps: int = 100
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    buffer_size: int = 200_000
    eval_every: int = 10
    eval_games: int = 20
    eval_sims: int = 100
    save_every: int = 10
    device: str = "cuda"
    amp: bool = True
    seed: int = 0
    run_dir: str = "runs/7x7"
    max_minutes: float = 0.0
    log_every: int = 1


@dataclass
class Config:
    game: GameConfig = field(default_factory=GameConfig)
    net: NetConfig = field(default_factory=NetConfig)
    mcts: MCTSConfig = field(default_factory=MCTSConfig)
    selfplay: SelfPlayConfig = field(default_factory=SelfPlayConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _build(cls: type, data: dict[str, Any] | None) -> Any:
    data = dict(data or {})
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def load_config(path: str) -> Config:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return Config(
        game=_build(GameConfig, raw.get("game")),
        net=_build(NetConfig, raw.get("net")),
        mcts=_build(MCTSConfig, raw.get("mcts")),
        selfplay=_build(SelfPlayConfig, raw.get("selfplay")),
        train=_build(TrainConfig, raw.get("train")),
    )


def save_config(cfg: Config, path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.to_dict(), fh, sort_keys=False, allow_unicode=True)
