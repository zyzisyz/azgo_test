"""PyTorch policy/value network (AlphaGo Zero style residual tower)."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class AZNet(nn.Module):
    """Residual trunk with a policy head and a scalar value head.

    ``forward`` returns ``(logits, value)`` where ``logits`` has shape
    ``(B, size*size+1)`` (the extra entry is pass) and ``value`` has shape
    ``(B,)`` in ``[-1, 1]``.
    """

    def __init__(
        self,
        board_size: int = 7,
        in_channels: int = 4,
        channels: int = 64,
        blocks: int = 4,
        head_channels: int = 32,
        value_hidden: int = 128,
        pass_action: bool = True,
    ) -> None:
        super().__init__()
        self.board_size = int(board_size)
        self.in_channels = int(in_channels)
        self.channels = int(channels)
        self.blocks = int(blocks)
        self.head_channels = int(head_channels)
        self.value_hidden = int(value_hidden)
        self.pass_action = bool(pass_action)
        self.policy_size = self.board_size * self.board_size + (1 if pass_action else 0)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.trunk = nn.Sequential(*[ResBlock(channels) for _ in range(blocks)])
        self.policy_conv = nn.Sequential(
            nn.Conv2d(channels, head_channels, 1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.policy_fc = nn.Linear(
            head_channels * self.board_size * self.board_size, self.policy_size
        )
        self.value_conv = nn.Sequential(
            nn.Conv2d(channels, head_channels, 1, bias=False),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(inplace=True),
        )
        self.value_fc1 = nn.Linear(
            head_channels * self.board_size * self.board_size, value_hidden
        )
        self.value_fc2 = nn.Linear(value_hidden, 1)

        # Small final layers keep the initial policy close to uniform.
        nn.init.normal_(self.policy_fc.weight, std=0.01)
        nn.init.zeros_(self.policy_fc.bias)
        nn.init.normal_(self.value_fc2.weight, std=0.01)
        nn.init.zeros_(self.value_fc2.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.trunk(x)
        p = self.policy_conv(x).flatten(1)
        logits = self.policy_fc(p)
        v = F.relu(self.value_fc1(self.value_conv(x).flatten(1)))
        value = torch.tanh(self.value_fc2(v)).squeeze(-1)
        return logits, value

    @property
    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def save_net(net: AZNet, path: str, meta: dict[str, Any] | None = None) -> None:
    full = {
        "board_size": net.board_size,
        "in_channels": net.in_channels,
        "channels": net.channels,
        "blocks": net.blocks,
        "head_channels": net.head_channels,
        "value_hidden": net.value_hidden,
        "pass_action": net.pass_action,
    }
    full.update(meta or {})
    torch.save({"state_dict": net.state_dict(), "meta": full}, path)


def load_net(path: str, device: str | torch.device = "cpu") -> tuple[AZNet, dict[str, Any]]:
    """Load either a ``save_net`` file or a training checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "state_dict" in ckpt:
        state = ckpt["state_dict"]
        meta = ckpt.get("meta", {})
    else:  # training checkpoint written by train.py
        state = ckpt["net"]
        cfg = ckpt["config"]
        meta = {
            "board_size": cfg["game"]["size"],
            "pass_action": cfg["game"].get("rules", "go") != "gomoku",
            **cfg["net"],
        }
    net = AZNet(**meta)
    net.load_state_dict(state)
    net.to(device)
    net.eval()
    return net, meta
