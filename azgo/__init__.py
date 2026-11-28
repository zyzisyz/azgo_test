"""azgo: a compact, readable AlphaGo Zero implementation for small-board Go."""

from .config import Config, GameConfig, MCTSConfig, NetConfig, SelfPlayConfig, TrainConfig
from .go import BLACK, EMPTY, PASS, WHITE, Board, IllegalMove
from .mcts import MCTS, Node
from .network import AZNet, load_net, save_net

__version__ = "0.1.0"

__all__ = [
    "AZNet",
    "BLACK",
    "Board",
    "Config",
    "EMPTY",
    "GameConfig",
    "IllegalMove",
    "MCTS",
    "MCTSConfig",
    "NetConfig",
    "Node",
    "PASS",
    "SelfPlayConfig",
    "TrainConfig",
    "WHITE",
    "load_net",
    "save_net",
]
