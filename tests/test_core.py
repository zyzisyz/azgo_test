"""Feature encoding, network, MCTS, self-play and replay-buffer tests."""

import unittest

import numpy as np
import torch

from azgo.config import Config, GameConfig, MCTSConfig, NetConfig, SelfPlayConfig, TrainConfig
from azgo.features import (
    NUM_PLANES,
    augment_torch,
    dihedral_np,
    dihedral_torch,
    encode,
    transform_policy_np,
)
from azgo.go import Board
from azgo.mcts import MCTS, Node
from azgo.network import AZNet, load_net, save_net
from azgo.replay import ReplayBuffer
from azgo.selfplay import SelfPlayEngine


def small_cfg(sims: int = 8) -> Config:
    return Config(
        game=GameConfig(size=5, komi=4.5),
        net=NetConfig(channels=16, blocks=2, in_channels=4, head_channels=8, value_hidden=32),
        mcts=MCTSConfig(sims=sims, c_puct=1.5, dirichlet_alpha=0.3, noise_eps=0.25),
        selfplay=SelfPlayConfig(games_per_iter=2, parallel_games=2, temp_moves=2),
        train=TrainConfig(iterations=1, steps_per_iter=2, batch_size=4, device="cpu", amp=False),
    )


def small_net() -> AZNet:
    return AZNet(board_size=5, channels=16, blocks=2, head_channels=8, value_hidden=32)


class TestFeatures(unittest.TestCase):
    def test_encode_planes(self):
        board = Board.from_ascii(["XXO", "...", "..."], to_play=2)
        x = encode(board)
        self.assertEqual(x.shape, (NUM_PLANES, 3, 3))
        self.assertEqual(x.dtype, np.float32)
        self.assertEqual(x[0].sum(), 1)  # white owns one stone
        self.assertEqual(x[1].sum(), 2)  # black owns two
        self.assertEqual(x[2].sum(), 6)
        self.assertEqual(x[0].sum() + x[1].sum() + x[2].sum(), 9)

    def test_dihedral_inverse(self):
        x = np.arange(25, dtype=np.float32).reshape(5, 5)
        for k in range(8):
            y = dihedral_np(x, k)
            inverse = [j for j in range(8) if np.array_equal(dihedral_np(y, j), x)]
            self.assertEqual(len(inverse), 1, f"no unique inverse for k={k}")

    def test_dihedral_torch_matches_numpy(self):
        x = np.arange(49, dtype=np.float32).reshape(7, 7)
        for k in range(8):
            t = dihedral_torch(torch.from_numpy(x.copy()), k).numpy()
            self.assertTrue(np.array_equal(t, dihedral_np(x, k)), f"k={k}")

    def test_policy_transform_inverts(self):
        rng = np.random.default_rng(0)
        policy = rng.random(26).astype(np.float32)
        policy[-1] = 0.5
        for k in range(8):
            y = transform_policy_np(policy, k, 5)
            found = [
                j
                for j in range(8)
                if np.allclose(transform_policy_np(y, j, 5), policy)
            ]
            self.assertTrue(found, f"no inverse for k={k}")
            self.assertAlmostEqual(float(y.sum()), float(policy.sum()), places=5)


class TestNetwork(unittest.TestCase):
    def test_forward_shapes(self):
        net = small_net()
        logits, value = net(torch.randn(3, NUM_PLANES, 5, 5))
        self.assertEqual(tuple(logits.shape), (3, 26))
        self.assertEqual(tuple(value.shape), (3,))
        self.assertTrue(torch.all(value.abs() <= 1.0))

    def test_save_load_roundtrip(self):
        import os
        import tempfile

        net = small_net().eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "net.pt")
            save_net(net, path)
            loaded, meta = load_net(path, "cpu")
        x = torch.randn(2, NUM_PLANES, 5, 5)
        with torch.no_grad():
            a = net(x)
            b = loaded(x)
        for ta, tb in zip(a, b):
            self.assertTrue(torch.allclose(ta, tb, atol=1e-6))
        self.assertEqual(meta["board_size"], 5)


class TestMCTS(unittest.TestCase):
    def test_search_visits_and_legality(self):
        net = small_net().eval()
        cfg = small_cfg(sims=24)
        mcts = MCTS(net, cfg.mcts, "cpu")
        board = Board(5, komi=4.5)
        root = Node(1.0)
        mcts.search_batch([board], [root], sims=24, add_noise=True, rng=np.random.default_rng(0))
        self.assertEqual(root.n, 24)
        self.assertEqual(sum(child.n for child in root.children.values()), 24)
        self.assertEqual(board.move_count, 0)  # search must restore the board
        for move in root.children:
            if move >= 0:
                self.assertTrue(board.is_legal(move))
        priors = sum(child.prior for child in root.children.values())
        self.assertAlmostEqual(priors, 1.0, places=5)

    def test_best_action_does_not_mutate_board(self):
        net = small_net().eval()
        cfg = small_cfg(sims=12)
        mcts = MCTS(net, cfg.mcts, "cpu")
        board = Board(5, komi=4.5)
        move = mcts.best_action(board, sims=12)
        self.assertEqual(board.move_count, 0)
        self.assertTrue(move == -1 or board.is_legal(move))


class TestSelfPlayAndReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = small_cfg(sims=6)
        cls.net = small_net().eval()
        cls.engine = SelfPlayEngine(cls.net, cls.cfg, device="cpu", seed=0, amp=False)
        cls.records = cls.engine.generate(2, slots=2)

    def test_records_are_consistent(self):
        self.assertEqual(len(self.records), 2)
        for rec in self.records:
            self.assertGreater(len(rec.z), 0)
            self.assertEqual(rec.states.dtype, np.uint8)
            self.assertEqual(rec.policies.dtype, np.float16)
            self.assertAlmostEqual(float(rec.policies[0].sum()), 1.0, places=3)
            self.assertTrue(set(np.unique(rec.z)).issubset({-1.0, 1.0}))
            self.assertIn(rec.result, (-1, 1))

    def test_replay_sample(self):
        buf = ReplayBuffer(64, 5, NUM_PLANES, "cpu")
        added = buf.add(self.records)
        self.assertEqual(added, sum(len(r.z) for r in self.records))
        states, policies, z = buf.sample(8)
        self.assertEqual(tuple(states.shape), (8, NUM_PLANES, 5, 5))
        self.assertEqual(tuple(policies.shape), (8, 26))
        self.assertEqual(tuple(z.shape), (8,))
        self.assertTrue(torch.all(z.abs() == 1))

    def test_augment_preserves_distribution(self):
        states = torch.rand(4, NUM_PLANES, 5, 5)
        policies = torch.full((4, 26), 1.0 / 26)
        aug_s, aug_p = augment_torch(states, policies, 5, np.random.default_rng(0))
        self.assertTrue(torch.allclose(aug_p.sum(-1), torch.ones(4), atol=1e-5))
        self.assertTrue(torch.allclose(aug_s.sum((-2, -1)), states.sum((-2, -1)), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
