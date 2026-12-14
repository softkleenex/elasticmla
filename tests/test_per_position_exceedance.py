import importlib.util
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code"))
from elastic_mla import ContextualElasticMLAGPT, MLAGPT  # noqa: E402

SPEC = importlib.util.spec_from_file_location(
    "per_position_exceedance", ROOT / "experiments" / "analyze_per_position_exceedance.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class MetricTests(unittest.TestCase):
    def test_exceedance_is_a_strict_per_sequence_share(self):
        delta = np.array([[0.0, 0.10, 0.11, 0.2], [0.06, 0.0, 0.0, 0.0]])
        np.testing.assert_allclose(MODULE.exceedance_by_sequence(delta, 0.10), [0.5, 0.0])
        np.testing.assert_allclose(MODULE.exceedance_by_sequence(delta, 0.05), [0.75, 0.25])

    def test_per_sequence_metrics_accepts_draw_averaged_frequencies(self):
        delta = np.zeros((2, 4))
        exceed = {eps: np.full((2, 4), 0.25) for eps in MODULE.EPSILONS}
        metrics = MODULE.per_sequence_metrics(delta, exceed)
        np.testing.assert_allclose(metrics[0.10], [0.25, 0.25])
        np.testing.assert_allclose(metrics["mean"], [0.0, 0.0])

    def test_bootstrap_interval_contains_the_mean_and_is_seeded(self):
        values = np.random.default_rng(0).normal(0.02, 0.01, 24)
        a = MODULE.sequence_bootstrap(values, 2000, 5)
        b = MODULE.sequence_bootstrap(values, 2000, 5)
        self.assertEqual(a, b)
        low, high = a["sequence_bootstrap_95pct_ci"]
        self.assertLess(low, a["value"])
        self.assertLess(a["value"], high)

    def test_paired_difference_is_first_minus_second(self):
        first = {0.05: np.full(24, 0.3), 0.10: np.full(24, 0.2), "mean": np.full(24, 0.05)}
        second = {0.05: np.full(24, 0.1), 0.10: np.full(24, 0.1), "mean": np.full(24, 0.01)}
        out = MODULE.paired_difference(first, second, 1000, 1)
        self.assertAlmostEqual(out["share_above_0.10"]["value"], 0.1)
        self.assertAlmostEqual(out["share_above_0.05"]["value"], 0.2)
        self.assertAlmostEqual(out["mean_loss_change_nats"]["value"], 0.04)


class ReadingTests(unittest.TestCase):
    def test_reading_a_threshold_is_inclusive_at_half_a_percent(self):
        self.assertTrue(MODULE.reading_a(0.005)["triggered"])
        self.assertFalse(MODULE.reading_a(0.0049)["triggered"])

    def test_reading_c_needs_lower_share_and_an_interval_excluding_zero(self):
        self.assertTrue(MODULE.reading_c(0.0, 0.2, [-0.25, -0.15])["extended"])
        self.assertFalse(MODULE.reading_c(0.0, 0.2, [-0.25, 0.01])["extended"])
        self.assertFalse(MODULE.reading_c(0.3, 0.2, [0.05, 0.15])["extended"])


class ArmTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.d_c = 16
        self.base = MLAGPT(vocab_size=50, d_model=32, n_layers=3, n_heads=2,
                           d_head=8, d_rope=4, d_c=self.d_c, max_len=16, dropout=0.0).eval()
        self.orders = [torch.randperm(self.d_c) for _ in range(3)]
        self.model = ContextualElasticMLAGPT(self.base, self.orders, (4, 8, 16)).eval()
        self.idx = torch.randint(0, 50, (1, 12))

    def test_random_placement_matches_the_router_rank_sum_and_bytes(self):
        with torch.no_grad():
            _, caches, ranks, _ = self.model.forward_cached_packed(self.idx)
            router_bytes = self.model.packed_cache_num_bytes(caches)
            for repeat in range(5):
                static = MODULE.exact_byte_random_ranks(ranks, 0, repeat, 91_827)
                self.assertEqual(int(static.sum()), int(ranks.sum()))
                self.assertLessEqual(int(static.max() - static.min()), 1)
                _, caches = self.base.forward_cached_packed(
                    self.idx, ranks=MODULE.downstream_ranks(self.base, static),
                    channel_orders=self.orders)
                self.assertEqual(self.base.packed_cache_num_bytes(caches), router_bytes)

    def test_random_placement_reproduces_the_confirmation_seed_formula(self):
        ranks = torch.tensor([[4, 8, 16, 16, 4]])
        a = MODULE.exact_byte_random_ranks(ranks, 2, 3, 91_827)
        b = MODULE.exact_byte_random_ranks(ranks, 2, 3, 91_827)
        c = MODULE.exact_byte_random_ranks(ranks, 2, 4, 91_827)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(int(c.sum()), int(a.sum()))

    def test_lookup_table_is_frequency_smoothed_towards_the_global_mean(self):
        tokens = np.array([[1, 1, 2, 3]])
        ranks = np.array([[16, 16, 4, 8]])
        scores, global_mean = MODULE.fit_lookup_table(tokens, ranks)
        self.assertAlmostEqual(global_mean, 11.0)
        np.testing.assert_allclose(scores(np.array([1, 2, 99])),
                                   [(32 + 44) / 6, (4 + 44) / 5, 11.0])

    def test_lookup_placement_matches_router_bytes(self):
        with torch.no_grad():
            _, caches, ranks, _ = self.model.forward_cached_packed(self.idx)
            scores, _ = MODULE.fit_lookup_table(self.idx.numpy(), ranks.numpy())
            placed = MODULE.heuristic.match_total(scores(self.idx[0].numpy()), int(ranks.sum()), self.d_c)
            placed = torch.from_numpy(placed).view_as(ranks)
            _, lookup_caches = self.base.forward_cached_packed(
                self.idx, ranks=MODULE.downstream_ranks(self.base, placed), channel_orders=self.orders)
        self.assertEqual(self.base.packed_cache_num_bytes(lookup_caches),
                         self.model.packed_cache_num_bytes(caches))

    def test_full_rank_packed_path_equals_the_dense_reference(self):
        with torch.no_grad():
            dense = self.base(self.idx)[0]
            full = torch.full_like(self.idx, self.d_c)
            packed, _ = self.base.forward_cached_packed(self.idx, ranks=full, channel_orders=self.orders)
        torch.testing.assert_close(packed, dense, atol=1e-4, rtol=1e-4)

    def test_uniform_pca_rank_is_a_projection_in_the_rotated_model(self):
        cc = np.zeros((3, self.d_c, self.d_c))
        for layer in range(3):
            a = np.random.default_rng(layer).normal(size=(self.d_c, self.d_c))
            cc[layer] = a @ a.T
        forward, inverse, _ = MODULE.basis.build_bases(cc, cc, np.ones((3, self.d_c)))
        rotated = MODULE.basis.rotate_model(self.base, forward["pca"], inverse["pca"], torch.device("cpu"))
        deviation, exact = MODULE.basis.check_rotation_is_exact(self.base, rotated, self.idx, 1e-4)
        self.assertTrue(exact, deviation)
        identity = [torch.arange(self.d_c) for _ in range(3)]
        rank = torch.full_like(self.idx, 6)
        with torch.no_grad():
            logits, caches = rotated.forward_cached_packed(
                self.idx, ranks=MODULE.downstream_ranks(rotated, rank), channel_orders=identity)
            _, coord_caches = self.base.forward_cached_packed(
                self.idx, ranks=MODULE.downstream_ranks(self.base, rank), channel_orders=self.orders)
        self.assertEqual(rotated.packed_cache_num_bytes(caches),
                         self.base.packed_cache_num_bytes(coord_caches))
        self.assertTrue(torch.isfinite(logits).all())

    def test_whole_cache_fraction_matches_the_paper(self):
        self.assertAlmostEqual(round(MODULE.whole_cache_fraction(8, 256, 32), 2), 0.56)
        self.assertAlmostEqual(MODULE.whole_cache_fraction(16, 256, 32) - 2 / 576, 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
