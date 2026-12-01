# -*- coding: utf-8 -*-
"""等高线约束的权重归一测试：按长度计权，与加密步长无关（不需要 QGIS）。"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import topo2raster_core as core  # noqa: E402


class TestContourWeights(unittest.TestCase):
    def setUp(self):
        self.g = core.build_grid(0, 0, 600, 600, 20.0, margin=0)
        self.line = np.array([[100.0, 100.0], [500.0, 500.0]])   # 长 ≈ 566 m
        self.z = np.array([300.0])

    def total_w2(self, **kw):
        c = core.contours_to_constraints(self.g, [self.line], self.z,
                                         weight=0.5, **kw)
        return float((c.weights ** 2).sum()), c.m

    def test_density_invariant_total_weight(self):
        base, n_base = self.total_w2(densify=10.0)
        for step in (5.0, 2.5, 1.0):
            tot, n = self.total_w2(densify=step)
            self.assertGreater(n, n_base)                  # 样本确实变多了
            self.assertAlmostEqual(tot / base, 1.0, places=9)

    def test_total_weight_proportional_to_length(self):
        short = np.array([[100.0, 100.0], [200.0, 100.0]])  # 100 m
        c_short = core.contours_to_constraints(self.g, [short], [300.0], weight=0.5)
        c_long, _ = self.total_w2()
        ratio = (c_short.weights ** 2).sum() / c_long
        # 100 m / 566 m ≈ 0.177
        self.assertAlmostEqual(ratio, 100.0 / np.hypot(400, 400), places=2)

    def test_weight_scales_with_user_weight(self):
        c1 = core.contours_to_constraints(self.g, [self.line], self.z, weight=0.5)
        c2 = core.contours_to_constraints(self.g, [self.line], self.z, weight=1.0)
        # 总权重 ∝ weight²
        self.assertAlmostEqual(float((c2.weights ** 2).sum() / (c1.weights ** 2).sum()),
                               4.0, places=9)

    def test_zero_length_skipped(self):
        dup = np.array([[100.0, 100.0], [100.0, 100.0]])
        c = core.contours_to_constraints(self.g, [dup], [300.0])
        self.assertEqual(c.m, 0)

    def test_observations_carry_elevation(self):
        c = core.contours_to_constraints(self.g, [self.line], [123.4], weight=0.5)
        self.assertTrue(np.allclose(c.obs, 123.4))
        self.assertTrue(np.allclose(c.xs, np.linspace(100, 500, c.m)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
