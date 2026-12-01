# -*- coding: utf-8 -*-
"""core.auto_cell / cell_for_nodes 的单元测试（不需要 QGIS）。"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import topo2raster_core as core  # noqa: E402


class TestAutoCell(unittest.TestCase):
    def test_area_rule_matches_doc_example(self):
        # 100 km²、1 万目标像元 → 100 m
        self.assertAlmostEqual(core.cell_for_nodes(100e6, 10_000), 100.0, places=6)
        # 1 km² → 10 m
        self.assertAlmostEqual(core.cell_for_nodes(1e6, 10_000), 10.0, places=6)

    def test_area_rule_used_when_points_sparse(self):
        # 间距 1 km 的 4 个点，区域 16 km²（面积口径 40 m）→ 取 40 m
        px = np.array([0.0, 1000.0, 0.0, 1000.0])
        py = np.array([0.0, 0.0, 1000.0, 1000.0])
        cell = core.auto_cell(px, py, 16e6)
        self.assertAlmostEqual(cell, 40.0, places=6)

    def test_point_density_wins_when_denser(self):
        # 间距 20 m 的密集点，面积口径 100 m → 取 10 m
        g = np.arange(0.0, 200.0, 20.0)
        px, py = np.meshgrid(g, g)
        cell = core.auto_cell(px.ravel(), py.ravel(), 100e6)
        self.assertAlmostEqual(cell, 10.0, places=6)

    def test_single_point_uses_area(self):
        cell = core.auto_cell(np.array([0.0]), np.array([0.0]), 4e6)
        self.assertAlmostEqual(cell, 20.0, places=6)

    def test_budget_cell_never_finer_than_needed(self):
        # 节点预算算出的像元应使节点数不超过预算
        for area in (1e6, 1e8, 1e10):
            c = core.cell_for_nodes(area, 200_000)
            self.assertLessEqual(area / c ** 2, 200_000 * 1.0000001)

    def test_node_count_around_target(self):
        area = 15.55e6
        cell = core.auto_cell(np.array([0.0, 300.0]), np.array([0.0, 300.0]), area)
        n = area / cell ** 2
        self.assertGreater(n, 9_000)
        self.assertLess(n, 11_000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
