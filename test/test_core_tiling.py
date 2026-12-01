# -*- coding: utf-8 -*-
"""core.should_tile / estimate_solve_mb 的单元测试（不需要 QGIS）。"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import topo2raster_core as core  # noqa: E402


class TestTiling(unittest.TestCase):
    def test_no_memory_info_uses_base(self):
        tile, thr, _ = core.should_tile(core.TILE_TRIGGER + 1, None)
        self.assertTrue(tile)
        self.assertEqual(thr, core.TILE_TRIGGER)
        tile, _, _ = core.should_tile(core.TILE_TRIGGER - 1, None)
        self.assertFalse(tile)

    def test_big_machine_keeps_base(self):
        # 内存宽裕时阈值不放大，仍是 8 万
        for gb in (8, 32):
            _, thr, _ = core.should_tile(1000, gb * 1024)
            self.assertEqual(thr, core.TILE_TRIGGER)
        self.assertFalse(core.should_tile(79_999, 32 * 1024)[0])
        self.assertTrue(core.should_tile(80_001, 32 * 1024)[0])

    def test_small_machine_tiles_earlier(self):
        _, thr_1g, _ = core.should_tile(1000, 1024)
        self.assertLess(thr_1g, core.TILE_TRIGGER)
        self.assertGreaterEqual(thr_1g, core.TILE_TRIGGER_MIN)
        # 6 万节点：8 GB 机器整体解，1 GB 机器分块
        self.assertFalse(core.should_tile(60_000, 8 * 1024)[0])
        self.assertTrue(core.should_tile(60_000, 1024)[0])

    def test_threshold_floor(self):
        # 内存极小也不会把阈值压到 TILE_TRIGGER_MIN 以下
        _, thr, _ = core.should_tile(1000, 8)
        self.assertEqual(thr, core.TILE_TRIGGER_MIN)

    def test_estimate_monotonic(self):
        a = core.estimate_solve_mb(10_000)
        b = core.estimate_solve_mb(40_000)
        c = core.estimate_solve_mb(160_000)
        self.assertLess(a, b)
        self.assertLess(b, c)
        # n^1.5 缩放：节点 ×4 → 内存 ×8
        self.assertAlmostEqual(b / a, 8.0, places=2)

    def test_reason_text(self):
        _, _, why = core.should_tile(core.TILE_TRIGGER + 1, 8 * 1024)
        self.assertIn('基准阈值', why)
        _, _, why2 = core.should_tile(60_000, 512)
        self.assertIn('临时降到', why2)

    def test_available_memory(self):
        mb = core.available_memory_mb()
        self.assertTrue(mb is None or mb > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
