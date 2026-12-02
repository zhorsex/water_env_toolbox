# -*- coding: utf-8 -*-
"""core.detail_lambda 的单元测试（不需要 QGIS）。

规则很简单，但有两个边界必须锁住：λ 不能被系数压到搜索下限以下（方程组
会病态、点稀处振荡），系数 ≥1 时不能悄悄给出"更强的平滑"。
"""
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import topo2raster_core as core  # noqa: E402


class TestDetailLambda(unittest.TestCase):
    def test_scales_main_lambda(self):
        self.assertAlmostEqual(core.detail_lambda(2.0e5, 0.1), 2.0e4)
        self.assertAlmostEqual(core.detail_lambda(2.0e5, 0.05), 1.0e4)
        self.assertAlmostEqual(core.detail_lambda(1.0e4, 0.3), 3.0e3)

    def test_never_below_search_floor(self):
        floor = core.AUTO_LAM_RANGE[0]
        self.assertEqual(core.detail_lambda(10.0, 0.1), floor)
        self.assertEqual(core.detail_lambda(5.0, 0.01), floor)
        self.assertEqual(core.detail_lambda(floor, 1.0), floor)

    def test_factor_one_returns_main(self):
        self.assertEqual(core.detail_lambda(2.0e5, 1.0), 2.0e5)

    def test_rejects_nonpositive_factor(self):
        for bad in (0.0, -0.1):
            with self.assertRaises(ValueError):
                core.detail_lambda(2.0e5, bad)


if __name__ == '__main__':
    unittest.main()
