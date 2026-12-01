# -*- coding: utf-8 -*-
"""core.mask_from_rings 的单元测试（不依赖 QGIS，直接跑 python test_core_mask.py）。"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import topo2raster_core as core  # noqa: E402


def square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


class TestMask(unittest.TestCase):
    def setUp(self):
        # 20 m 像元、20×20 的格网：x 0..380，y 0..380（节点在像元中心 10,30,…）
        self.g = core.build_grid(0, 0, 360, 360, 20.0, margin=0)

    def test_square_area(self):
        m = core.mask_from_rings(self.g, [[square(50, 50, 300, 300)]])
        n, area = core.mask_area(m, self.g.cell)
        # 节点中心落在 (50,300) 开区间内的个数：x=70..290 共 12 个，y 同
        self.assertEqual(n, 12 * 12)
        self.assertAlmostEqual(area, n * 400 / 1e6, places=12)

    def test_hole(self):
        outer = square(50, 50, 300, 300)
        inner = square(150, 150, 200, 200)          # 洞跨 50 m，含 3×3 个像元中心
        m1 = core.mask_from_rings(self.g, [[outer]])
        m2 = core.mask_from_rings(self.g, [[outer, inner]])
        n1, _ = core.mask_area(m1, self.g.cell)
        n2, _ = core.mask_area(m2, self.g.cell)
        # 中心在 150/170/190 的三行三列都算在洞内（含正好压在洞边上的那圈）
        self.assertEqual(n1 - n2, 9)
        j = int(np.rint((self.g.y_top - 170) / 20))
        i = int(np.rint((170 - self.g.x_left) / 20))
        self.assertFalse(m2[j, i])

    def test_multipolygon_union(self):
        a = square(0, 0, 100, 100)
        b = square(100, 100, 300, 300)              # 只在一点相接
        m = core.mask_from_rings(self.g, [[a], [b]])
        n, _ = core.mask_area(m, self.g.cell)
        na, _ = core.mask_area(core.mask_from_rings(self.g, [[a]]), self.g.cell)
        nb, _ = core.mask_area(core.mask_from_rings(self.g, [[b]]), self.g.cell)
        self.assertEqual(n, na + nb)

    def test_concave_and_outside(self):
        # L 形：应比外接矩形少掉右下角
        L = np.array([[0, 0], [200, 0], [200, 80], [80, 80], [80, 200], [0, 200]], float)
        m = core.mask_from_rings(self.g, [[L]])
        n, _ = core.mask_area(m, self.g.cell)
        box = core.mask_area(core.mask_from_rings(self.g, [[square(0, 0, 200, 200)]]),
                             self.g.cell)[0]
        self.assertLess(n, box)

    def test_points_outside(self):
        m = core.mask_from_rings(self.g, [[square(50, 50, 300, 300)]])
        px = np.array([100.0, 400.0, 10.0])
        py = np.array([100.0, 100.0, 100.0])
        out = core.points_outside(m, self.g, px, py)
        self.assertEqual(sorted(out.tolist()), [1, 2])

    def test_bbox_all_outside(self):
        m = core.mask_from_rings(self.g, [[square(1000, 1000, 1200, 1200)]])
        self.assertEqual(int(m.sum()), 0)

    def test_prefilter_edges(self):
        # 环完全包住格网：应全部为真，且不能因外包框裁剪漏掉边缘行列
        m = core.mask_from_rings(self.g, [[square(-100, -100, 500, 500)]])
        self.assertTrue(m.all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
