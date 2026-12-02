# -*- coding: utf-8 -*-
"""core.spatial_folds / cross_validate 的单元测试（不需要 QGIS）。

测试面是一个解析的平滑曲面（斜面 + 高斯山丘 + 缓波）加已知噪声，
所以"留出点误差应该是多少"有明确的量级可以对照：好歹要远小于高程标准差，
又不可能小于观测噪声本身。
"""
import os
import sys
import unittest

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import topo2raster_core as core  # noqa: E402

NOISE = 0.5


def _surface(x, y):
    """平滑测试面：高程约 90~130 m，起伏以几百米为尺度。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return (100.0 + 0.01 * x - 0.005 * y
            + 20.0 * np.exp(-((x - 1800.0) ** 2 + (y - 1200.0) ** 2)
                            / (2 * 700.0 ** 2))
            + 6.0 * np.sin(x / 450.0) * np.cos(y / 380.0))


def _rough_surface(x, y):
    """在平滑面上叠加短波起伏：波长约 560 m、振幅 3 m，点距 90 m 下勉强可分辨。"""
    return _surface(x, y) + 3.0 * np.sin(np.asarray(x, float) / 90.0) * np.cos(
        np.asarray(y, float) / 110.0)


def _points(n=300, seed=0, noise=NOISE, fn=_surface):
    rng = np.random.default_rng(seed)
    px = rng.uniform(0.0, 3600.0, n)
    py = rng.uniform(0.0, 2400.0, n)
    pz = fn(px, py) + rng.normal(0.0, noise, n)
    return px, py, pz


def _grid(cell=60.0):
    return core.build_grid(0.0, 0.0, 3600.0, 2400.0, cell, 60.0)


def _true_rmse(px, py, pz, lam, fn=_surface, cell=60.0):
    """用全部点在整张格网上求解，与解析真面比对（README 的"对真值 RMSE"）。"""
    g = _grid(cell)
    X, Y = g.node_xy()
    zt = fn(X, Y).ravel()
    z = core.solve_variational(g, core.points_to_constraints(g, px, py, pz), lam=lam)
    return float(np.sqrt(np.mean((z - zt) ** 2)))


BOUNDS = (0.0, 0.0, 3600.0, 2400.0)


class TestSpatialFolds(unittest.TestCase):
    def test_balanced_and_deterministic(self):
        px, py, _ = _points()
        a, k, _ = core.spatial_folds(px, py, 5)
        b, _, _ = core.spatial_folds(px, py, 5)
        self.assertEqual(k, 5)
        self.assertTrue(np.array_equal(a, b), '分折必须可复现（无随机数）')
        sizes = np.bincount(a, minlength=5)
        self.assertTrue(np.all(np.abs(sizes - 60) <= 12), sizes)

    def test_points_in_same_block_share_fold(self):
        px = np.array([0.0, 1.0, 2.0, 1000.0, 1001.0,
                       2000.0, 2001.0, 2002.0, 3000.0, 3001.0])
        py = np.zeros(px.size)
        folds, k, block = core.spatial_folds(px, py, 5, block=500.0)
        self.assertEqual(block, 500.0)
        for group in (folds[:3], folds[3:5], folds[5:8], folds[8:]):
            self.assertEqual(len(set(group.tolist())), 1, group)
        # 只有 4 个块：折数跟着降到 4，而不是留空折
        self.assertEqual(k, 4)
        self.assertEqual(sorted(set(folds.tolist())), [0, 1, 2, 3])

    def test_single_block_returns_none(self):
        px = np.arange(10.0)
        self.assertIsNone(core.spatial_folds(px, px, 5, block=1e6))
        self.assertIsNone(core.spatial_folds([0.0], [0.0], 5))

    def test_auto_block_is_two_times_spacing(self):
        # 规则格网点，间距 100 → 自动块边长 200
        g = np.arange(0.0, 1000.0, 100.0)
        px, py = np.meshgrid(g, g)
        _, _, block = core.spatial_folds(px.ravel(), py.ravel(), 5)
        self.assertAlmostEqual(block, 200.0, places=6)

    def test_k_floor_is_two(self):
        px, py, _ = _points()
        _, k, _ = core.spatial_folds(px, py, 1)
        self.assertEqual(k, 2)


def _contour(level=125.0, n=120, cx=1800.0, cy=1200.0, r_max=2000.0):
    """从测试面上提取一条闭合等高线（山丘周围 level=125 m 的那圈）。

    自山丘中心沿 n 个方向找第一个 level 交点（先粗扫定位括号，再二分），
    点按角度排序，连起来就是一条真实等高线。
    """
    pts = []
    for th in np.linspace(0.0, 2.0 * np.pi, n, endpoint=False):
        ux, uy = np.cos(th), np.sin(th)
        rs = np.linspace(0.0, r_max, 201)
        f = _surface(cx + rs * ux, cy + rs * uy) - level
        hit = np.flatnonzero((f[:-1] > 0) & (f[1:] <= 0))
        if hit.size == 0:
            continue
        a, b = rs[hit[0]], rs[hit[0] + 1]
        for _ in range(60):
            m = 0.5 * (a + b)
            if _surface(cx + m * ux, cy + m * uy) > level:
                a = m
            else:
                b = m
        r = 0.5 * (a + b)
        pts.append((cx + r * ux, cy + r * uy))
    return np.array(pts)


class TestCrossValidate(unittest.TestCase):
    def setUp(self):
        self.px, self.py, self.pz = _points()
        self.g = _grid()

    def test_skips_when_too_few_points(self):
        info = core.cross_validate(self.g, self.px[:5], self.py[:5], self.pz[:5])
        self.assertEqual(info['status'], 'skipped')
        self.assertIn('少于', info['reason'])

    def test_skips_when_single_block(self):
        info = core.cross_validate(self.g, self.px, self.py, self.pz, block=1e6)
        self.assertEqual(info['status'], 'skipped')
        self.assertIn('空间块', info['reason'])

    def test_accuracy_on_smooth_surface(self):
        info = core.cross_validate(self.g, self.px, self.py, self.pz, lam=2.0e4)
        self.assertEqual(info['status'], 'ok')
        # 噪声 σ=0.5：留出误差应在噪声量级，远小于高程标准差（约 7 m）
        self.assertLess(info['rmse'], 1.5)
        self.assertGreater(info['skill'], 0.95)
        self.assertLess(abs(info['bias']), 0.3)
        # 训练残差应小于留出误差：曲面贴着测点走，泛化必然差一些
        self.assertLess(info['rms_in'], info['rmse'])
        self.assertEqual(info['observed'].size, 300)
        self.assertEqual(sum(info['n_test']), 300)
        self.assertFalse(info['thinned'])

    def test_metrics_match_point_details(self):
        info = core.cross_validate(self.g, self.px, self.py, self.pz, lam=2.0e4)
        e = info['predicted'] - info['observed']
        self.assertAlmostEqual(info['rmse'], float(np.sqrt(np.mean(e ** 2))), places=12)
        self.assertAlmostEqual(info['mae'], float(np.mean(np.abs(e))), places=12)
        self.assertAlmostEqual(info['bias'], float(np.mean(e)), places=12)
        self.assertAlmostEqual(info['max_abs'], float(np.max(np.abs(e))), places=12)
        self.assertEqual(info['fold_ids'], [0, 1, 2, 3, 4])
        for f, r in zip(info['fold_ids'], info['fold_rmse']):
            ef = e[info['fold'] == f]
            self.assertEqual(ef.size, info['n_test'][f])
            self.assertAlmostEqual(r, float(np.sqrt(np.mean(ef ** 2))), places=12)
        self.assertTrue(np.all(info['nn_dist'] > 0))
        self.assertAlmostEqual(info['nn_med'], float(np.median(info['nn_dist'])))
        # 误差 = 预测 − 观测（bias 为正表示整体偏高）
        self.assertAlmostEqual(float(info['predicted'][0] - info['observed'][0]),
                               float(e[0]))

    def test_fixed_lambda_used_in_every_fold(self):
        info = core.cross_validate(self.g, self.px, self.py, self.pz, lam=1.5e5)
        self.assertEqual(info['lam_folds'], [1.5e5] * 5)

    def test_recalibrate_uses_training_points_only(self):
        info = core.cross_validate(self.g, self.px, self.py, self.pz,
                                   lam=0.0, recalibrate=True)
        self.assertEqual(info['status'], 'ok')
        self.assertEqual(len(info['lam_folds']), 5)
        self.assertTrue(all(v > 0 for v in info['lam_folds']))
        self.assertLess(info['rmse'], 1.5)

    def test_spatial_blocks_harder_than_random_on_clusters(self):
        # 三个相距 1.5 km 的簇。块很小（≈随机留出）时，留出点旁边几十米就有
        # 训练点，误差很小；整簇留出时等于外推，误差必须明显更大。
        rng = np.random.default_rng(1)
        centers = [(300.0, 300.0), (1800.0, 1200.0), (3300.0, 2100.0)]
        cx = np.concatenate([rng.normal(c[0], 60.0, 40) for c in centers])
        cy = np.concatenate([rng.normal(c[1], 60.0, 40) for c in centers])
        cz = _surface(cx, cy) + rng.normal(0.0, 0.3, cx.size)
        small = core.cross_validate(self.g, cx, cy, cz, lam=2.0e4, block=1.0)
        large = core.cross_validate(self.g, cx, cy, cz, lam=2.0e4, block=1500.0)
        self.assertEqual(small['k'], 5)
        self.assertEqual(large['k'], 3)
        self.assertLess(small['nn_med'], 100.0)
        self.assertGreater(large['nn_med'], 500.0)
        self.assertGreater(large['rmse'], 5.0 * small['rmse'])
        self.assertLess(large['skill'], 0.5)

    def test_large_grid_is_thinned(self):
        g_big = _grid(cell=10.0)              # 9 万多节点
        self.assertGreater(g_big.n, core.CV_GRID_NODES)
        info = core.cross_validate(g_big, self.px, self.py, self.pz,
                                   lam=2.0e4, n_max_nodes=3000)
        self.assertTrue(info['thinned'])
        self.assertLessEqual(info['n_nodes'], 3300)
        self.assertGreater(info['cell'], g_big.cell)
        # 抽稀后误差仍在噪声量级
        self.assertLess(info['rmse'], 1.5)
        # 默认预算下不会超过 2 万节点
        info2 = core.cross_validate(g_big, self.px, self.py, self.pz, lam=2.0e4)
        self.assertTrue(info2['thinned'])
        self.assertLessEqual(info2['n_nodes'], core.CV_GRID_NODES * 1.1)

    def test_default_grid_is_used_asis(self):
        info = core.cross_validate(self.g, self.px, self.py, self.pz, lam=2.0e4)
        self.assertEqual(info['n_nodes'], self.g.n)
        self.assertEqual(info['cell'], self.g.cell)

    def test_contours_are_kept_in_every_fold(self):
        # 真实等高线（取自同一测试面）在每折都保留：不报错，也不拉坏曲面
        line = _contour()
        # 东侧底面斜坡本身已高于 125 m，等高线在那边不存在，所以不是全部方向都有交点
        self.assertGreaterEqual(line.shape[0], 100, '等高线交点太少')
        self.assertTrue(np.allclose(_surface(line[:, 0], line[:, 1]), 125.0,
                                    atol=1e-6), '等高线应严格落在 125 m 上')
        info = core.cross_validate(self.g, self.px, self.py, self.pz, lam=2.0e4,
                                   contours=([line], np.array([125.0]), 0.5))
        self.assertEqual(info['status'], 'ok')
        self.assertEqual(info['observed'].size, 300)
        self.assertLess(info['rmse'], 2.0)

    def test_wrong_contour_shows_up_as_larger_error(self):
        # 高程写错 15 m 的等高线会把留出误差拉大——交叉验证能暴露这类脏数据
        line = _contour()
        good = core.cross_validate(self.g, self.px, self.py, self.pz, lam=2.0e4,
                                   contours=([line], np.array([125.0]), 0.5))
        bad = core.cross_validate(self.g, self.px, self.py, self.pz, lam=2.0e4,
                                  contours=([line], np.array([140.0]), 0.5))
        self.assertGreater(bad['rmse'], good['rmse'] * 1.2,
                           (good['rmse'], bad['rmse']))

    def test_progress_and_cancel(self):
        seen = []
        core.cross_validate(self.g, self.px, self.py, self.pz, lam=2.0e4,
                            progress=seen.append)
        self.assertEqual(len(seen), 5)
        self.assertAlmostEqual(seen[-1], 1.0)
        with self.assertRaises(RuntimeError):
            core.cross_validate(self.g, self.px, self.py, self.pz, lam=2.0e4,
                                cancel=lambda: True)


class TestMinimizeLogGolden(unittest.TestCase):
    """_minimize_log_golden 是纯函数，用解析函数验证它找得到极小值。"""

    def test_parabola_in_log_space(self):
        def f(x):
            return (np.log10(x) - 3.3) ** 2 + 1.0
        lam, val, status, evals = core._minimize_log_golden(f, 5.0, 5e7)
        self.assertEqual(status, 'ok')
        self.assertAlmostEqual(lam, 10 ** 3.3, delta=0.06 * 10 ** 3.3)   # ±6%
        self.assertAlmostEqual(val, 1.0, places=3)
        self.assertEqual(len(evals), core.CV_LAM_COARSE + 2 + core.CV_LAM_REFINE)

    def test_asymmetric_valley(self):
        # e^(t-2) + 10·e^-(t-2) 的极小在 t = 2 + ½·ln10，两侧不对称
        def f(x):
            t = np.log10(x) - 2
            return float(np.exp(t) + 10 * np.exp(-t))
        lam, val, status, _ = core._minimize_log_golden(f, 5.0, 5e7)
        self.assertEqual(status, 'ok')
        t_star = 2 + 0.5 * np.log(10.0)
        self.assertAlmostEqual(np.log10(lam), t_star, delta=0.2)
        # 极小值附近两侧不对称：找到的点至少要比偏半个 decade 的点好
        self.assertLessEqual(val, f(10 ** (t_star + 0.5)) + 1e-9)

    def test_boundary_minima_are_not_refined(self):
        lo, hi = core.AUTO_LAM_RANGE
        lam, _, status, evals = core._minimize_log_golden(np.log10, lo, hi)
        self.assertEqual((status, lam, len(evals)), ('低', lo, core.CV_LAM_COARSE))
        lam, _, status, evals = core._minimize_log_golden(
            lambda x: -np.log10(x), lo, hi)
        self.assertEqual((status, lam, len(evals)), ('高', hi, core.CV_LAM_COARSE))

    def test_eval_count_is_bounded(self):
        calls = []

        def f(x):
            calls.append(x)
            return (np.log10(x) - 5) ** 2
        core._minimize_log_golden(f, 5.0, 5e7)
        self.assertLessEqual(len(calls), core.CV_LAM_COARSE + 2 + core.CV_LAM_REFINE)
        self.assertEqual(len(calls), len(set(calls)), '同一个 λ 不该评估两次')

    def test_result_is_the_best_evaluated_point(self):
        def f(x):
            return float(np.sin(np.log10(x) * 7.0) + 0.3 * np.log10(x))
        lam, val, _, evals = core._minimize_log_golden(f, 5.0, 5e7)
        self.assertAlmostEqual(val, min(v for _, v in evals), places=12)
        self.assertIn(lam, [x for x, _ in evals])


class TestSelectLambdaCv(unittest.TestCase):
    """用交叉验证选 λ：结构、回退、以及与解析真面的对拍。"""

    def test_smooth_surface_picks_larger_lambda_than_residual_criterion(self):
        px, py, pz = _points()
        lam_h, _ = core.auto_lambda(BOUNDS, 60.0, px, py, pz, margin=100.0)
        lam, info = core.select_lambda_cv(BOUNDS, 60.0, px, py, pz,
                                          extra_lams=[lam_h])
        self.assertEqual(info['status'], 'ok')
        # 光滑面 + 噪声：残差判据贴测点太紧，交叉验证会选大一个量级以上
        self.assertGreater(lam, 3.0 * lam_h)
        self.assertTrue(1e5 < lam < 2e7, lam)
        # 结构：先 8 个点粗扫（每 decade 一个），再黄金分割细化
        self.assertEqual(len(info['path']), core.CV_LAM_COARSE + 2 + core.CV_LAM_REFINE)
        coarse = [x for x, _ in info['path'][:core.CV_LAM_COARSE]]
        self.assertAlmostEqual(coarse[0], core.AUTO_LAM_RANGE[0])
        self.assertAlmostEqual(coarse[-1], core.AUTO_LAM_RANGE[1], delta=0.5e7)
        np.testing.assert_allclose(np.diff(np.log10(coarse)), 1.0, atol=1e-6)
        self.assertEqual(info['n_evals'], len(info['path']))
        self.assertEqual(info['k'], 5)
        # 选 λ 的块边长 = 1 倍点距（不是报告用的 2 倍）
        D, _ = core.data_spacing_scale(px, py, pz)
        self.assertAlmostEqual(info['block'], D, delta=0.01 * D)
        # 选出的 λ 确实是评估过的点里留出误差最小的
        self.assertAlmostEqual(info['rmse'], min(v for _, v in info['path']), places=12)
        self.assertEqual(len(info['extra']), 1)
        self.assertEqual(info['extra'][0][0], lam_h)

    def test_deterministic(self):
        px, py, pz = _points()
        a = core.select_lambda_cv(BOUNDS, 60.0, px, py, pz, k=3, n_max_cal=1000)
        b = core.select_lambda_cv(BOUNDS, 60.0, px, py, pz, k=3, n_max_cal=1000)
        self.assertEqual(a[0], b[0])
        self.assertEqual(a[1]['path'], b[1]['path'])

    def test_beats_residual_criterion_against_truth_on_smooth_surface(self):
        # 对整张图的对真值 RMSE：交叉验证选的 λ 明显更准，噪声越大差距越大
        for noise, gain in ((0.5, 0.05), (2.0, 0.30)):
            px, py, pz = _points(noise=noise)
            lam_h, _ = core.auto_lambda(BOUNDS, 60.0, px, py, pz, margin=100.0)
            lam_c, _ = core.select_lambda_cv(BOUNDS, 60.0, px, py, pz)
            r_h = _true_rmse(px, py, pz, lam_h)
            r_c = _true_rmse(px, py, pz, lam_c)
            self.assertLess(r_c, r_h * (1.0 - gain), (noise, r_h, r_c))

    def test_not_worse_than_residual_criterion_on_rough_surface(self):
        # 粗糙面：两者持平（最差差 0.3%），交叉验证不能像 2 倍点距那样过平滑
        for seed in (0, 1, 2):
            px, py, pz = _points(seed=seed, fn=_rough_surface)
            lam_h, _ = core.auto_lambda(BOUNDS, 60.0, px, py, pz, margin=100.0)
            lam_c, _ = core.select_lambda_cv(BOUNDS, 60.0, px, py, pz, n_max_cal=1500)
            r_h = _true_rmse(px, py, pz, lam_h, fn=_rough_surface)
            r_c = _true_rmse(px, py, pz, lam_c, fn=_rough_surface)
            self.assertLessEqual(r_c, r_h * 1.01, (seed, r_h, r_c))

    def test_very_accurate_points_on_rough_terrain_pull_lambda_down(self):
        # 点很准、地形很陡：几乎不需要平滑。交叉验证会往小 λ 走（可能触及下界）
        px, py, pz = _points(fn=_rough_surface, noise=0.1)
        lam_h, _ = core.auto_lambda(BOUNDS, 60.0, px, py, pz, margin=100.0)
        lam_c, info = core.select_lambda_cv(BOUNDS, 60.0, px, py, pz)
        self.assertLess(lam_c, 0.05 * lam_h)
        self.assertIn(info['status'], ('ok', '低'))
        self.assertLessEqual(_true_rmse(px, py, pz, lam_c, fn=_rough_surface),
                             _true_rmse(px, py, pz, lam_h, fn=_rough_surface))

    def test_progress_and_cancel(self):
        px, py, pz = _points()
        seen = []
        core.select_lambda_cv(BOUNDS, 60.0, px, py, pz, k=3, n_max_cal=1000,
                              progress=seen.append)
        self.assertAlmostEqual(seen[-1], 1.0)
        self.assertTrue(all(b >= a for a, b in zip(seen, seen[1:])), '进度应单调')
        with self.assertRaises(RuntimeError):
            core.select_lambda_cv(BOUNDS, 60.0, px, py, pz, k=3, n_max_cal=1000,
                                  cancel=lambda: True)

    def test_with_contours(self):
        px, py, pz = _points()
        line = _contour()
        lam, info = core.select_lambda_cv(BOUNDS, 60.0, px, py, pz, k=3, n_max_cal=1000,
                                          contours=([line], np.array([125.0]), 0.5))
        self.assertEqual(info['status'], 'ok')
        self.assertGreater(lam, 0)

    def test_single_block_cannot_select(self):
        px, py, pz = _points()
        lam, info = core.select_lambda_cv(BOUNDS, 60.0, px, py, pz, block=1e6)
        self.assertIsNone(lam)
        self.assertEqual(info['status'], 'fallback')


class TestResolveLambdaMethod(unittest.TestCase):
    """resolve_lambda 的 method 参数与回退逻辑。"""

    def test_unknown_method_rejected(self):
        px, py, pz = _points()
        with self.assertRaises(ValueError):
            core.resolve_lambda(0.0, BOUNDS, 60.0, px, py, pz, method='bogus')

    def test_manual_lambda_ignores_method(self):
        px, py, pz = _points()
        lam, eff, info = core.resolve_lambda(2.0e5, BOUNDS, 60.0, px, py, pz,
                                             method='cv')
        self.assertEqual(lam, 2.0e5)
        self.assertAlmostEqual(eff, 2.0e5 * (60.0 / core.REF_CELL) ** 2)
        self.assertIsNone(info)

    def test_insufficient_points_uses_default(self):
        px, py, pz = _points(n=5)
        lam, _, info = core.resolve_lambda(0.0, BOUNDS, 60.0, px, py, pz, method='cv')
        self.assertEqual(lam, core.DEFAULT_LAMBDA)
        self.assertEqual(info['status'], 'insufficient')
        self.assertEqual(info['selected_by'], 'default')

    def test_cv_method_marks_selection(self):
        px, py, pz = _points()
        lam, eff, info = core.resolve_lambda(0.0, BOUNDS, 60.0, px, py, pz,
                                             method='cv', n_max_cal=1000)
        self.assertEqual((info['method'], info['selected_by'], info['status']),
                         ('cv', 'cv', 'ok'))
        self.assertAlmostEqual(eff, lam * (60.0 / core.REF_CELL) ** 2)
        lam_r, _, info_r = core.resolve_lambda(0.0, BOUNDS, 60.0, px, py, pz)
        self.assertEqual((info_r['method'], info_r['selected_by']),
                         ('residual', 'residual'))
        self.assertNotIn('fallback_reason', info_r)

    def test_falls_back_to_residual_criterion_when_single_block(self):
        px, py, pz = _points()
        lam_h, _ = core.auto_lambda(BOUNDS, 60.0, px, py, pz, margin=100.0)
        lam, _, info = core.resolve_lambda(0.0, BOUNDS, 60.0, px, py, pz,
                                           method='cv', block=1e6)
        self.assertEqual(lam, lam_h)
        self.assertEqual(info['selected_by'], 'residual')
        self.assertIn('空间块', info['fallback_reason'])
        # 手工给了大块：交叉验证没得分折，但残差判据的结果原样可用
        self.assertEqual(info['status'], 'ok')

    def test_falls_back_when_selection_raises(self):
        from unittest import mock
        px, py, pz = _points()
        lam_h, _ = core.auto_lambda(BOUNDS, 60.0, px, py, pz, margin=100.0)
        with mock.patch.object(core, 'select_lambda_cv',
                               side_effect=MemoryError('模拟内存不足')):
            lam, _, info = core.resolve_lambda(0.0, BOUNDS, 60.0, px, py, pz,
                                               method='cv')
        self.assertEqual(lam, lam_h)
        self.assertEqual(info['selected_by'], 'residual')
        self.assertIn('模拟内存不足', info['fallback_reason'])
        self.assertIn('MemoryError', info['fallback_reason'])

    def test_cancellation_propagates(self):
        from unittest import mock
        px, py, pz = _points()
        with mock.patch.object(core, 'select_lambda_cv',
                               side_effect=RuntimeError('用户取消。')):
            with self.assertRaises(RuntimeError):
                core.resolve_lambda(0.0, BOUNDS, 60.0, px, py, pz, method='cv',
                                    cancel=lambda: True)


class TestNestedSelection(unittest.TestCase):
    def test_report_with_nested_cv_selection(self):
        # λ 由交叉验证选出时，报告的每折内部要用训练点重新选（嵌套）
        px, py, pz = _points()
        g = _grid(cell=120.0)                     # 小格网让嵌套快一些
        info = core.cross_validate(g, px, py, pz, lam=0.0, recalibrate=True,
                                   lambda_method='cv', k=3)
        self.assertEqual(info['status'], 'ok')
        self.assertEqual(info['lambda_method'], 'cv')
        self.assertEqual(len(info['lam_folds']), 3)
        self.assertTrue(all(v > 0 for v in info['lam_folds']))
        self.assertTrue(np.isfinite(info['rmse']) and info['rmse'] > 0)
        # 对照：残差判据的嵌套标定也能跑
        info2 = core.cross_validate(g, px, py, pz, lam=0.0, recalibrate=True, k=3)
        self.assertEqual(info2['lambda_method'], 'residual')
        self.assertEqual(info2['status'], 'ok')


if __name__ == "__main__":
    unittest.main(verbosity=2)
