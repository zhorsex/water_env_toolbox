# coding=utf-8
"""地形转栅格 · 交叉验证的端到端测试（需要真实 QGIS，由 pytest-qgis 提供 qgis_app）。

用解析的平滑曲面 + 已知噪声造点，直接调用算法实例（alg.run），检查参数注册、
日志、输出 GeoTIFF、残差点图层（字段 / 坐标系 / 误差一致性）。数值细节
（分折、嵌套标定、空间块 vs 随机留出）在 test_core_cv.py 里脱离 QGIS 测。
"""

import re

import numpy as np
import pytest
from qgis.core import (
    Qgis,
    QgsFeature,
    QgsField,
    QgsGeometry,
    QgsPointXY,
    QgsProcessingContext,
    QgsProcessingFeedback,
    QgsProcessingParameterDefinition,
    QgsProject,
    QgsRasterLayer,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QMetaType

# Imported under a neutral name: pytest would try to collect the class as a
# test class if its name starts with "Test"
from water_env_toolbox.topo_to_raster_algorithm import (
    TopoToRasterAlgorithm as Algorithm,
)

CRS = "EPSG:32650"
NOISE = 0.5          # 观测噪声 σ（m），留出点 RMSE 应当在它的量级
N_POINTS = 300


def _surface(x, y):
    """平滑测试面：斜面 + 高斯山丘 + 缓波，高程约 90~140 m。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return (100.0 + 0.01 * x - 0.005 * y
            + 20.0 * np.exp(-((x - 1800.0) ** 2 + (y - 1200.0) ** 2)
                            / (2 * 700.0 ** 2))
            + 6.0 * np.sin(x / 450.0) * np.cos(y / 380.0))


def _rough_surface(x, y):
    """平滑面上叠加短波起伏（波长约 560 m、振幅 3 m）：最优 λ 对点密度很敏感。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return _surface(x, y) + 3.0 * np.sin(x / 90.0) * np.cos(y / 110.0)


def _memory_layer(uri, name, fields):
    layer = QgsVectorLayer(uri, name, "memory")
    assert layer.isValid(), f"无法创建内存图层 {name}"
    layer.dataProvider().addAttributes(fields)
    layer.updateFields()
    return layer


def _points_layer(n=N_POINTS, seed=0, fn=_surface, noise=NOISE):
    """随机撒点（固定种子）采样给定曲面，加高斯噪声。"""
    rng = np.random.default_rng(seed)
    px = rng.uniform(0.0, 3600.0, n)
    py = rng.uniform(0.0, 2400.0, n)
    pz = fn(px, py) + rng.normal(0.0, noise, n)
    layer = _memory_layer(f"Point?crs={CRS}", "points",
                          [QgsField("z", QMetaType.Type.Double, "double")])
    feats = []
    for x, y, z in zip(px, py, pz):
        f = QgsFeature(layer.fields())
        f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(float(x), float(y))))
        f.setAttributes([float(z)])
        feats.append(f)
    layer.dataProvider().addFeatures(feats)
    return layer


def _square(cx, cy, half):
    return [QgsPointXY(cx - half, cy - half), QgsPointXY(cx + half, cy - half),
            QgsPointXY(cx + half, cy + half), QgsPointXY(cx - half, cy + half),
            QgsPointXY(cx - half, cy - half)]


def _contours_layer():
    """山丘周围的一圈闭合线，高程 120 m（只用来走通等高线这条路）。"""
    layer = _memory_layer(f"LineString?crs={CRS}", "contours",
                          [QgsField("elev", QMetaType.Type.Double, "double")])
    f = QgsFeature(layer.fields())
    f.setGeometry(QgsGeometry.fromPolylineXY(_square(1800.0, 1200.0, 600.0)))
    f.setAttributes([120.0])
    layer.dataProvider().addFeatures([f])
    return layer


def _boundary_layer():
    layer = _memory_layer(f"Polygon?crs={CRS}", "boundary",
                          [QgsField("id", QMetaType.Type.Int, "integer")])
    f = QgsFeature(layer.fields())
    f.setGeometry(QgsGeometry.fromPolygonXY([_square(1800.0, 1200.0, 2000.0)]))
    f.setAttributes([1])
    layer.dataProvider().addFeatures([f])
    return layer


class _Recorder(QgsProcessingFeedback):
    """把日志和 reportError 收进列表，供断言。"""

    def __init__(self):
        super().__init__()
        self.lines = []
        self.errors = []

    def pushConsoleInfo(self, msg):
        self.lines.append(msg)

    def pushInfo(self, msg):
        self.lines.append(msg)

    def reportError(self, msg, fatalError=False):
        self.errors.append((msg, fatalError))


def _run(params):
    context = QgsProcessingContext()
    context.setProject(QgsProject.instance())
    fb = _Recorder()
    results, _ = Algorithm().run(dict(params), context, fb, catchExceptions=False)
    return results, fb


@pytest.fixture
def points(qgis_app):
    return _points_layer()


# --------------------------------------------------------------------------
def test_cv_parameters_registered(qgis_app):
    alg = Algorithm()
    alg.initAlgorithm()          # run() 会自动调；直接读参数定义时要手动调
    names = [p.name() for p in alg.parameterDefinitions()]
    for key in ("CV_RUN", "CV_FOLDS", "CV_BLOCK", "CV_OUTPUT"):
        assert key in names, f"缺少参数 {key}"
    # 老参数的相对顺序不变；新参数排在等高线权重之后
    old = ["POINTS", "ELEV_FIELD", "CONTOURS", "CONTOUR_FIELD", "BOUNDARY",
           "CELL", "LAM", "MARGIN", "SINK_MODE", "SHALLOW_DEPTH", "CONTOUR_WEIGHT",
           "OUTPUT"]
    assert [n for n in names if n in old] == old
    assert names.index("CV_RUN") > names.index("CONTOUR_WEIGHT")
    assert names.index("CV_OUTPUT") > names.index("OUTPUT")
    folds = alg.parameterDefinition("CV_FOLDS")
    assert folds.defaultValue() == 5
    assert folds.minimum() == 2 and folds.maximum() == 20
    assert alg.parameterDefinition("CV_RUN").defaultValue() is False
    optional = QgsProcessingParameterDefinition.Flag.FlagOptional
    assert alg.parameterDefinition("CV_OUTPUT").flags() & optional
    assert "交叉验证" in alg.shortHelpString()


def test_cv_writes_report_and_residual_layer(qgis_app, tmp_path, points):
    tif = str(tmp_path / "dem.tif")
    gpkg = str(tmp_path / "cv.gpkg")
    results, fb = _run({
        "POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 0.0,
        "CV_RUN": True, "CV_OUTPUT": gpkg, "OUTPUT": tif,
    })
    assert set(results) == {"OUTPUT", "CV_OUTPUT"}
    assert not [e for e in fb.errors if e[1]], fb.errors

    log = "\n".join(fb.lines)
    assert "空间分块 5 折" in log
    assert "λ 每折只用训练点重新标定" in log          # λ 自动 → 嵌套
    assert "留出点误差：RMSE" in log and "各折 λ" in log
    # 训练残差明显小于留出误差：这正是交叉验证存在的意义
    r_in = float(re.search(r"点位回代残差 RMS = ([\d.]+) m", log).group(1))
    r_cv = float(re.search(r"留出点误差：RMSE ([\d.]+) m", log).group(1))
    assert NOISE * 0.5 < r_cv < NOISE * 3 and r_in < r_cv

    dem = QgsRasterLayer(tif, "dem")
    assert dem.isValid() and dem.crs().authid() == CRS

    cv = QgsVectorLayer(gpkg, "cv", "ogr")
    assert cv.isValid()
    # GPKG 读回来会多一个主键字段 fid，不是我们写的
    assert [f.name() for f in cv.fields() if f.name() != "fid"] == [
        "fold", "observed", "predicted", "error", "nn_dist"]
    assert cv.crs().authid() == CRS
    feats = list(cv.getFeatures())
    assert len(feats) == N_POINTS
    assert all(f.geometry().type() == Qgis.GeometryType.Point for f in feats)
    assert sorted({f["fold"] for f in feats}) == [0, 1, 2, 3, 4]
    for f in feats:
        assert abs(f["predicted"] - f["observed"] - f["error"]) < 1e-9
        assert f["nn_dist"] > 0
    # 用图层里的逐点误差重算，应与日志里的 RMSE 一致
    rmse = float(np.sqrt(np.mean([f["error"] ** 2 for f in feats])))
    assert abs(rmse - r_cv) < 0.01


def test_cv_off_by_default(qgis_app, tmp_path, points):
    results, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0,
                        "LAM": 0.0, "OUTPUT": str(tmp_path / "dem.tif")})
    assert set(results) == {"OUTPUT"}
    assert not any("交叉验证" in ln for ln in fb.lines)


def test_cv_output_implies_cv_run(qgis_app, tmp_path, points):
    """只填了残差点图层、没勾复选框，也应该顺带跑交叉验证。"""
    results, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0,
                        "LAM": 0.0, "CV_RUN": False,
                        "CV_OUTPUT": str(tmp_path / "cv.shp"),
                        "OUTPUT": str(tmp_path / "dem.tif")})
    assert "CV_OUTPUT" in results
    assert any("留出点误差：RMSE" in ln for ln in fb.lines)


def test_cv_fixed_lambda_custom_folds_and_block(qgis_app, tmp_path, points):
    _, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 2.0e5,
                  "CV_RUN": True, "CV_FOLDS": 3, "CV_BLOCK": 400.0,
                  "OUTPUT": str(tmp_path / "dem.tif")})
    log = "\n".join(fb.lines)
    assert "空间分块 3 折，块边长 400 m" in log
    assert "λ 用给定值" in log
    assert "各折 λ" not in log                    # 固定 λ 时各折相同，不列


def test_cv_with_contours_and_boundary(qgis_app, tmp_path, points):
    gpkg = str(tmp_path / "cv.gpkg")
    results, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0,
                        "LAM": 0.0, "CONTOURS": _contours_layer(),
                        "CONTOUR_FIELD": "elev", "BOUNDARY": _boundary_layer(),
                        "CV_RUN": True, "CV_OUTPUT": gpkg,
                        "OUTPUT": str(tmp_path / "dem.tif")})
    assert "CV_OUTPUT" in results
    assert not [e for e in fb.errors if e[1]], fb.errors
    assert any("含等高线" in ln for ln in fb.lines)
    assert QgsVectorLayer(gpkg, "cv", "ogr").featureCount() == N_POINTS


def test_cv_skipped_with_too_few_points(qgis_app, tmp_path):
    results, fb = _run({"POINTS": _points_layer(n=5, seed=3), "ELEV_FIELD": "z",
                        "CELL": 100.0, "LAM": 0.0, "CV_RUN": True,
                        "OUTPUT": str(tmp_path / "dem.tif")})
    assert "OUTPUT" in results and "CV_OUTPUT" not in results
    assert any("交叉验证跳过" in ln for ln in fb.lines)


def test_cv_failure_does_not_break_dem(qgis_app, tmp_path, points, monkeypatch):
    """交叉验证只是诊断：它出错不能把已经算完的 DEM 拖垮，但原因必须写进日志。"""
    import water_env_toolbox.topo2raster_core as core

    def boom(*args, **kwargs):
        raise RuntimeError("模拟内存不足")

    monkeypatch.setattr(core, "cross_validate", boom)
    tif = str(tmp_path / "dem.tif")
    results, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0,
                        "LAM": 0.0, "CV_RUN": True,
                        "CV_OUTPUT": str(tmp_path / "cv.gpkg"), "OUTPUT": tif})
    assert set(results) == {"OUTPUT"}          # DEM 照常产出，残差点图层不产出
    assert QgsRasterLayer(tif, "dem").isValid()
    assert not [m for m, fatal in fb.errors if fatal], fb.errors
    soft = [m for m, fatal in fb.errors if not fatal]
    assert any("交叉验证未能完成" in m and "模拟内存不足" in m
               and "不影响 DEM" in m for m in soft), fb.errors


# --------------------------------------------------------------------------
# λ 自动标定方法：交叉验证
def test_lam_method_parameter_registered(qgis_app):
    alg = Algorithm()
    alg.initAlgorithm()
    names = [p.name() for p in alg.parameterDefinitions()]
    assert "LAM_METHOD" in names
    assert names.index("LAM_METHOD") == names.index("LAM") + 1, "应紧跟在 λ 之后"
    p = alg.parameterDefinition("LAM_METHOD")
    assert p.defaultValue() == 0, "默认仍是残差判据（向后兼容）"
    labels = list(p.options())
    assert labels == ["残差判据（起伏的 10%）", "交叉验证（留出误差最小）"]
    assert "交叉验证" in alg.shortHelpString()


def test_cv_lambda_selection_log(qgis_app, tmp_path, points):
    """λ=0 + 方法=交叉验证：日志给出粗扫曲线、选定值和与残差判据的对照。"""
    tif = str(tmp_path / "dem.tif")
    results, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 0.0,
                        "LAM_METHOD": 1, "OUTPUT": tif})
    assert "OUTPUT" in results and QgsRasterLayer(tif, "dem").isValid()
    assert not [m for m, fatal in fb.errors if fatal], fb.errors
    log = "\n".join(fb.lines)
    assert "开始用交叉验证选择 λ" in log
    assert "粗扫（λ:留出点RMSE m）" in log
    assert "选定 λ = " in log and "共评估" in log
    assert "对照：残差判据" in log, "应给出残差判据会选的 λ 作对照"
    assert "点位回代残差 RMS" in log and "λ 由交叉验证选定" in log
    assert "试算结果（λ:残差m）" not in log, "交叉验证法不该打印残差判据的试算表"
    # 光滑面 + 噪声：交叉验证选的 λ 应明显大于残差判据的
    import re
    lam_cv = float(re.search(r"选定 λ = ([\d.e+-]+)", log).group(1))
    lam_res = float(re.search(r"对照：残差判据.*?会选 λ = ([\d.e+-]+)", log).group(1))
    assert lam_cv > 3 * lam_res, (lam_cv, lam_res)


def test_cv_lambda_with_nested_report(qgis_app, tmp_path, points):
    """λ 由交叉验证选出时，报告的每折内部也用交叉验证重新选（嵌套）。"""
    results, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 0.0,
                        "LAM_METHOD": 1, "CV_RUN": True, "CV_FOLDS": 3,
                        "CV_OUTPUT": str(tmp_path / "cv.gpkg"),
                        "OUTPUT": str(tmp_path / "dem.tif")})
    assert set(results) == {"OUTPUT", "CV_OUTPUT"}
    assert not [m for m, fatal in fb.errors if fatal], fb.errors
    log = "\n".join(fb.lines)
    assert "λ 每折只用训练点重新选择（交叉验证）" in log
    assert "各折 λ" in log and "留出点误差：RMSE" in log
    assert "对点密度非常敏感" not in log, "光滑面上各折 λ 与主流程接近，不该误报"
    gpkg = QgsVectorLayer(str(tmp_path / "cv.gpkg"), "cv", "ogr")
    assert gpkg.featureCount() == N_POINTS


def test_cv_lambda_density_sensitivity_is_explained(qgis_app, tmp_path):
    """粗糙地形：各折内部选的 λ 与主流程差几个量级，日志要解释这是点密度敏感性。"""
    pts = _points_layer(fn=_rough_surface, noise=0.1)
    results, fb = _run({"POINTS": pts, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 0.0,
                        "LAM_METHOD": 1, "CV_RUN": True, "CV_FOLDS": 3,
                        "OUTPUT": str(tmp_path / "dem.tif")})
    assert "OUTPUT" in results and not [m for m, fatal in fb.errors if fatal]
    log = "\n".join(fb.lines)
    assert "注意：各折内部" in log and "对点密度非常敏感" in log and "偏保守" in log
    # 主流程选的 λ 触及下限（几乎不需要平滑），这是如实标记的
    assert any("λ 已取搜索下限" in m for m, _ in fb.errors), fb.errors


def test_manual_lambda_ignores_method(qgis_app, tmp_path, points):
    results, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 2.0e5,
                        "LAM_METHOD": 1, "OUTPUT": str(tmp_path / "dem.tif")})
    log = "\n".join(fb.lines)
    assert "开始用交叉验证选择 λ" not in log and "粗扫" not in log
    assert "OUTPUT" in results


def test_residual_method_is_default(qgis_app, tmp_path, points):
    _, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 0.0,
                  "OUTPUT": str(tmp_path / "dem.tif")})
    log = "\n".join(fb.lines)
    assert "试算结果（λ:残差m）" in log
    assert "开始用交叉验证选择 λ" not in log and "粗扫" not in log


def test_cv_lambda_falls_back_when_selection_fails(qgis_app, tmp_path, points,
                                                   monkeypatch):
    """选 λ 失败不能让 DEM 算不出来：退回残差判据，并写明原因。"""
    import water_env_toolbox.topo2raster_core as core

    def boom(*args, **kwargs):
        raise MemoryError("模拟内存不足")

    monkeypatch.setattr(core, "select_lambda_cv", boom)
    tif = str(tmp_path / "dem.tif")
    results, fb = _run({"POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 0.0,
                        "LAM_METHOD": 1, "OUTPUT": tif})
    assert "OUTPUT" in results and QgsRasterLayer(tif, "dem").isValid()
    log = "\n".join(fb.lines)
    assert "交叉验证选 λ 不可用" in log and "模拟内存不足" in log
    assert "试算结果（λ:残差m）" in log and "选定 λ = " in log, "应退回残差判据"
    assert not [m for m, fatal in fb.errors if fatal], fb.errors
