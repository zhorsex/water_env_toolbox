# coding=utf-8
"""纯等高线输入生成 DEM 的端到端测试（需要真实 QGIS，由 pytest-qgis 提供 qgis_app）。

以前「高程点图层」是必填项，只有等高线时根本无法运行。这里用解析山丘
（100 m 基准 + 40 m 高斯丘）生成一组同心圆等高线，只输入等高线，检查：

- 参数注册：POINTS / ELEV_FIELD 都是可选；
- 自动像元/λ 走「等高线间距、等高距」分支，日志措辞正确；
- 输出的 DEM 对真值有合理精度（不是随便填个数）；
- 点、线都为空时给出明确错误；
- 纯等高线时交叉验证明确跳过，而不是崩掉。
"""

import numpy as np
import pytest
from qgis.core import (
    QgsFeature,
    QgsField,
    QgsGeometry,
    QgsPointXY,
    QgsProcessingContext,
    QgsProcessingException,
    QgsProcessingFeedback,
    QgsProcessingParameterDefinition,
    QgsProject,
    QgsRasterLayer,
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QMetaType

from water_env_toolbox.topo_to_raster_algorithm import (
    TopoToRasterAlgorithm as Algorithm,
)

CRS = "EPSG:32650"
CX, CY = 1200.0, 1200.0
BASE, AMP, SIGMA = 100.0, 40.0, 600.0
LEVELS = np.arange(102.0, 140.0, 4.0)     # 102, 106, ..., 138


def _hill(x, y):
    """解析山丘：等高线是同心圆，便于生成真值等高线并逐像元对比。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    r2 = (x - CX) ** 2 + (y - CY) ** 2
    return BASE + AMP * np.exp(-r2 / (2.0 * SIGMA ** 2))


def _radius(level):
    """山丘上高程 level 对应的圆半径。"""
    return SIGMA * np.sqrt(2.0 * np.log(AMP / (level - BASE)))


def _contours_layer():
    """一组同心圆等高线，高程从 102 m 到 138 m，间隔 4 m。"""
    layer = QgsVectorLayer(f"LineString?crs={CRS}", "contours", "memory")
    assert layer.isValid()
    layer.dataProvider().addAttributes(
        [QgsField("elev", QMetaType.Type.Double, "double")])
    layer.updateFields()
    feats = []
    for level in LEVELS:
        r = _radius(float(level))
        t = np.linspace(0.0, 2.0 * np.pi, 240)
        pts = [QgsPointXY(CX + r * np.cos(a), CY + r * np.sin(a)) for a in t]
        f = QgsFeature(layer.fields())
        f.setGeometry(QgsGeometry.fromPolylineXY(pts))
        f.setAttributes([float(level)])
        feats.append(f)
    layer.dataProvider().addFeatures(feats)
    return layer


def _empty_points_layer():
    layer = QgsVectorLayer(f"Point?crs={CRS}", "empty_points", "memory")
    assert layer.isValid()
    layer.dataProvider().addAttributes(
        [QgsField("z", QMetaType.Type.Double, "double")])
    layer.updateFields()
    return layer


class _Recorder(QgsProcessingFeedback):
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
    results, _ = Algorithm().run(dict(params), context, fb,
                                 catchExceptions=False)
    return results, fb


def test_points_and_elev_field_are_optional(qgis_app):
    alg = Algorithm()
    alg.initAlgorithm()
    optional = QgsProcessingParameterDefinition.Flag.FlagOptional
    assert alg.parameterDefinition("POINTS").flags() & optional
    assert alg.parameterDefinition("ELEV_FIELD").flags() & optional
    # 等高线本来就是可选的；两者都空时由算法层给出明确错误
    assert alg.parameterDefinition("CONTOURS").flags() & optional


def test_contours_only_produces_dem(qgis_app, tmp_path):
    tif = str(tmp_path / "contours_only.tif")
    results, fb = _run({
        "CONTOURS": _contours_layer(), "CONTOUR_FIELD": "elev",
        "CELL": 40.0, "LAM": 0.0, "OUTPUT": tif})

    assert "OUTPUT" in results
    assert not [m for m, fatal in fb.errors if fatal], fb.errors
    log = "\n".join(fb.lines)
    assert "未提供高程点图层，将只使用等高线生成 DEM" in log
    assert "纯等高线模式" in log
    assert "等高线间距约" in log and "等高距" in log
    assert "等高线回代残差 RMS" in log
    assert "点位回代残差" not in log, "纯等高线时不该冒充点位残差"

    dem = QgsRasterLayer(tif, "dem")
    assert dem.isValid() and dem.crs().authid() == CRS

    from osgeo import gdal
    ds = gdal.Open(tif)
    arr = ds.ReadAsArray().astype(float)
    gt = ds.GetGeoTransform()
    ny, nx = arr.shape
    xs = gt[0] + (np.arange(nx) + 0.5) * gt[1]
    ys = gt[3] + (np.arange(ny) + 0.5) * gt[5]
    x, y = np.meshgrid(xs, ys)
    true = _hill(x, y)
    # 只在外圈等高线以内比较：外面没有数据，外推成平地是合理的
    inside = ((x - CX) ** 2 + (y - CY) ** 2) <= _radius(LEVELS[0]) ** 2
    rmse = float(np.sqrt(np.mean((arr[inside] - true[inside]) ** 2)))
    assert rmse < 2.0, f"纯等高线 DEM 对真值 RMSE {rmse:.2f} m 偏大"
    assert arr[inside].min() > 95.0 and arr[inside].max() < 145.0


def test_contours_only_auto_cell_uses_line_spacing(qgis_app, tmp_path):
    """像元留 0 时，日志应说明「等高线间距一半」这一口径。"""
    _, fb = _run({
        "CONTOURS": _contours_layer(), "CONTOUR_FIELD": "elev",
        "LAM": 2.0e5, "OUTPUT": str(tmp_path / "auto.tif")})
    log = "\n".join(fb.lines)
    assert "自动像元" in log
    # 面积口径或等高线间距口径都可能更细，但措辞必须是等高线，而不是点距
    if "一半更细" in log:
        assert "等高线间距一半" in log


def test_no_points_and_no_contours_is_rejected(qgis_app, tmp_path):
    with pytest.raises(QgsProcessingException, match="至少提供"):
        _run({"CELL": 40.0, "LAM": 2.0e5,
              "OUTPUT": str(tmp_path / "none.tif")})


def test_empty_points_layer_falls_back_to_contours(qgis_app, tmp_path):
    """选了空点图层但给了等高线：应继续用等高线，而不是报「没有高程值」。"""
    tif = str(tmp_path / "fallback.tif")
    results, fb = _run({
        "POINTS": _empty_points_layer(), "ELEV_FIELD": "z",
        "CONTOURS": _contours_layer(), "CONTOUR_FIELD": "elev",
        "CELL": 60.0, "LAM": 2.0e5, "OUTPUT": tif})
    assert "OUTPUT" in results and QgsRasterLayer(tif, "dem").isValid()
    assert any("只使用等高线生成 DEM" in ln for ln in fb.lines)
    assert not [m for m, fatal in fb.errors if fatal], fb.errors


def test_cv_is_skipped_for_contours_only(qgis_app, tmp_path):
    results, fb = _run({
        "CONTOURS": _contours_layer(), "CONTOUR_FIELD": "elev",
        "CELL": 60.0, "LAM": 2.0e5, "CV_RUN": True,
        "OUTPUT": str(tmp_path / "dem.tif")})
    assert "OUTPUT" in results and "CV_OUTPUT" not in results
    assert any("交叉验证跳过" in ln and "纯等高线" in ln for ln in fb.lines)


def test_cv_lambda_method_falls_back_for_contours_only(qgis_app, tmp_path):
    """λ 方法选「交叉验证」但没有点：退回残差判据，仍能正常出图。"""
    tif = str(tmp_path / "fallback_cv.tif")
    results, fb = _run({
        "CONTOURS": _contours_layer(), "CONTOUR_FIELD": "elev",
        "CELL": 60.0, "LAM": 0.0, "LAM_METHOD": 1, "OUTPUT": tif})
    assert "OUTPUT" in results and QgsRasterLayer(tif, "dem").isValid()
    log = "\n".join(fb.lines)
    assert "交叉验证选 λ 不可用" in log and "纯等高线" in log
    assert "改用残差判据" in log and "等高线间距约" in log
    assert "试算结果（λ:残差m）" in log
