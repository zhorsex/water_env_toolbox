# coding=utf-8
"""弱平滑对照 DEM 的端到端测试（需要真实 QGIS，由 pytest-qgis 提供 qgis_app）。

对照 DEM 的用途是回答"平滑是不是过头了"：它用更小的 λ 再解一次，应当
更贴近测点、保留更多高频细节。这里检查参数注册、双文件输出、日志统计，
以及默认关闭、缺输出路径、λ 已到下限这几种边界。
"""

import re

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
    QgsVectorLayer,
)
from qgis.PyQt.QtCore import QMetaType

from water_env_toolbox.topo_to_raster_algorithm import (
    TopoToRasterAlgorithm as Algorithm,
)

CRS = "EPSG:32650"
NOISE = 0.5
N_POINTS = 300
NODATA = -9999.0


def _surface(x, y):
    """平滑测试面：斜面 + 高斯山丘 + 缓波，高程约 90~140 m。"""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    return (100.0 + 0.01 * x - 0.005 * y
            + 20.0 * np.exp(-((x - 1800.0) ** 2 + (y - 1200.0) ** 2)
                            / (2 * 700.0 ** 2))
            + 6.0 * np.sin(x / 450.0) * np.cos(y / 380.0))


def _points_layer(n=N_POINTS, seed=0, noise=NOISE):
    rng = np.random.default_rng(seed)
    px = rng.uniform(0.0, 3600.0, n)
    py = rng.uniform(0.0, 2400.0, n)
    pz = _surface(px, py) + rng.normal(0.0, noise, n)
    layer = QgsVectorLayer(f"Point?crs={CRS}", "points", "memory")
    assert layer.isValid()
    layer.dataProvider().addAttributes(
        [QgsField("z", QMetaType.Type.Double, "double")])
    layer.updateFields()
    feats = []
    for x, y, z in zip(px, py, pz):
        f = QgsFeature(layer.fields())
        f.setGeometry(QgsGeometry.fromPointXY(QgsPointXY(float(x), float(y))))
        f.setAttributes([float(z)])
        feats.append(f)
    layer.dataProvider().addFeatures(feats)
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


def _roughness(arr):
    """有效像元上相邻高差的平均绝对值：λ 越小，曲面越粗糙。"""
    valid = arr > NODATA + 1.0
    parts = []
    for axis in (0, 1):
        d = np.abs(np.diff(arr, axis=axis))
        if axis == 0:
            v = valid[:-1, :] & valid[1:, :]
        else:
            v = valid[:, :-1] & valid[:, 1:]
        parts.append(d[v])
    return float(np.concatenate(parts).mean())


@pytest.fixture
def points(qgis_app):
    return _points_layer()


def test_detail_parameters_registered(qgis_app):
    alg = Algorithm()
    alg.initAlgorithm()
    names = [p.name() for p in alg.parameterDefinitions()]
    assert names[-2:] == ["DETAIL_FACTOR", "DETAIL_OUTPUT"]
    assert names.index("DETAIL_FACTOR") > names.index("CV_OUTPUT")

    factor = alg.parameterDefinition("DETAIL_FACTOR")
    assert factor.defaultValue() == 0.0
    assert factor.minimum() == 0.0 and factor.maximum() == 1.0

    optional = QgsProcessingParameterDefinition.Flag.FlagOptional
    assert alg.parameterDefinition("DETAIL_OUTPUT").flags() & optional


def test_detail_dem_is_rougher_and_fits_points_better(qgis_app, points, tmp_path):
    main = tmp_path / "main.tif"
    detail = tmp_path / "detail.tif"
    results, fb = _run({
        "POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 2.0e5,
        "DETAIL_FACTOR": 0.1, "DETAIL_OUTPUT": str(detail),
        "OUTPUT": str(main)})
    assert not [m for m, fatal in fb.errors if fatal], fb.errors
    assert results["OUTPUT"] == str(main)
    assert results["DETAIL_OUTPUT"] == str(detail)
    assert main.exists() and detail.exists()

    log = "\n".join(fb.lines)
    assert "对照 DEM：λ =" in log
    assert "对照 DEM 洼地：" in log
    m = re.search(r"对照 DEM 点位回代残差 RMS = ([\d.]+) m（主 DEM ([\d.]+) m",
                  log)
    assert m, log
    assert float(m.group(1)) < float(m.group(2)), "对照 DEM 应更贴近测点"

    from osgeo import gdal
    a = gdal.Open(str(main))
    b = gdal.Open(str(detail))
    assert (a.RasterXSize, a.RasterYSize) == (b.RasterXSize, b.RasterYSize)
    assert a.GetProjection() == b.GetProjection()
    za, zb = a.ReadAsArray(), b.ReadAsArray()
    assert _roughness(zb) > _roughness(za) * 1.02, "对照 DEM 应保留更多细节"


def test_detail_disabled_by_default(qgis_app, points, tmp_path):
    results, fb = _run({
        "POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 2.0e5,
        "OUTPUT": str(tmp_path / "main.tif")})
    assert "DETAIL_OUTPUT" not in results
    assert "对照 DEM" not in "\n".join(fb.lines)


def test_detail_requires_output_path(qgis_app, points, tmp_path):
    with pytest.raises(QgsProcessingException, match="输出路径"):
        _run({
            "POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 2.0e5,
            "DETAIL_FACTOR": 0.1,
            "OUTPUT": str(tmp_path / "main.tif")})


def test_detail_skipped_when_lambda_at_floor(qgis_app, points, tmp_path):
    results, fb = _run({
        "POINTS": points, "ELEV_FIELD": "z", "CELL": 60.0, "LAM": 5.0,
        "DETAIL_FACTOR": 0.1, "DETAIL_OUTPUT": str(tmp_path / "detail.tif"),
        "OUTPUT": str(tmp_path / "main.tif")})
    assert "DETAIL_OUTPUT" not in results
    assert "对照 DEM 跳过" in "\n".join(fb.lines)
