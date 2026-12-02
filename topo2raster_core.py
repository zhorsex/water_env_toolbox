# -*- coding: utf-8 -*-
"""地形转栅格（Topo to Raster）核心算法模块。

复刻 ArcGIS Topo to Raster（ANUDEM）的数学内核：
在规则格网上最小化

    F(z) = Σ wᵢ (z(pᵢ) − ẑᵢ)²
         + λ · ∬ [ (z_xx)² + 2 (z_xy)² + (z_yy)² ] dx dy
         + λ₁ · ∬ |∇z|² dx dy

有限差分离散后得到对称正定稀疏方程组，用共轭梯度法求解。
本模块零 QGIS 依赖，可独立做数值验证。

接口（均为纯函数）：
    build_grid(extent, cell, margin)        -> GridSpec
    points_to_constraints(GridSpec, pts)    -> (A_coo, b, w)
    contours_to_constraints(GridSpec, lines)-> 同上（加密采点）
    solve_variational(...)                  -> z 一维数组
    postprocess(z, mask, mode, ...)         -> 填洼后处理
    cross_validate(GridSpec, pts, ...)      -> 留出点误差统计（独立精度估计）
    select_lambda_cv(bounds, cell, pts, ..) -> 留出误差最小的 λ（交叉验证选 λ）
"""
from __future__ import annotations

import heapq
import sys
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import cg

__all__ = [
    "GridSpec", "build_grid", "points_to_constraints",
    "contours_to_constraints", "merge_constraints", "solve_variational",
    "postprocess", "pit_count", "spatial_folds", "cross_validate",
    "select_lambda_cv",
]


# ----------------------------------------------------------------------------
# 格网定义
# ----------------------------------------------------------------------------
@dataclass
class GridSpec:
    """规则格网：列沿 x 正向，行沿 y 负向（北在上）。节点为像元中心。"""
    nx: int                     # 列数
    ny: int                     # 行数
    cell: float                 # 像元边长（地图单位）
    x_left: float               # 最左列中心 x
    y_top: float                # 最上行中心 y

    @property
    def n(self) -> int:
        return self.nx * self.ny

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        h = 0.5 * self.cell
        return (self.x_left - h, self.y_top - self.cell * self.ny + h,   # 西, 南
                self.x_left + self.cell * self.nx - h, self.y_top + h)   # 东, 北

    def node_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """返回 (X, Y)，形状 (ny, nx)，地图坐标。"""
        xs = self.x_left + (np.arange(self.nx) + 0.0) * self.cell
        ys = self.y_top - (np.arange(self.ny) + 0.0) * self.cell
        return np.meshgrid(xs, ys)

    def to_xy(self, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """节点线性索引 k -> 地图坐标。"""
        j, i = np.divmod(k, self.nx)
        return (self.x_left + i * self.cell, self.y_top - j * self.cell)


def build_grid(minx: float, miny: float, maxx: float, maxy: float,
               cell: float, margin: float = 0.0) -> GridSpec:
    """按范围（不含 margin）+ 外扩 margin 对齐到 cell 整数倍构建格网。"""
    minx -= margin
    miny -= margin
    maxx += margin
    maxy += margin
    x_left = np.floor(minx / cell) * cell + 0.5 * cell
    y_bot = np.floor(miny / cell) * cell + 0.5 * cell
    x_right = np.ceil(maxx / cell) * cell - 0.5 * cell
    y_top = np.ceil(maxy / cell) * cell - 0.5 * cell
    nx = int(round((x_right - x_left) / cell)) + 1
    ny = int(round((y_top - y_bot) / cell)) + 1
    if nx < 3 or ny < 3:
        raise ValueError(f"格网过小（{nx}×{ny}）：请检查像元大小或输入范围。")
    return GridSpec(nx=nx, ny=ny, cell=cell, x_left=x_left, y_top=y_top)


# ----------------------------------------------------------------------------
# 像元大小推断
# ----------------------------------------------------------------------------
# 为什么不再只按点距定像元：点距只说明"信息密度"，不说明"看图的舒服程度"。
# 点距 130 m 时若出 66 m 像元，一幅 4×4 km 的图只有 70×58 个格子，晕渲和
# 等高线都会出现明显的方块/锯齿感——而这不是数据的问题，是采样太粗。
# 反过来，按面积给出一个目标像素数，输出规模就可预期，也才不会出现
# "同样的数据换个范围，像元忽粗忽细"。
# 默认 1 万像元（≈100×100）：100 km² 对应 100 m 像元，与常见成果图的比例
# 相当；同时保留"点距的一半"作为更细的选项——点密就跟着细化。
AUTO_PIXELS = 10_000


def cell_for_nodes(area: float, max_nodes: float) -> float:
    """给定区域面积，算不超过 max_nodes 个节点时最细的像元。"""
    return float(np.sqrt(max(area, 1e-9) / max(max_nodes, 1.0)))


def auto_cell(px, py, area: float, target_pixels: float = AUTO_PIXELS,
              n_probe_min: int = 2, spacing: float | None = None
              ) -> float | None:
    """自动像元：按面积与数据间距各算一个候选，取更细的那个。

    - 按面积：√(面积 / target_pixels) —— 控制出图规模，保证不"一块一块的"；
    - 按数据间距：最近邻点距（60 分位）的一半 —— 点密时别浪费数据。
    没有点或点数 < n_probe_min 时，可用 spacing 显式给出数据间距
    （纯等高线场景传等高线间距），否则只用面积候选。
    """
    cell_area = cell_for_nodes(area, target_pixels)
    if spacing is not None and np.isfinite(spacing) and spacing > 0:
        return min(cell_area, max(float(spacing) * 0.5, 1e-3))
    pts = np.column_stack([np.asarray(px, float).ravel(),
                           np.asarray(py, float).ravel()])
    if pts.shape[0] < n_probe_min:
        return cell_area
    from scipy.spatial import cKDTree
    d, _ = cKDTree(pts).query(pts, k=2)
    nn = float(np.percentile(d[:, 1], 60))
    if not np.isfinite(nn) or nn <= 0:
        return cell_area
    return min(cell_area, max(nn * 0.5, 1e-3))


# ----------------------------------------------------------------------------
# 边界掩膜（按像元中心判定）
# ----------------------------------------------------------------------------
# 这里刻意不依赖 QGIS / shapely：边界只要拆成「环」的坐标数组就能用，
# 于是掩膜逻辑可以脱离 QGIS 单测（以前它埋在算法层里，只能开 QGIS 才验得了）。
def mask_from_rings(g: GridSpec, polygons: list[list[np.ndarray]]) -> np.ndarray:
    """多边形（可多部件、可带内环）-> 布尔掩膜，形状 (ny, nx)。

    polygons: [ [外环, 内环1, …], [外环, …], … ]，每个环是 (k, 2) 的
    x/y 数组，首尾不必闭合。判定规则：像元中心落在多边形**内部**
    （偶奇规则）。恰好落在边上的像元算外部 —— 与 QgsGeometry.contains
    的语义一致（contains 要求点在内点集，边界点不算）。多部件取并集。
    """
    X = g.x_left + np.arange(g.nx) * g.cell
    Y = g.y_top - np.arange(g.ny) * g.cell
    inside = np.zeros((g.ny, g.nx), dtype=bool)
    eps = 1e-9 * max(g.cell, 1.0)

    for rings in polygons:
        rings = [np.asarray(r, float) for r in rings if len(r) >= 3]
        if not rings:
            continue
        allv = np.vstack(rings)
        x0, y0 = allv.min(axis=0)
        x1, y1 = allv.max(axis=0)
        # 外包框粗筛：只算框内那一片，大格网上能省掉九成计算
        c0 = max(0, int(np.floor((x0 - g.x_left) / g.cell)))
        c1 = min(g.nx - 1, int(np.ceil((x1 - g.x_left) / g.cell)))
        r0 = max(0, int(np.floor((g.y_top - y1) / g.cell)))
        r1 = min(g.ny - 1, int(np.ceil((g.y_top - y0) / g.cell)))
        if c1 < c0 or r1 < r0:
            continue
        sub = inside[r0:r1 + 1, c0:c1 + 1]
        GX = X[c0:c1 + 1][None, :]
        GY = Y[r0:r1 + 1][:, None]
        cross = np.zeros(sub.shape, dtype=np.int32)
        on_edge = np.zeros(sub.shape, dtype=bool)
        for v in rings:
            for i in range(len(v)):
                xa, ya = v[i]
                xb, yb = v[(i + 1) % len(v)]
                if ya == yb:
                    # 水平边不参与射线求交，但要单独标出"正落在边上"的点
                    band = np.abs(GY - ya) <= eps
                    if band.any():
                        lo, hi = (xa, xb) if xa <= xb else (xb, xa)
                        on_edge |= band & (GX >= lo - eps) & (GX <= hi + eps)
                    continue
                if ya > yb:
                    xa, ya, xb, yb = xb, yb, xa, ya
                band = (GY >= ya) & (GY < yb)     # 半开区间，避免顶点重复计数
                if not band.any():
                    continue
                xi = xa + (GY - ya) * (xb - xa) / (yb - ya)
                on_edge |= band & (np.abs(GX - xi) <= eps)
                cross += ((GX > xi) & band)
        sub |= (cross % 2 == 1) & ~on_edge
    return inside


def points_outside(mask: np.ndarray, g: GridSpec, px, py) -> np.ndarray:
    """返回落在掩膜外的点索引（按最近像元判定，与掩膜同一套规则）。"""
    ii = np.clip(np.rint((np.asarray(px) - g.x_left) / g.cell).astype(np.int64),
                 0, g.nx - 1)
    jj = np.clip(np.rint((g.y_top - np.asarray(py)) / g.cell).astype(np.int64),
                 0, g.ny - 1)
    return np.nonzero(~mask[jj, ii])[0]


def mask_area(mask: np.ndarray, cell: float) -> tuple[int, float]:
    """返回 (有效像元数, 面积 km²)。"""
    n = int(np.count_nonzero(mask))
    return n, n * cell * cell / 1e6


# ----------------------------------------------------------------------------
# 观测约束（稀疏 COO）
# ----------------------------------------------------------------------------
@dataclass
class Constraints:
    rows: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))   # 数据行号
    cols: np.ndarray = field(default_factory=lambda: np.empty(0, np.int64))   # 节点索引
    vals: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))  # 双线性权重
    obs: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))  # 观测高程
    weights: np.ndarray = field(default_factory=lambda: np.empty(0, np.float64))
    kinds: list[str] = field(default_factory=list)   # 每行的类型（'point'/'contour'）
    # 观测点的地图坐标：分块求解/换格网时要用它把约束重新投影到别的格网上。
    # 老代码可能拿到 None，这时只能按节点索引近似（见 _resample_constraints）。
    xs: np.ndarray | None = None
    ys: np.ndarray | None = None

    @property
    def m(self) -> int:
        return len(self.obs)

    def concat(self, other: "Constraints") -> "Constraints":
        """合并两组约束（行号重编号，避免行号互相覆盖）。"""
        if other.m == 0:
            return self
        if self.m == 0:
            return other
        xs = ys = None
        if self.xs is not None and other.xs is not None:
            xs = np.concatenate([self.xs, other.xs])
            ys = np.concatenate([self.ys, other.ys])
        return Constraints(
            rows=np.concatenate([self.rows, other.rows + self.m]),
            cols=np.concatenate([self.cols, other.cols]),
            vals=np.concatenate([self.vals, other.vals]),
            obs=np.concatenate([self.obs, other.obs]),
            weights=np.concatenate([self.weights, other.weights]),
            kinds=self.kinds + other.kinds,
            xs=xs, ys=ys,
        )


def _bilinear(g: GridSpec, x: np.ndarray, y: np.ndarray, tol: float = 1e-9
              ) -> tuple[np.ndarray, ...]:
    """坐标 -> (i0, j0, tx, ty)，并剔除格外点（返回空数组）。"""
    fx = (x - g.x_left) / g.cell
    fy = (g.y_top - y) / g.cell
    i0 = np.floor(fx).astype(np.int64)
    j0 = np.floor(fy).astype(np.int64)
    tx = fx - i0
    ty = fy - j0
    # 网格节点即像元中心：允许落在最外半个像元带内（i0 ∈ [-1, nx-1]）
    inside = (i0 >= -1) & (i0 <= g.nx - 1) & (j0 >= -1) & (j0 <= g.ny - 1)
    # 最外半像元带内真实插值窗口会伸到格网外一个节点。做法是把窗口夹回
    # 格网内、同时把小数偏移平移同样的量：tx 减 1（i0=-1）或加 1（i0=nx-1），
    # 双线性权重就自动变成"用最外两个节点做线性外推"，位置严格对齐、
    # 权重和仍为 1。
    # 早期版本只夹窗口不平移 tx，等于把边上的点整体挪了一个像元。
    tx = np.where(i0 < 0, tx - 1.0, tx)
    ty = np.where(j0 < 0, ty - 1.0, ty)
    tx = np.where(i0 > g.nx - 2, tx + 1.0, tx)
    ty = np.where(j0 > g.ny - 2, ty + 1.0, ty)
    i0c = np.clip(i0, 0, g.nx - 2)
    j0c = np.clip(j0, 0, g.ny - 2)
    return i0c, j0c, tx, ty, inside


def _constraints_on(g: GridSpec, xs, ys, obs, weights) -> Constraints:
    """把一组 (x, y, 高程, 权重) 投影到指定格网上。

    分块求解与跨格网重采样都走这里；weights 是逐条观测的（点 1.0、等高线 0.5）。
    """
    xs = np.asarray(xs, float).ravel()
    ys = np.asarray(ys, float).ravel()
    obs = np.asarray(obs, float).ravel()
    weights = np.asarray(weights, float).ravel()
    if xs.size == 0:
        return Constraints()
    i0, j0, tx, ty, inside = _bilinear(g, xs, ys)
    keep = inside & np.isfinite(obs)
    if not keep.any():
        return Constraints()
    i0, j0, tx, ty = i0[keep], j0[keep], tx[keep], ty[keep]
    z = obs[keep]
    m = z.size
    rows = np.empty(4 * m, np.int64)
    cols = np.empty(4 * m, np.int64)
    vals = np.empty(4 * m)
    for t, (di, dj, wgt) in enumerate([
            (0, 0, (1 - tx) * (1 - ty)), (1, 0, tx * (1 - ty)),
            (0, 1, (1 - tx) * ty), (1, 1, tx * ty)]):
        rows[t * m:(t + 1) * m] = np.arange(m)
        cols[t * m:(t + 1) * m] = (j0 + dj) * g.nx + (i0 + di)
        vals[t * m:(t + 1) * m] = wgt
    return Constraints(rows, cols, vals, z, weights[keep],
                       ["point"] * m, xs[keep], ys[keep])


def points_to_constraints(g: GridSpec, px: np.ndarray, py: np.ndarray,
                          pz: np.ndarray, weight: float = 1.0) -> Constraints:
    """高程点 -> 双线性 4 点约束。越界的点被剔除。"""
    px = np.asarray(px, float).ravel()
    py = np.asarray(py, float).ravel()
    pz = np.asarray(pz, float).ravel()
    cons = _constraints_on(g, px, py, pz, np.full(px.size, float(weight)))
    if cons.m == 0:
        raise ValueError("没有高程点落在计算格网内，请检查输入与范围设置。")
    return cons


def contours_to_constraints(g: GridSpec, line_coords: list[np.ndarray],
                            line_z: np.ndarray, weight: float = 0.5,
                            densify: float | None = None) -> Constraints:
    """等高线 -> 沿线加密采样点，再走双线性约束。

    densify 为采样步长（地图单位）；默认取 0.5*cell。

    权重按**每单位长度**计，不是每条观测同权：一条线的采样点权重取
    w = weight·√(L / (s_ref·(n+1)))，使这条线的总权重 Σw² = weight²·L/s_ref。
    这样加密步长只影响计算量、不影响结果（同一条线采样 20 段还是 200 段，
    对曲面的作用相同），也不会让长等高线因为点数多而压倒短等高线。
    实测（真值等高线，40 m 网格）：步长 20/10/5 m 三档，RMSE 1.065/1.067/1.068，
    曲面漂移 rms 0.02~0.03 m；若按"每条观测同权"，同样三档 RMSE 从 1.065
    漂到 0.649（纯属实现细节造成的偏差）。
    """
    if len(line_coords) == 0:
        return Constraints()
    s_ref = 0.5 * g.cell
    step = float(densify) if densify else s_ref
    xs, ys, zs, ws = [], [], [], []
    for coords, z in zip(line_coords, np.asarray(line_z, float)):
        seg = np.asarray(coords, float)
        if seg.ndim != 2 or seg.shape[0] < 2:
            continue
        d = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
        L = float(d.sum())
        if L <= 0:
            continue
        n = max(int(L / step), 1)
        t = np.linspace(0.0, 1.0, n + 1)
        s = np.concatenate([[0.0], np.cumsum(d)]) / L
        sx = np.interp(t, s, seg[:, 0])
        sy = np.interp(t, s, seg[:, 1])
        xs.append(sx)
        ys.append(sy)
        zs.append(np.full(t.size, z))
        # 该线总权重固定为 weight²·L/s_ref（= 按长度计权），与采样点数无关
        ws.append(np.full(t.size, weight * np.sqrt(L / (s_ref * t.size))))
    if not xs:
        return Constraints()
    return _constraints_on(g, np.concatenate(xs), np.concatenate(ys),
                           np.concatenate(zs), np.concatenate(ws))


def merge_constraints(a: Constraints, b: Constraints) -> Constraints:
    return a.concat(b)


# ----------------------------------------------------------------------------
# 微分算子（边界用合法的单侧差分）
# ----------------------------------------------------------------------------
def _d1(n: int) -> sp.csr_matrix:
    r, c, v = [], [], []
    for j in range(n):
        if j == 0:
            cols, vals = (0, 1), (-1.0, 1.0)
        elif j == n - 1:
            cols, vals = (n - 2, n - 1), (-1.0, 1.0)
        else:
            cols, vals = (j - 1, j + 1), (-0.5, 0.5)
        r += [j] * 2
        c += list(cols)
        v += list(vals)
    return sp.csr_matrix((v, (r, c)), shape=(n, n))


def _d2(n: int) -> sp.csr_matrix:
    r, c, v = [], [], []
    for j in range(n):
        if j == 0:
            cols, vals = (0, 1, 2), (1.0, -2.0, 1.0)
        elif j == n - 1:
            cols, vals = (n - 3, n - 2, n - 1), (1.0, -2.0, 1.0)
        else:
            cols, vals = (j - 1, j, j + 1), (1.0, -2.0, 1.0)
        r += [j] * 3
        c += list(cols)
        v += list(vals)
    return sp.csr_matrix((v, (r, c)), shape=(n, n))


# ----------------------------------------------------------------------------
# 求解
# ----------------------------------------------------------------------------
# λ 的参考像元：λ 的平滑强度与像元强相关（λ ∝ h²），
# 用户输入的 λ 统一按 (cell/REF_CELL)² 折算，使其含义与像元大小无关。
# 默认值 2e5 是在 20 m 像元、测点噪声 ~1 m 的实测数据上标定的
# （对应连续形式的 λ ≈ 500 m²，即"λ_cont = λ / 400"）。
REF_CELL = 20.0


def _assemble(g: GridSpec, cons: Constraints, lam_eff: float,
              lam1_ratio: float = 0.0, ref: float = 0.0):
    """装配法方程 (H, rhs)。lam_eff 已按 (h/REF_CELL)² 折算好。

    H   = AᵀW²A + λ(‖z_xx‖² + 2‖z_xy‖² + ‖z_yy‖²) + λ₁‖∇z‖² + 极小岭项
    rhs = AᵀW²(obs − ref)

    关于 λ₁（lam1_ratio）：它惩罚坡度（膜项），而 λ 惩罚曲率（薄板项）。
    两者的相对强度不是常数 —— 对波长为 L 的起伏，膜项/曲率项 ≈
    lam1_ratio·L²。也就是说任何固定的 lam1_ratio 都会随地形尺度与像元
    大小改变含义：0.02 在 66 m 像元、L≈300 m 时相当于把双调和项压掉
    两个数量级，实际求解的就不再是 ANUDEM 的曲率最小化，而是膜平滑
    （填谷、整体偏低）。实测（307 点，同一格网与 λ）：0.02 → 0 后
    RMSE 9.63→6.88 m、bias −2.48→−0.04 m、点残差 1.80→0.07 m。
    因此默认关闭（0.0）；矩阵的奇异性由下面的岭项兜底。
    """
    n = g.n
    h = g.cell
    A = sp.csr_matrix((cons.vals, (cons.rows, cons.cols)), shape=(cons.m, n))
    w2 = cons.weights ** 2

    Ix = sp.identity(g.nx, format="csr")
    Iy = sp.identity(g.ny, format="csr")
    Dxx = sp.kron(Iy, _d2(g.nx), format="csr") / h ** 2
    Dyy = sp.kron(_d2(g.ny), Ix, format="csr") / h ** 2
    Dxy = sp.kron(_d1(g.ny), _d1(g.nx), format="csr") / h ** 2
    Dx = sp.kron(Iy, _d1(g.nx), format="csr") / h
    Dy = sp.kron(_d1(g.ny), Ix, format="csr") / h

    lam1 = lam_eff * lam1_ratio
    K = (lam_eff * (Dxx.T @ Dxx + 2.0 * (Dxy.T @ Dxy) + Dyy.T @ Dyy)
         + lam1 * (Dx.T @ Dx + Dy.T @ Dy)).tocsc()

    H = ((A.T @ sp.diags(w2) @ A).tocsc() + K)
    rhs = np.asarray(A.T @ (w2 * (cons.obs - ref)), dtype=np.float64).ravel()
    # 极小岭项，保证严格正定：测点精确共线或存在大量重复点时 H 会奇异，
    # 加了它最多把解按 1e-9 的相对量拉向数据均值（去均值后 = 0），
    # 正常数据上的影响远小于 float32 输出的量化误差。
    ridge = 1e-9 * float(H.diagonal().mean())
    if ridge > 0.0:
        H = (H + sp.identity(n, format="csr") * ridge).tocsc()
    return H.tocsc(), rhs


def _solve_linear(H, rhs, x0=None, tol: float = 1e-8, maxiter: int = 2000,
                  callback=None, info: dict | None = None) -> np.ndarray:
    """解对称正定稀疏系统 Hx = rhs，按规模与可用库自动降级。

      1) 小规模 —— 稀疏直接法，稳、快、精确
      2) 直接法内存不足（SuperLU 填充暴涨）或规模较大 —— ILU 预条件 CG
      3) 装了 pyamg —— AMG 预条件 CG（更快，优先）
      4) 兜底 —— 对角缩放 CG
    """
    n_nodes = H.shape[0]
    if x0 is None:
        x0 = np.zeros(n_nodes)

    if n_nodes <= 60_000:
        from scipy.sparse.linalg import spsolve
        try:
            z = np.asarray(spsolve(H, rhs), dtype=np.float64)
            if info is not None:
                info["solver"] = "direct"
            if callback is not None:
                callback(1, 1)
            return z
        except Exception as exc:
            # 多为内存不足（SuperLU 填充申请不到内存，有时抛 MemoryError，
            # 有时只抛 RuntimeError）。记下原因，转迭代法重试。
            if info is not None:
                info["direct_solver_error"] = f"{type(exc).__name__}: {exc}"

    state = {"it": 0, "cancel": False}

    def cb(xk=None):
        state["it"] += 1
        if callback is not None:
            if callback(state["it"], maxiter):
                state["cancel"] = True
                return True
        return False

    Hmat, bvec, x_start, dd = H, rhs, x0, None
    backend = "ilu"
    y = None
    cg_flag = 0
    rel = np.inf

    def _rel(v):
        return float(np.linalg.norm(Hmat @ v - bvec)
                     / max(np.linalg.norm(bvec), 1e-30))

    try:                                   # 1) AMG
        import pyamg
        ml = pyamg.smoothed_aggregation_solver(H.tocsr())
        M = ml.aspreconditioner()
        backend = "amg"
        y, cg_flag = cg(Hmat, bvec, x0=x_start, rtol=tol, maxiter=maxiter,
                        M=M, callback=cb)
        rel = _rel(y) if cg_flag != 0 else 0.0
    except Exception:
        y = None

    if y is None:
        # 2) ILU：先用较松的填充；不收敛再换更密的预条件重试一次。
        #    注意 cg 的第二个返回值是标志位，别叫 info（会覆盖同名参数）。
        from scipy.sparse.linalg import LinearOperator, spilu
        best = None
        for dtl, ff, iters in ((1e-3, 10, maxiter), (1e-4, 20, maxiter * 2)):
            try:
                ilu = spilu(H.tocsc(), drop_tol=dtl, fill_factor=ff)
                M2 = LinearOperator(H.shape, matvec=ilu.solve)
            except Exception as exc:
                # 这组填充参数下 ILU 分解失败（矩阵病态或内存不足），
                # 换下一组参数；原因记进 info 供日志排查。
                if info is not None:
                    info["ilu_error"] = f"drop_tol={dtl:g}: {type(exc).__name__}: {exc}"
                continue
            yy, flag = cg(H, rhs, x0=x_start, rtol=tol, maxiter=iters,
                          M=M2, callback=cb)
            if state["cancel"]:
                break
            r = _rel(yy)
            if best is None or r < best[2]:
                best = (yy, flag, r)
            if flag == 0 and r <= 1e-6:
                break
        if best is not None:
            y, cg_flag, rel = best
        else:
            # 3) 兜底：对角缩放 CG
            dd = np.sqrt(H.diagonal())
            Pm = sp.diags(1.0 / dd)
            Hmat = (Pm @ H @ Pm).tocsc()
            bvec = rhs / dd
            x_start = x0 / dd
            backend = "diag-cg"
            tol = max(tol, 1e-6)
            y, cg_flag = cg(Hmat, bvec, x0=x_start, rtol=tol, maxiter=maxiter,
                            M=None, callback=cb)
            rel = _rel(y)

    if state["cancel"]:
        raise RuntimeError("用户取消。")
    if cg_flag < 0:
        raise RuntimeError("共轭梯度求解失败（非法输入）。")
    if rel > 1e-4:
        raise RuntimeError(
            f"迭代求解未收敛（相对残差 {rel:.1e}）。矩阵过于病态："
            f"可尝试加大 λ、增大像元，或减小研究区范围。")
    if info is not None:
        info["solver"] = backend
        info["iterations"] = state["it"]
    return np.asarray(y / dd if backend == "diag-cg" else y, dtype=np.float64)


def solve_variational(g: GridSpec, cons: Constraints, lam: float = 2.0e5,
                      lam1_ratio: float = 0.0, tol: float = 1e-8,
                      maxiter: int = 2000, callback=None,
                      info: dict | None = None,
                      ref: float | None = None) -> np.ndarray:
    """返回一维解向量 z（长度 ny*nx，行主序、与 GridSpec 一致）。

    lam 是"参考像元 REF_CELL 下"的平滑强度，内部会按 (h/REF_CELL)² 折算，
    因此同一 λ 在任意像元大小下给出等效的平滑程度。

    callback(done, total) 供外部刷新进度条；callback 返回 True 表示取消。
    """
    lam_eff = float(lam) * (g.cell / REF_CELL) ** 2

    # 高程先减去加权均值再求解。这一步在数学上严格等价（A 每行的权重和为 1，
    # 常数向量又落在 K 的零空间里，所以解也只是整体平移 ref），但能避免
    # "所有测点共线"这类退化构型下法方程在常数方向上的数值奇异。
    # 实测：10 个共线测点（数据 100~109 m），不去均值时解跨度 96 m，
    # 去均值后为 10 m，正好等于数据自身的跨度。
    if ref is None:
        ref = float(np.average(cons.obs, weights=cons.weights)) if cons.m else 0.0
    H, rhs = _assemble(g, cons, lam_eff, lam1_ratio, ref)

    x0 = None
    if g.n > 20_000:
        # 初值同样在去均值后的空间里给（_idw_init 返回的是绝对高程）
        x0 = _idw_init(g, cons) - ref
    z = _solve_linear(H, rhs, x0=x0, tol=tol, maxiter=maxiter,
                      callback=callback, info=info)
    return z + ref


# ----------------------------------------------------------------------------
# 分块（重叠区域分解）求解
#
# 大格网一次性装配会吃掉几 GB 内存。分块把同一个变分问题拆成互相重叠的
# 子问题：先在抽稀的粗格网上解出整体趋势，把粗解双线性放大后作为各块 halo
# 环的 Dirichlet 条件，再逐块解细格网子问题、只写回块的内部；扫第二遍时
# 边界条件来自上一轮细解，接缝基本消失。
#
# 为什么这样不产生接缝：二阶差分与混合差分的模板半径都是 1 个像元，
# 只要 halo ≥ 1，块内部的方程和全局问题逐项相同；halo 环上被固定的那圈
# 只通过列系数影响内部，误差随 halo 指数衰减。
# ----------------------------------------------------------------------------
TILE_TRIGGER = 80_000       # 分块阈值基准（实际阈值按可用内存上下浮动）
TILE_NODES = 40_000         # 单块目标节点数（落在稀疏直接法的舒适区）
TILE_HALO = 8               # 分块外扩边界带宽（像元）
COARSE_BUDGET = 40_000      # 全局粗解的最大节点数
TILE_SWEEPS = 8             # 最大扫描轮数（多数情况会自动提前停）

# 整体直接解的峰值内存经验模型：peak ≈ MEM_COEF · n^1.5 字节。
# n^1.5 来自二维稀疏矩阵的填充量级（SuperLU/COLAMD），系数按实测标定：
# 4.4 万节点约 0.2~0.3 GB，与 30~40 的系数相符；这里取偏保守的 40。
# 只用于"要不要分块"的决策，估错了也有 MemoryError 兜底重试，不会算错结果。
TILE_MEM_COEF = 40.0
TILE_MEM_FRACTION = 0.45    # 允许整体解占用的可用内存比例
TILE_TRIGGER_MIN = 20_000   # 自适应下限：内存再小也不低于这个值去分块


def available_memory_mb() -> float | None:
    """可用物理内存（MB）。取不到返回 None（此时用固定阈值）。"""
    try:
        if sys.platform == 'win32':
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [('dwLength', ctypes.c_ulong),
                            ('dwMemoryLoad', ctypes.c_ulong),
                            ('ullTotalPhys', ctypes.c_ulonglong),
                            ('ullAvailPhys', ctypes.c_ulonglong),
                            ('ullTotalPageFile', ctypes.c_ulonglong),
                            ('ullAvailPageFile', ctypes.c_ulonglong),
                            ('ullTotalVirtual', ctypes.c_ulonglong),
                            ('ullAvailVirtual', ctypes.c_ulonglong),
                            ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]

            st = _MEMORYSTATUSEX()
            st.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                return float(st.ullAvailPhys) / 2 ** 20
            return None
        if sys.platform.startswith('linux'):
            with open('/proc/meminfo', encoding='ascii') as fh:
                for line in fh:
                    if line.startswith('MemAvailable:'):
                        return float(line.split()[1]) / 1024.0
            return None
    except Exception:
        return None
    return None


def estimate_solve_mb(n: int) -> float:
    """整体直接解的峰值内存粗估（MB）。"""
    return TILE_MEM_COEF * float(n) ** 1.5 / 2 ** 20


def should_tile(n: int, avail_mb: float | None = None) -> tuple[bool, float, str]:
    """要不要分块。返回 (是否分块, 实际阈值, 说明)。

    阈值 = min(TILE_TRIGGER, 内存能一次解完的节点数)：默认 8 万，
    内存吃紧时提前分块（最低 2 万）。拿不到内存信息时就用固定的 8 万。
    """
    if avail_mb is None or avail_mb <= 0:
        why = (f'节点数 {n} 超过基准阈值 {TILE_TRIGGER}'
               if n > TILE_TRIGGER else '无内存信息，按固定阈值')
        return n > TILE_TRIGGER, float(TILE_TRIGGER), why
    budget_mb = TILE_MEM_FRACTION * avail_mb
    n_fit = (budget_mb * 2 ** 20 / TILE_MEM_COEF) ** (2.0 / 3.0)
    # 只往下调：8 万是"直接法又快又稳"的上限，内存宽裕也不放宽；
    # 内存吃紧时才提前分块（下限 TILE_TRIGGER_MIN，避免碎成太多小块）。
    thr = min(float(TILE_TRIGGER), max(float(TILE_TRIGGER_MIN), float(n_fit)))

    def _mb(v):
        return f'{v:.0f} MB' if v < 1024 else f'{v / 1024:.1f} GB'

    est = _mb(estimate_solve_mb(n))
    avail = _mb(avail_mb)
    if n > thr:
        if thr < TILE_TRIGGER:
            why = (f'可用内存仅 {avail}，整体解估计需 {est}，'
                   f'阈值临时降到 {thr:.0f} 节点')
        else:
            why = (f'节点数超过基准阈值 {TILE_TRIGGER}'
                   f'（整体解估计需 {est}，可用 {avail}）')
        return True, thr, why
    return False, thr, (f'可用 {avail}，整体解估计需 {est}，'
                        f'低于阈值 {thr:.0f} 节点')


def _resample_constraints(cons: Constraints, g_new: GridSpec) -> Constraints:
    """把约束重新投影到另一个格网上（分块、粗解都要用）。"""
    if cons.m == 0:
        return Constraints()
    if cons.xs is None or cons.ys is None:
        raise ValueError("约束缺少坐标信息，无法重采样到其它格网。")
    return _constraints_on(g_new, cons.xs, cons.ys, cons.obs, cons.weights)


def _upsample(z_src: np.ndarray, g_src: GridSpec, g_dst: GridSpec) -> np.ndarray:
    """把粗格网上的解双线性插值到细格网的节点上。"""
    from scipy.interpolate import RegularGridInterpolator

    if g_src.nx < 2 or g_src.ny < 2:
        return np.full(g_dst.n, float(np.mean(z_src)))
    xs = g_src.x_left + np.arange(g_src.nx) * g_src.cell
    ys = g_src.y_top - np.arange(g_src.ny) * g_src.cell
    order = np.argsort(ys)
    Z = z_src.reshape(g_src.ny, g_src.nx)[order, :]
    f = RegularGridInterpolator((ys[order], xs), Z, bounds_error=False,
                                fill_value=None)
    X, Y = g_dst.node_xy()
    out = f(np.column_stack([Y.ravel(), X.ravel()]))
    return np.asarray(out, dtype=np.float64)


def solve_tiled(g: GridSpec, cons: Constraints, lam: float = 2.0e5,
                lam1_ratio: float = 0.0, tol: float = 1e-8,
                maxiter: int = 2000, tile_nodes: int = TILE_NODES,
                halo: int = TILE_HALO, sweeps: int = TILE_SWEEPS,
                progress=None, cancel=None,
                info: dict | None = None) -> np.ndarray:
    """分块求解大格网，返回一维解向量（与 solve_variational 一致）。

    progress(done, total) 用于刷新进度；cancel() 返回 True 表示用户取消。
    """
    ny, nx = g.ny, g.nx
    lam_eff = float(lam) * (g.cell / REF_CELL) ** 2
    ref = float(np.average(cons.obs, weights=cons.weights)) if cons.m else 0.0

    # ---- 1) 粗格网全局解 ----
    factor = max(1, int(np.ceil(np.sqrt(g.n / float(COARSE_BUDGET)))))
    minx, miny, maxx, maxy = g.bounds
    if factor > 1:
        g_c = build_grid(minx, miny, maxx, maxy, g.cell * factor, 0.0)
        cons_c = _resample_constraints(cons, g_c)
        if cons_c.m > 0:
            z_c = solve_variational(g_c, cons_c, lam=lam, lam1_ratio=lam1_ratio,
                                    tol=1e-6, maxiter=maxiter, ref=ref)
        else:
            z_c = np.full(g_c.n, ref)
        Z = _upsample(z_c, g_c, g).reshape(ny, nx)
        coarse_info = (g_c.nx, g_c.ny, g_c.cell)
    else:
        Z = np.full((ny, nx), ref)
        coarse_info = (0, 0, g.cell)

    # ---- 2) 逐块细化 ----
    side = int(max(32, np.sqrt(float(tile_nodes))))
    rows = list(range(0, ny, side))
    cols = list(range(0, nx, side))
    n_tiles = len(rows) * len(cols)

    # 每条约束的真实双线性窗口（4 个节点），供分块时判定它影响哪些像元。
    # cols 的排布是"类型优先"：前 m 个是四条边各自的第 1 个节点，所以按 (4, m)
    # 还原，不能按 (m, 4)。
    if cons.m and cons.cols.size == 4 * cons.m:
        C4 = cons.cols.reshape(4, cons.m)
        col4 = C4 % nx
        row4 = C4 // nx
        cmin = col4.min(axis=0).astype(np.int64)
        cmax = col4.max(axis=0).astype(np.int64)
        rmin = row4.min(axis=0).astype(np.int64)
        rmax = row4.max(axis=0).astype(np.int64)
    else:
        cmin = cmax = rmin = rmax = np.zeros(0, np.int64)

    done = 0
    total = max(1, n_tiles * sweeps)
    used_sweeps = 0
    relief = float(np.ptp(cons.obs)) if cons.m else 1.0
    tol_change = max(1e-2, 1e-4 * relief)      # 每轮最大变化小于它即认为收敛
    for _ in range(sweeps):
        prev = Z.copy()
        for rs in rows:
            for cs in cols:
                if cancel is not None and cancel():
                    raise RuntimeError("用户取消。")
                r0, r1 = rs, min(rs + side, ny)
                c0, c1 = cs, min(cs + side, nx)
                wr0, wr1 = max(0, r0 - halo), min(ny, r1 + halo)
                wc0, wc1 = max(0, c0 - halo), min(nx, c1 + halo)

                wg = GridSpec(nx=wc1 - wc0, ny=wr1 - wr0, cell=g.cell,
                              x_left=g.x_left + wc0 * g.cell,
                              y_top=g.y_top - wr0 * g.cell)

                # 只固定 window 里 block 之外的那圈 halo。块贴到全局边界时
                # 那一侧本来就没有 halo（window 与 block 齐边），自然边界条件
                # 由单侧差分承担，不需要额外放开——早期在这里"放开最外一行"
                # 会把 keep 扩到块外的列上，相邻块互相覆盖，残差就永远清不掉。
                fixed = np.ones((wg.ny, wg.nx), dtype=bool)
                fixed[(r0 - wr0):(r1 - wr0), (c0 - wc0):(c1 - wc0)] = False

                keep = ~fixed

                # 一条观测通过 AᵀA 影响它 4 点窗口覆盖的每一个像元方程，
                # 所以必须按「窗口与 keep 区是否相交」来选约束，不能按最近节点。
                # 早期按最近节点选，块边界附近的点会漏装配，迭代就收敛到一个
                # "差一点"的不动点（实测残差停在 7e-1，加扫描轮数也不下降）。
                sel = ((rmax >= r0) & (rmin <= r1 - 1)
                       & (cmax >= c0) & (cmin <= c1 - 1))
                lc = (_constraints_on(wg, cons.xs[sel], cons.ys[sel],
                                      cons.obs[sel], cons.weights[sel])
                      if sel.any() else Constraints())

                Hl, rhl = _assemble(wg, lc, lam_eff, lam1_ratio, ref)
                z_loc = Z[wr0:wr1, wc0:wc1].ravel() - ref

                fr = np.flatnonzero(keep.ravel())
                fx = np.flatnonzero(fixed.ravel())
                if fx.size == 0:
                    # 整块都是自由节点（只有一块、且四边都贴着全局边界时），
                    # 直接解，省掉一次矩阵拷贝
                    z_new = _solve_linear(Hl, rhl, x0=z_loc, tol=tol,
                                          maxiter=maxiter)
                    Z[wr0:wr1, wc0:wc1] = (z_new + ref).reshape(wg.ny, wg.nx)
                    done += 1
                    if progress is not None:
                        progress(done, total)
                    continue

                rhs_f = rhl[fr] - Hl[fr][:, fx] @ z_loc[fx]
                H_ff = Hl[fr][:, fr]

                z_new = _solve_linear(H_ff, rhs_f, x0=z_loc[fr], tol=tol,
                                      maxiter=maxiter)
                tile = z_loc.copy()
                tile[fr] = z_new
                Z[wr0:wr1, wc0:wc1] = (tile + ref).reshape(wg.ny, wg.nx)

                done += 1
                if progress is not None:
                    progress(done, total)

        used_sweeps += 1
        if float(np.abs(Z - prev).max()) < tol_change:
            break
        if cancel is not None and cancel():
            raise RuntimeError("用户取消。")

    if info is not None:
        info["solver"] = "tiled"
        info["tiles"] = n_tiles
        info["sweeps"] = used_sweeps
        info["tile_side"] = side
        info["halo"] = halo
        info["coarse"] = coarse_info
    return Z.ravel()


# ----------------------------------------------------------------------------
# λ 自动标定
#
# 为什么不是"从数据估计噪声再匹配"：常规测点间距（几百米）上，地形本身的
# 高差远大于观测噪声，半变异函数的块金值会被地形信号完全淹没（实测拟合
# 甚至给出负块金）。也就是说噪声水平在这类数据上不可辨识，任何声称能
# 反推出 σ 的做法都不可靠。
#
# 因此这里改用一条可解释的先验判据：
#   「Λ 使点位回代残差 = 点距尺度地形起伏的 10%」
# 即曲面解释掉 90% 的可分辨信息，剩下的残差不当作起伏画出来。该判据随
# 点距与地形起伏自动缩放，且能复现人工标定的结果。标定在抽稀后的粗格网
# 上进行（λ 已按像元归一化，数值可直接迁移到细格网），代价仅为若干次
# 小规模求解。
#
# 搜索区间 (5, 5e7)：下限对应"几乎不过滤"（残差→0），上限对应"强平滑"
# （地形起伏被压到 1/3 以下）。区间跨 7 个数量级，因此二分步数取 11，
# 使 λ 的分辨率优于 1%，残差落在目标 ±3% 内即停。
# ----------------------------------------------------------------------------
DEFAULT_LAMBDA = 2.0e5         # 参考像元 20 m 下人工标定的默认值
AUTO_TARGET_RATIO = 0.10
AUTO_LAM_RANGE = (5.0, 5.0e7)
AUTO_LAM_ITERS = 11
CAL_NODES = 6000               # λ 标定/选择所用抽稀格网的节点预算
LAM_METHOD_KEYS = ("residual", "cv")   # λ 自动标定方法，与算法层下拉框顺序一致


def detail_lambda(lam: float, factor: float) -> float:
    """弱平滑对照 DEM 用的 λ：主 λ × factor，但不低于搜索下限。

    factor=0.1 表示"平滑强度只有成品的十分之一"，细节更多。下限
    AUTO_LAM_RANGE[0] 是搜索区间的下界：再小方程组会病态、点稀处会振荡，
    对照面反而失真。factor ≥ 1 时返回原值，调用方应视为"无需对照"。
    """
    if factor <= 0:
        raise ValueError("factor 必须大于 0")
    return max(AUTO_LAM_RANGE[0], float(lam) * float(factor))


def _calibration_grid(bounds, cell: float, margin: float,
                      n_max_nodes: int) -> GridSpec:
    """λ 标定/选择用的抽稀格网：节点数压到 n_max_nodes 以内（不超过就不抽稀）。"""
    minx, miny, maxx, maxy = bounds
    g_full = build_grid(minx, miny, maxx, maxy, cell, margin)
    factor = max(1, int(np.ceil(np.sqrt(g_full.n / float(n_max_nodes)))))
    return build_grid(minx, miny, maxx, maxy, cell * factor, margin)


def data_spacing_scale(px, py, pz, q: float = 60.0) -> tuple[float, float]:
    """返回 (点距 D, 点距尺度上的地形起伏 S)。

    D 取最近邻距离的 q 分位（避免密集簇把尺度拉小）；S 取间距落在
    0.85D~1.15D 的点对的高差 RMS，即该尺度上数据本身的起伏量。
    """
    from scipy.spatial import cKDTree

    pts = np.column_stack([px, py])
    n = len(pts)
    k = int(min(16, n))
    d, j = cKDTree(pts).query(pts, k=k)
    if d.ndim == 1:
        d = d[:, None]
        j = j[:, None]
    nn = d[:, 1] if d.shape[1] > 1 else d[:, 0]
    D = float(np.percentile(nn, q))
    D = max(D, 1e-6)

    dd = d[:, 1:]
    jj = j[:, 1:]
    sel = (dd >= 0.85 * D) & (dd <= 1.15 * D)
    if sel.sum() < 10:                      # 点太少时退回全部点对
        sel = np.ones(dd.shape, dtype=bool)
    dz = pz[jj] - pz[:, None]
    S = float(np.sqrt(np.mean(dz[sel] ** 2)))
    return D, S


def contour_spacing_scale(line_coords, line_z) -> tuple[float, float]:
    """返回等高线的 (线间距 D, 等高距 S)。

    纯等高线输入没有高程点，不能再用点距/点间起伏标定。这里用两个几何量：

    - D ≈ 等高线覆盖范围面积 / 等高线总长。对一组平行等高线，这个式子
      恰好等于线间距（面积 = 间距 × 总长）；对闭合等高线会偏小一些，
      只会让自动像元更细，不会漏掉信息。
    - S = 相邻高程级别之差的中位数（等高距）。只有一个高程级别时无法
      从数据推断起伏，返回 1.0，仅用于让 λ 标定有个正的参考量。
    """
    lengths = []
    xs, ys = [], []
    for coords in line_coords:
        seg = np.asarray(coords, float)
        if seg.ndim != 2 or seg.shape[0] < 2:
            continue
        d = np.hypot(np.diff(seg[:, 0]), np.diff(seg[:, 1]))
        lengths.append(float(d.sum()))
        xs.append(seg[:, 0])
        ys.append(seg[:, 1])
    total = float(np.sum(lengths)) if lengths else 0.0
    if total <= 0 or not xs:
        return 1.0, 1.0

    x = np.concatenate(xs)
    y = np.concatenate(ys)
    area = float((x.max() - x.min()) * (y.max() - y.min()))
    spacing = area / total if area > 0 else 1.0

    levels = np.unique(np.asarray(line_z, float))
    levels = levels[np.isfinite(levels)]
    if levels.size >= 2:
        interval = float(np.median(np.diff(levels)))
    else:
        interval = 1.0
    return max(spacing, 1e-6), max(interval, 1e-6)


def auto_lambda(bounds, cell: float, px, py, pz, margin: float = 100.0,
                n_max_cal: int = CAL_NODES, iters: int = AUTO_LAM_ITERS,
                progress=None,
                contours: tuple[list, np.ndarray, float] | None = None
                ) -> tuple[float, dict]:
    """自动标定 λ（残差判据）。返回 (λ, 说明字典)。

    progress(frac) 可用于刷新进度；frac 在 0~1 之间。

    contours=(线坐标列表, 高程数组, 权重) 且没有高程点时，改用等高线
    标定：目标沿线残差 = 10% 等高距，线间距用 contour_spacing_scale 估计。
    """
    minx, miny, maxx, maxy = bounds
    use_contours = contours is not None and np.asarray(px).ravel().size == 0
    if use_contours:
        coords_list, line_z, cweight = contours
        D, S = contour_spacing_scale(coords_list, line_z)
        basis = 'contours'
    else:
        D, S = data_spacing_scale(px, py, pz)
        basis = 'points'
    target = AUTO_TARGET_RATIO * S

    g_cal = _calibration_grid(bounds, cell, margin, n_max_cal)

    if use_contours:
        cons = contours_to_constraints(
            g_cal, coords_list, np.asarray(line_z, float), weight=cweight)
        if cons.m == 0:
            raise ValueError('等高线没有落在标定格网内，无法自动标定 λ。')
    else:
        cons = points_to_constraints(g_cal, px, py, pz, weight=1.0)
    A = sp.csr_matrix((cons.vals, (cons.rows, cons.cols)),
                      shape=(cons.m, g_cal.n))

    path = []
    calls = {"k": 0}
    tol_calls = iters + 2

    def resid(lam):
        z = solve_variational(g_cal, cons, lam=lam)
        r = float(np.sqrt(np.mean((np.asarray(A @ z) - cons.obs) ** 2)))
        calls["k"] += 1
        path.append((float(lam), r))
        if progress is not None:
            progress(min(calls["k"] / float(tol_calls), 1.0))
        return r

    lo, hi = AUTO_LAM_RANGE
    r_lo = resid(lo)
    lam = lo
    status = '低'
    if r_lo < target:
        r_hi = resid(hi)
        if r_hi <= target:
            lam = hi
            status = '高'
        else:
            a, b = np.log10(lo), np.log10(hi)
            for _ in range(iters):
                m = 0.5 * (a + b)
                r = resid(10.0 ** m)
                if abs(r - target) <= 0.03 * target:
                    lam = 10.0 ** m
                    break
                if r < target:
                    a = m
                else:
                    b = m
                lam = 10.0 ** (0.5 * (a + b))
            status = 'ok'

    info = {
        'lam': float(lam),
        'spacing': D,
        'relief': S,
        'target': float(target),
        'status': status,
        'basis': basis,
        'cell_cal': float(g_cal.cell),
        'n_cal': int(g_cal.n),
        'path': path,
    }
    return float(lam), info


def resolve_lambda(lam_in: float, bounds, cell: float, px, py, pz,
                   margin: float = 100.0, min_points: int = 10,
                   progress=None, method: str = 'residual',
                   contours: tuple[list, np.ndarray, float] | None = None,
                   k: int | None = None, block: float | None = None,
                   n_max_cal: int = CAL_NODES, extra_lams=None, cancel=None
                   ) -> tuple[float, float, dict | None]:
    """把「用户输入的 λ」解析成 (λ, λ_实效, 标定信息)。

    lam_in <= 0 时自动标定，method 取 LAM_METHOD_KEYS 之一：
      'residual'  残差判据（auto_lambda）
      'cv'        交叉验证选 λ（select_lambda_cv；k/block/n_max_cal 为其折数、
                  块边长与标定格网节点预算）
    点数少于 min_points 且没有等高线时用 DEFAULT_LAMBDA
    （info['status'] = 'insufficient'）。只有等高线时用线间距/等高距标定，
    交叉验证选 λ 自动退回残差判据。
    λ_实效 = λ·(像元/REF_CELL)²，与像元大小无关。

    info['method'] 是请求的方法，info['selected_by'] 是实际产出 λ 的方法
    （'residual' / 'cv' / 'default'）。'cv' 分不出折或求解出错时退回残差判据，
    info['fallback_reason'] 写明原因；用户取消照常抛出。
    """
    if method not in LAM_METHOD_KEYS:
        raise ValueError(f"未知 λ 自动标定方法: {method}")

    def eff(v: float) -> float:
        return float(v) * (cell / REF_CELL) ** 2

    lam_in = float(lam_in)
    fallback_reason = None
    if lam_in > 0:
        return lam_in, eff(lam_in), None
    n_pts = int(np.asarray(px).ravel().size)
    has_contours = contours is not None and len(contours[0]) > 0
    if n_pts < min_points and not has_contours:
        return DEFAULT_LAMBDA, eff(DEFAULT_LAMBDA), {
            'status': 'insufficient', 'method': method, 'selected_by': 'default'}
    if method == 'cv':
        if n_pts < min_points:
            # 纯等高线（或点太少）没有可留出的高程点，交叉验证选 λ 不适用；
            # 退回残差判据，用等高线自身的线间距/等高距标定。
            fallback_reason = '纯等高线输入没有可留出的高程点'
        else:
            try:
                lam, info = select_lambda_cv(
                    bounds, cell, px, py, pz, contours=contours,
                    k=CV_FOLDS_DEFAULT if k is None else int(k), block=block,
                    n_max_cal=n_max_cal, extra_lams=extra_lams, progress=progress,
                    cancel=cancel)
            except (RuntimeError, MemoryError, ValueError) as exc:
                if cancel is not None and cancel():
                    raise
                lam, info = None, {
                    'status': 'fallback',
                    'reason': f'{type(exc).__name__}: {str(exc)[:100]}'}
            if lam is not None:
                info['method'] = 'cv'
                info['selected_by'] = 'cv'
                return float(lam), eff(lam), info
            fallback_reason = info['reason']
    try:
        lam, info = auto_lambda(
            bounds, cell, px, py, pz, margin=margin, progress=progress,
            contours=(contours if n_pts < min_points else None))
    except (RuntimeError, MemoryError, ValueError) as exc:
        if n_pts >= min_points:
            raise
        # 纯等高线标定失败也不该让 DEM 算不出来：退回默认 λ 并说明原因。
        lam = DEFAULT_LAMBDA
        info = {'status': 'fallback',
                'reason': f'{type(exc).__name__}: {str(exc)[:100]}',
                'selected_by': 'default'}
    info['method'] = method
    if info.get('selected_by') != 'default':
        info['selected_by'] = 'residual'
    if fallback_reason is not None:
        info['fallback_reason'] = fallback_reason
    return lam, eff(lam), info


# ----------------------------------------------------------------------------
# 交叉验证（空间分块 K 折）
#
# 为什么需要：日志里的"点位回代残差"是**训练点**上的，auto_lambda 还把它标定到
# 目标值——它说明曲面贴测点贴得多紧，不是独立精度。用户手里通常又没有真值 DEM，
# 无从知道插值在没测过的地方到底准不准。留出法给出独立估计：隐藏一部分点、
# 只用其余点求解，再看隐藏点上的误差，这正是 DEM 在"没测过的地方"的误差。
#
# 为什么按空间块而不是随机抽：测点常成簇（沿道路、河道密，坡面稀）。随机留出时
# 被留出的点旁边往往几米处就有训练点，误差自然很小；而 DEM 上真正的空白区
# （点距量级）误差大得多。按边长 ≈ 2 倍点距的块整块留出，留出点到最近训练点
# 的距离与 DEM 上一般位置相当，估计才有代表性。
#
# λ 的处理：λ 为自动时每折内部只用训练点重新标定（嵌套），否则 λ 已经"看过"
# 留出点，估计偏乐观；λ 为手工给定时各折直接用它，评估的就是用户选的平滑强度。
# ----------------------------------------------------------------------------
CV_FOLDS_DEFAULT = 5
CV_BLOCK_RATIO = 2.0          # 报告精度时的自动块边长 = 2 × 点距 D
CV_MIN_POINTS = 10            # 点太少不做：折数与块数都没有意义
CV_GRID_NODES = 20_000        # 交叉验证格网的节点预算（大格网抽稀后做）


def spatial_folds(px, py, k: int = CV_FOLDS_DEFAULT,
                  block: float | None = None,
                  auto_ratio: float = CV_BLOCK_RATIO
                  ) -> tuple[np.ndarray, int, float] | None:
    """空间分块 K 折，返回 (各点折号, 实际折数, 块边长)；分不出 ≥2 块时返回 None。

    分两步：先把范围切成边长 block 的方块，同一方块里的点永远同一折；再把方块
    按「点数多的先放、放进目前点最少的折」贪心分配，各折点数大致均衡、空间上
    分散。全程无随机数，同一输入永远得到同一分配（结果可复现）。
    block 为 None / 0 时取 auto_ratio × 点距（最近邻距离的 60 分位）：
    报告精度用默认的 2 倍（保守），选 λ 用 1 倍（见 CV_LAM_BLOCK_RATIO）。
    """
    px = np.asarray(px, float).ravel()
    py = np.asarray(py, float).ravel()
    if px.size < 2:
        return None
    k = max(2, int(k))
    if block is None or not np.isfinite(block) or block <= 0:
        D, _ = data_spacing_scale(px, py, np.zeros(px.size))
        block = auto_ratio * D
        if not np.isfinite(block) or block < 1e-3:
            # 点全部重合，点距为 0：退回按范围切
            block = 0.25 * max(float(np.ptp(px)), float(np.ptp(py)), 1.0)
    bi = np.floor((px - px.min()) / block).astype(np.int64)
    bj = np.floor((py - py.min()) / block).astype(np.int64)
    key = bi * (int(bj.max()) + 1) + bj
    uniq, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    k_eff = min(k, int(uniq.size))
    if k_eff < 2:
        return None
    # 主键点数降序、次键块编号：贪心顺序固定，结果才可复现
    order = np.lexsort((uniq, -cnt))
    fold_of_block = np.empty(uniq.size, np.int64)
    load = np.zeros(k_eff, np.int64)
    for b in order:
        f = int(np.argmin(load))
        fold_of_block[b] = f
        load[f] += cnt[b]
    return fold_of_block[inv], k_eff, float(block)


def cross_validate(g: GridSpec, px, py, pz, lam: float = DEFAULT_LAMBDA,
                   contours: tuple[list, np.ndarray, float] | None = None,
                   k: int = CV_FOLDS_DEFAULT, block: float | None = None,
                   recalibrate: bool = False,
                   lambda_method: str = 'residual',
                   n_max_nodes: int = CV_GRID_NODES,
                   min_points: int = CV_MIN_POINTS,
                   progress=None, cancel=None) -> dict:
    """空间分块 K 折交叉验证，返回 info 字典。

    status == 'ok' 时含：
      k, block, n_test      实际折数、块边长、各折留出点数
      cell, n_nodes, thinned   所用格网（大格网按 n_max_nodes 抽稀，thinned=True）
      fold_ids, lam_folds   实际参与统计的折号，及各折使用的 λ
      rmse, mae, bias, max_abs   留出点误差（预测 − 观测），单位同高程
      rms_in                训练点回代残差（对照，用来看曲面贴测点贴得多紧）
      fold_rmse             各折 RMSE
      skill                 1 − MSE / MSE₀，MSE₀ 是"用训练点平均高程代替"的误差
      std_obs, nn_med, corr_abs   留出点高程标准差；到最近训练点距离的中位数；
                                  |误差| 与该距离的相关系数（无方差时为 nan）
      lambda_method         recalibrate 时每折内部用的自动标定方法
      x, y, observed, predicted, fold, nn_dist   逐点明细（给残差点图层用）
    status == 'skipped' 时只有 reason。

    contours 为 (line_coords, line_z, weight)，同 contours_to_constraints 的参数；
    给定后各折都用全部等高线（只留出点），此时误差反映的是「点+等高线」整体。
    block 为 None/0 时取 2 倍点距（报告精度的保守口径）。recalibrate=True 时每折
    内部只用训练点自动标定 λ（lam 被忽略），lambda_method 取 LAM_METHOD_KEYS
    之一（见 resolve_lambda）；内部选 λ 的块边长在 block 未指定时取 1 倍点距。
    progress(frac) 的 frac 在 0~1；cancel() 返回 True 时抛 RuntimeError("用户取消。")。
    """
    px = np.asarray(px, float).ravel()
    py = np.asarray(py, float).ravel()
    pz = np.asarray(pz, float).ravel()
    n = px.size
    if n < min_points:
        return {'status': 'skipped', 'reason': f'高程点只有 {n} 个，少于 {min_points}'}
    split = spatial_folds(px, py, k, block)
    if split is None:
        return {'status': 'skipped',
                'reason': '所有高程点落在同一个空间块内，无法分折'}
    folds, k_eff, block_eff = split

    # 格网：小格网直接用原格网；大格网按 n_max_nodes 抽稀——λ 已按像元归一化，
    # 同一 λ 在粗格网上等效，省下的时间远多于抽稀带来的误差
    if g.n <= n_max_nodes:
        g_cv, thinned = g, False
    else:
        factor = max(2, int(np.ceil(np.sqrt(g.n / float(n_max_nodes)))))
        minx, miny, maxx, maxy = g.bounds
        g_cv, thinned = build_grid(minx, miny, maxx, maxy, g.cell * factor, 0.0), True

    cc = None
    if contours is not None:
        coords_list, z_list, cw = contours
        cc = contours_to_constraints(g_cv, coords_list, z_list, weight=cw)

    from scipy.spatial import cKDTree

    keys = ('x', 'y', 'observed', 'predicted', 'fold', 'nn_dist')
    parts = {key: [] for key in keys}
    fold_ids, lam_folds, n_test, fold_rmse = [], [], [], []
    sse_in, n_in, sse_base = 0.0, 0, 0.0
    for f in range(k_eff):
        if cancel is not None and cancel():
            raise RuntimeError("用户取消。")
        # 先装配（与 λ 无关），再定 λ：折不可用时不白做一次嵌套标定
        prob = _fold_problem(g_cv, px, py, pz, folds, f, cc)
        if prob is None:
            continue
        cons, m_pts, A_te, idx, obs = prob
        train = folds != f
        if recalibrate:
            # 嵌套：λ 只能看训练点。bounds 已含外扩，这里不再加 margin。
            lam_f, _, _ = resolve_lambda(
                0.0, g_cv.bounds, g_cv.cell, px[train], py[train], pz[train],
                margin=0.0, method=lambda_method, contours=contours, k=k,
                block=block, cancel=cancel)
        else:
            lam_f = float(lam)
        z = solve_variational(g_cv, cons, lam=lam_f)

        # 留出点的预测值 = 曲面在其位置的双线性插值（格网外的点已剔除）
        pred = np.asarray(A_te @ z, dtype=np.float64).ravel()
        d_nn, _ = cKDTree(np.column_stack([px[train], py[train]])).query(
            np.column_stack([px[idx], py[idx]]), k=1)
        d_nn = np.atleast_1d(np.asarray(d_nn, dtype=np.float64))

        _, rms_in = residual_rms(cons, z, n_points=m_pts)
        sse_in += rms_in ** 2 * m_pts
        n_in += m_pts
        sse_base += float(np.sum((obs - float(pz[train].mean())) ** 2))

        fold_ids.append(f)
        lam_folds.append(lam_f)
        n_test.append(int(idx.size))
        fold_rmse.append(float(np.sqrt(np.mean((pred - obs) ** 2))))
        for key, arr in zip(keys, (px[idx], py[idx], obs, pred,
                                   np.full(idx.size, f), d_nn)):
            parts[key].append(arr)
        if progress is not None:
            progress((f + 1) / k_eff)

    n_tot = int(sum(n_test))
    if n_tot == 0:
        return {'status': 'skipped', 'reason': '留出点全部落在格网之外'}
    x, y, obs, pred, fold, nn = (np.concatenate(parts[key]) for key in keys)
    e = pred - obs
    mse = float(np.mean(e ** 2))
    mse_base = sse_base / n_tot
    with np.errstate(invalid='ignore', divide='ignore'):
        corr = float(np.corrcoef(np.abs(e), nn)[0, 1]) if n_tot >= 3 else float('nan')
    return {
        'status': 'ok',
        'k': k_eff, 'block': block_eff, 'n_test': n_test,
        'cell': float(g_cv.cell), 'n_nodes': int(g_cv.n), 'thinned': thinned,
        'lambda_method': lambda_method,
        'fold_ids': fold_ids, 'lam_folds': lam_folds,
        'rmse': float(np.sqrt(mse)), 'mae': float(np.mean(np.abs(e))),
        'bias': float(np.mean(e)), 'max_abs': float(np.max(np.abs(e))),
        'rms_in': float(np.sqrt(sse_in / max(n_in, 1))),
        'fold_rmse': fold_rmse,
        'skill': float(1.0 - mse / mse_base) if mse_base > 0 else float('nan'),
        'std_obs': float(np.std(obs)),
        'nn_med': float(np.median(nn)), 'corr_abs': corr,
        'x': x, 'y': y, 'observed': obs, 'predicted': pred,
        'fold': fold, 'nn_dist': nn,
    }


# ----------------------------------------------------------------------------
# 用交叉验证选 λ
#
# 残差判据（上面那条）是一条先验：假设"曲面解释掉 90% 可分辨信息"就是合适的
# 平滑度。它不对地形做任何假设，所以稳；但它回答不了"再平滑一点会不会更准"。
# 交叉验证直接回答这个问题：对一组候选 λ 各做一次空间分块 K 折，取留出点
# RMSE 最小的那个。在光滑、噪声主导的数据上它通常选得比残差判据大（测点噪声
# 不该被画成地形）；在地形粗糙、测点很准的数据上则选得更小。
#
# 代价是每评估一个 λ 要解 K 次，所以候选点不能太多：先 8 个点粗扫（每 decade
# 一个）定出包含极小值的两格区间，再在该区间内做 5 轮黄金分割细化（区间缩到
# 0.18 decade，λ 分辨率约 ±25%——远小于会让人看出差别的 2~4 倍）。
#
# 选 λ 的块边长取 1 倍点距，比报告精度用的 2 倍小——这不是随手定的。交叉验证
# 最小化的是"留出点上的误差"，留出点离最近训练点多远，就等于在为"离测点多远
# 的位置"优化曲面：块 2 倍点距时留出点离训练点约 1.5~2 个点距，比图上一般位置
# （约 0.5~1 个点距）更远，于是它奖励把分辨不了的起伏抹平，在地形粗糙的数据上
# 系统性地选得过大。用解析真面做过对拍（对整张图的对真值 RMSE，10 个场景：
# 光滑/粗糙 × 噪声 0.1~2.0）：1 倍点距选出的 λ 有 8 个距真值最优 ≤2.2%（余下
# 两个差 2.2% 与 10%），与残差判据相比最差仅差 0.3%，光滑、高噪声时对真值 RMSE
# 低 12%~63%；2 倍点距在粗糙面上最多差 9%，多数场景不如残差判据。光滑面上
# 20/60/120 m 像元选出同一个 λ（残差判据则随像元变化），归一化在这里也成立。
# 报告精度则相反，要回答"没测过的地方多准"，2 倍点距才是保守、诚实的口径。
#
# 与报告用的交叉验证的关系：λ 由交叉验证选出后，报告必须"嵌套"——每折内部
# 只用训练点重新选 λ，否则选出来的 λ 已经看过留出点，报告的误差偏乐观。
# 嵌套报告里各折选出的 λ 可能与主流程差几个量级——这不是错：对解析真面验证，
# 少三分之一点时最优 λ 本身就从 1e4 变成 3e6（起伏不再可分辨），而交叉验证
# 的选择与真值最优一致（6 种情形全部命中）。算法层在相差 10 倍以上时会提示。
# ----------------------------------------------------------------------------
CV_LAM_COARSE = 8              # 粗扫点数（覆盖 AUTO_LAM_RANGE 的 7 个 decade）
CV_LAM_REFINE = 5              # 黄金分割细化轮数
CV_LAM_BLOCK_RATIO = 1.0       # 选 λ 的自动块边长 = 1 × 点距 D（见上）


def _minimize_log_golden(f, lo: float, hi: float,
                         n_coarse: int = CV_LAM_COARSE,
                         n_refine: int = CV_LAM_REFINE
                         ) -> tuple[float, float, str, list]:
    """在 [lo, hi] 上找 f(λ) 的极小值（λ 取对数后等距）。

    先 n_coarse 个点粗扫；极小值在内部时，在其两侧邻点构成的区间内做
    n_refine 轮黄金分割细化。返回 (λ_best, f_best, status, evals)：
    evals 是按实际评估顺序的 [(λ, f)]；status 为 'ok'（内部极小）或
    '低'/'高'（在搜索边界取到最小，未细化）。无随机数，结果可复现。
    """
    ts = np.linspace(np.log10(lo), np.log10(hi), n_coarse)
    evals = []
    for i, t in enumerate(ts):
        # 两端精确取 lo / hi（10**log10(lo) 会差一个 ulp），边界结果才好打印
        lam = lo if i == 0 else (hi if i == n_coarse - 1 else 10.0 ** t)
        evals.append((lam, float(f(lam))))
    i = int(np.argmin([v for _, v in evals]))
    if i == 0 or i == n_coarse - 1:
        return evals[i][0], evals[i][1], ('低' if i == 0 else '高'), evals

    a, b = ts[i - 1], ts[i + 1]
    gr = (np.sqrt(5.0) - 1.0) / 2.0
    c = b - gr * (b - a)
    d = a + gr * (b - a)
    fc = float(f(10.0 ** c))
    evals.append((10.0 ** c, fc))
    fd = float(f(10.0 ** d))
    evals.append((10.0 ** d, fd))
    for _ in range(n_refine):
        if fc <= fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = float(f(10.0 ** c))
            evals.append((10.0 ** c, fc))
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = float(f(10.0 ** d))
            evals.append((10.0 ** d, fd))
    # 粗扫点一起参与比较：细化区间是按粗扫极小值定的，不该丢掉它
    lam_best, f_best = min(evals, key=lambda e: e[1])
    return lam_best, f_best, 'ok', evals


def _fold_problem(g: GridSpec, px, py, pz, folds: np.ndarray, f: int,
                  cc: Constraints | None = None):
    """装配第 f 折：(训练约束, 训练点数, 留出点插值矩阵, 留出点索引, 留出点观测)。

    训练约束与留出点插值矩阵都与 λ 无关，装配一次可供多个 λ 复用。
    该折不可用（没有留出点 / 训练点太少 / 留出点全在格网外）时返回 None。
    """
    test = folds == f
    train = ~test
    if not test.any() or int(train.sum()) < 4:
        return None
    cons = points_to_constraints(g, px[train], py[train], pz[train], weight=1.0)
    m_pts = cons.m
    if cc is not None and cc.m:
        cons = merge_constraints(cons, cc)
    idx = np.flatnonzero(test)[_bilinear(g, px[test], py[test])[4]]
    if idx.size == 0:
        return None
    pc = _constraints_on(g, px[idx], py[idx], pz[idx], np.ones(idx.size))
    A_te = sp.csr_matrix((pc.vals, (pc.rows, pc.cols)), shape=(pc.m, g.n))
    return cons, m_pts, A_te, idx, pz[idx]


def select_lambda_cv(bounds, cell: float, px, py, pz,
                     contours: tuple[list, np.ndarray, float] | None = None,
                     k: int = CV_FOLDS_DEFAULT, block: float | None = None,
                     n_max_cal: int = CAL_NODES,
                     lam_range: tuple[float, float] = AUTO_LAM_RANGE,
                     extra_lams=None, progress=None, cancel=None
                     ) -> tuple[float | None, dict]:
    """用空间分块 K 折交叉验证选 λ：留出点 RMSE 最小的候选值。返回 (λ, info)。

    在抽稀的标定格网（≤ n_max_cal 节点）上评估，与 auto_lambda 同一思路：
    λ 已按像元归一化，选出的值可直接用于原格网。各折的训练约束只装配一次，
    之后每评估一个 λ 只需 K 次求解。等高线（给定的话）各折都保留。

    info 含：lam, rmse（选定 λ 的留出点 RMSE）, status（'ok' 或 '低'/'高'）,
    k, block, n_test, cell_cal, n_cal, path（按评估顺序的 [(λ, RMSE)]）,
    n_evals, extra（extra_lams 的评估结果 [(λ, RMSE)]，供对照）。
    block 为 None/0 时取 1 倍点距（CV_LAM_BLOCK_RATIO，理由见本段注释）。
    分不出 ≥2 个空间块时返回 (None, {'status': 'fallback', 'reason': …})。
    progress(frac) 按评估次数推进；cancel() 为 True 时抛 RuntimeError("用户取消。")。
    """
    px = np.asarray(px, float).ravel()
    py = np.asarray(py, float).ravel()
    pz = np.asarray(pz, float).ravel()
    split = spatial_folds(px, py, k, block, auto_ratio=CV_LAM_BLOCK_RATIO)
    if split is None:
        return None, {'status': 'fallback',
                      'reason': '所有高程点落在同一个空间块内，无法分折'}
    folds, k_eff, block_eff = split
    g_cal = _calibration_grid(bounds, cell, 0.0, n_max_cal)   # bounds 已含外扩

    cc = None
    if contours is not None:
        coords_list, z_list, cw = contours
        cc = contours_to_constraints(g_cal, coords_list, z_list, weight=cw)

    problems = [p for p in (_fold_problem(g_cal, px, py, pz, folds, f, cc)
                            for f in range(k_eff)) if p is not None]
    if not problems:
        return None, {'status': 'fallback', 'reason': '留出点全部落在格网之外'}
    n_te = int(sum(p[4].size for p in problems))

    def cv_rmse(lam: float) -> float:
        sse = 0.0
        for cons, _, A_te, _, obs in problems:
            if cancel is not None and cancel():
                raise RuntimeError("用户取消。")
            z = solve_variational(g_cal, cons, lam=lam)
            e = np.asarray(A_te @ z, dtype=np.float64).ravel() - obs
            sse += float(np.sum(e ** 2))
        return float(np.sqrt(sse / n_te))

    n_max = CV_LAM_COARSE + 2 + CV_LAM_REFINE + len(extra_lams or [])
    count = {"n": 0}

    def f(lam: float) -> float:
        v = cv_rmse(lam)
        count["n"] += 1
        if progress is not None:
            progress(min(count["n"] / float(n_max), 1.0))
        return v

    lam_best, rmse_best, status, evals = _minimize_log_golden(f, *lam_range)
    extra = [(float(lam_x), cv_rmse(float(lam_x))) for lam_x in (extra_lams or [])]
    if progress is not None:
        progress(1.0)
    return float(lam_best), {
        'lam': float(lam_best), 'rmse': float(rmse_best), 'status': status,
        'k': k_eff, 'block': block_eff, 'n_test': n_te,
        'cell_cal': float(g_cal.cell), 'n_cal': int(g_cal.n),
        'path': evals, 'n_evals': len(evals), 'extra': extra,
    }


def _idw_init(g: GridSpec, cons: Constraints, p: float = 2.0) -> np.ndarray:
    """用少量近邻 IDW 给 CG 一个初值。观测很多时抽样控制成本。"""
    from scipy.spatial import cKDTree

    # 每条观测取权重最大的节点作为其近似位置
    best: dict[int, tuple[int, float]] = {}
    for r, c, w in zip(cons.rows, cons.cols, cons.vals):
        if r not in best or w > best[r][1]:
            best[r] = (c, w)
    rows_sorted = np.array(sorted(best))
    ks = np.array([best[r][0] for r in rows_sorted])
    obs = cons.obs[rows_sorted]
    ox = g.x_left + (ks % g.nx) * g.cell
    oy = g.y_top - (ks // g.nx) * g.cell

    m = ks.size
    if m > 400:
        idx = np.linspace(0, m - 1, 400).astype(int)
        ox, oy, obs = ox[idx], oy[idx], obs[idx]

    X, Y = g.node_xy()
    q = np.column_stack([X.ravel(), Y.ravel()])
    tree = cKDTree(np.column_stack([ox, oy]))
    # k = 1 时 scipy 返回一维数组，后面按 axis=1 聚合会抛 AxisError，
    # 所以统一补成二维（只有 1 条观测时才会命中）。
    k = int(min(8, max(1, obs.size)))

    # 大格网先按步长抽样查询，再双线性放大，避免一次性申请巨大数组
    nq = q.shape[0]
    stride = max(1, int(np.ceil(np.sqrt(nq / 250_000))))
    if stride > 1:
        gx = q.reshape(g.ny, g.nx, 2)[::stride, ::stride]
        sub = gx.reshape(-1, 2)
        d, j = tree.query(sub, k=k)
        if d.ndim == 1:
            d, j = d[:, None], j[:, None]
        d = np.maximum(d, 1e-6)
        wgt = 1.0 / d ** p
        zs = ((wgt * obs[j]).sum(axis=1) / wgt.sum(axis=1)).reshape(gx.shape[:2])
        # 用最近邻放大回全分辨率
        ri = np.clip((np.arange(g.ny) / stride).astype(int), 0, zs.shape[0] - 1)
        ci = np.clip((np.arange(g.nx) / stride).astype(int), 0, zs.shape[1] - 1)
        z0 = zs[np.ix_(ri, ci)].ravel()
    else:
        d, j = tree.query(q, k=k)
        if d.ndim == 1:
            d, j = d[:, None], j[:, None]
        d = np.maximum(d, 1e-6)
        wgt = 1.0 / d ** p
        z0 = (wgt * obs[j]).sum(axis=1) / wgt.sum(axis=1)
    return np.nan_to_num(z0, nan=float(np.median(obs)))


# ----------------------------------------------------------------------------
# 后处理：洼地
# ----------------------------------------------------------------------------
_NB8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def pit_count(z: np.ndarray, mask: np.ndarray) -> int:
    """8 邻域闭合洼地计数（2D 数组，行=ny）。

    判据：没有任何更低的邻居，且至少有一个更高的邻居。
    后半句用于排除平坦区——否则一片平地（水库水面、填平后的盆地底）
    会被算成成千上万个“洼地”，这个数字就失去意义了。
    """
    ny, nx = z.shape
    if ny < 3 or nx < 3:
        return 0
    inner = np.zeros_like(z, dtype=bool)
    inner[1:-1, 1:-1] = True
    inner &= mask
    lower = np.zeros_like(z, dtype=bool)
    higher = np.zeros_like(z, dtype=bool)
    zc = z[1:-1, 1:-1]
    for dr, dc in _NB8:
        nz = z[1 + dr:ny - 1 + dr, 1 + dc:nx - 1 + dc]
        nm = mask[1 + dr:ny - 1 + dr, 1 + dc:nx - 1 + dc]
        lower[1:-1, 1:-1] |= nm & (nz < zc)
        higher[1:-1, 1:-1] |= nm & (nz > zc)
    return int(np.count_nonzero(inner & ~lower & higher))


SINK_MODE_KEYS = ("none", "shallow", "all")   # 与算法层下拉框顺序一致


def apply_sinks(z2d: np.ndarray, mask: np.ndarray, mode: str = "shallow",
                shallow_depth: float = 0.6) -> tuple[np.ndarray, int, int]:
    """填洼 + 前后洼地计数，返回 (z2d, 处理前洼地数, 处理后洼地数)。"""
    if mode not in SINK_MODE_KEYS:
        raise ValueError(f"未知洼地模式: {mode}")
    p0 = pit_count(z2d, mask)
    zf = postprocess(z2d, mask, mode=mode, shallow_depth=shallow_depth)
    return zf, p0, pit_count(zf, mask)


def postprocess(z2d: np.ndarray, mask: np.ndarray, mode: str = "shallow",
                shallow_depth: float = 0.6) -> np.ndarray:
    """洼地处理三模式：
    none     原样返回
    shallow  只填深度 < shallow_depth 的浅洼（默认 0.6 m）
    all      priority-flood 全填平
    返回处理后的 2D 数组（新数组）。
    """
    if mode == "none":
        return z2d.copy()
    zf = _priority_flood(z2d, mask)
    if mode == "all":
        return zf
    if mode == "shallow":
        return np.where((zf - z2d) < shallow_depth, zf, z2d)
    raise ValueError(f"未知洼地模式: {mode}")


def _priority_flood(z2d: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ny, nx = z2d.shape
    zf = z2d.astype(np.float64).copy()
    seen = ~mask.copy()
    heap = []
    for r in range(ny):
        for c in range(nx):
            if mask[r, c] and any(
                    r + dr < 0 or r + dr >= ny or c + dc < 0 or c + dc >= nx
                    or not mask[r + dr, c + dc] for dr, dc in _NB8):
                seen[r, c] = True
                heapq.heappush(heap, (zf[r, c], r, c))
    while heap:
        v, r, c = heapq.heappop(heap)
        for dr, dc in _NB8:
            rr, cc = r + dr, c + dc
            if 0 <= rr < ny and 0 <= cc < nx and mask[rr, cc] and not seen[rr, cc]:
                seen[rr, cc] = True
                if zf[rr, cc] <= v:
                    zf[rr, cc] = v + 1e-3
                heapq.heappush(heap, (zf[rr, cc], rr, cc))
    return zf


# ----------------------------------------------------------------------------
# 诊断量（给日志用，与 UI 无关）
# ----------------------------------------------------------------------------
def residual_rms(cons: Constraints, z, n_points: int | None = None) -> tuple[float, float]:
    """返回 (全部约束的残差 RMS, 仅高程点的残差 RMS)。

    含等高线时两者不同：λ 的标定判据只看高程点，因此单独给出。
    """
    z = np.asarray(z, float).ravel()
    A = sp.csr_matrix((cons.vals, (cons.rows, cons.cols)),
                      shape=(cons.m, z.size))
    r = np.asarray(A @ z, dtype=np.float64) - cons.obs
    rms_all = float(np.sqrt(np.mean(r ** 2))) if r.size else 0.0
    k = cons.m if n_points is None else int(min(n_points, cons.m))
    rms_pts = float(np.sqrt(np.mean(r[:k] ** 2))) if k else rms_all
    return rms_all, rms_pts


def contour_length_estimate(g: GridSpec, z2d: np.ndarray, mask: np.ndarray,
                            intervals=(5.0, 10.0)) -> tuple[dict, float]:
    """按 L(Δ) ≈ ∬|∇z| dA / Δ 预估等高线总长（m），返回 ({间隔: 长度m}, 面积km²)。

    连续曲面上这个式子精确（余面积公式），但它不含栅格锯齿，所以粗像元时
    实际出线会比估计长 5%~10%；够用作"是不是在追噪声"的粗判据。
    """
    gy, gx = np.gradient(np.where(mask, z2d, np.nan), g.cell)
    slope_sum = float(np.nansum(np.hypot(gx, gy)[mask])) * g.cell ** 2
    _, area_km2 = mask_area(mask, g.cell)
    return ({float(iv): slope_sum / float(iv) for iv in intervals}, area_km2)
