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
    "postprocess", "pit_count",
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
              n_probe_min: int = 2) -> float | None:
    """自动像元：按面积与点距各算一个候选，取更细的那个。

    - 按面积：√(面积 / target_pixels) —— 控制出图规模，保证不"一块一块的"；
    - 按点距：最近邻间距（60 分位）的一半 —— 点密时别浪费数据。
    点数 < n_probe_min 时没有点距可言，只用面积候选。
    """
    cell_area = cell_for_nodes(area, target_pixels)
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


def auto_lambda(bounds, cell: float, px, py, pz, margin: float = 100.0,
                n_max_cal: int = 6000, iters: int = AUTO_LAM_ITERS,
                progress=None) -> tuple[float, dict]:
    """自动标定 λ。返回 (λ, 说明字典)。

    progress(frac) 可用于刷新进度；frac 在 0~1 之间。
    """
    minx, miny, maxx, maxy = bounds
    D, S = data_spacing_scale(px, py, pz)
    target = AUTO_TARGET_RATIO * S

    g_full = build_grid(minx, miny, maxx, maxy, cell, margin)
    factor = max(1, int(np.ceil(np.sqrt(g_full.n / float(n_max_cal)))))
    g_cal = build_grid(minx, miny, maxx, maxy, cell * factor, margin)

    cons = points_to_constraints(g_cal, px, py, pz, weight=1.0)
    A = sp.csr_matrix((cons.vals, (cons.rows, cons.cols)),
                      shape=(cons.m, g_cal.n))

    path = []
    calls = {"k": 0}
    total = 2 + iters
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
        'cell_cal': float(g_cal.cell),
        'n_cal': int(g_cal.n),
        'path': path,
    }
    return float(lam), info


def resolve_lambda(lam_in: float, bounds, cell: float, px, py, pz,
                   margin: float = 100.0, min_points: int = 10,
                   progress=None) -> tuple[float, float, dict | None]:
    """把「用户输入的 λ」解析成 (λ, λ_实效, 标定信息)。

    lam_in <= 0 时自动标定；点数少于 min_points 时用 DEFAULT_LAMBDA
    （标定不可靠，info['status'] = 'insufficient'）。
    λ_实效 = λ·(像元/REF_CELL)²，与像元大小无关。
    """
    lam_in = float(lam_in)
    if lam_in > 0:
        return lam_in, lam_in * (cell / REF_CELL) ** 2, None
    if len(np.asarray(px).ravel()) < min_points:
        lam = DEFAULT_LAMBDA
        return lam, lam * (cell / REF_CELL) ** 2, {'status': 'insufficient'}
    lam, info = auto_lambda(bounds, cell, px, py, pz,
                            margin=margin, progress=progress)
    return lam, lam * (cell / REF_CELL) ** 2, info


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
