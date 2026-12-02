"""水环工具箱 · 工具注册表（文案的单一事实来源）。

这里集中维护两样东西：

1. 工具箱本身的名称与定位；
2. 每个工具的 id、中英文名、摘要、已知差异。

`metadata.txt`、`README.md`、provider 的显示名都由本文件生成
（`tools/gen_metadata.py`），加新工具时只改 `TOOLS`，再跑一次脚本即可，
不必在好几处手工同步。`test/test_toolbox_metadata.py` 会检查是否漂移。

排版规则（写新工具时照抄）：

    N. 中文名 / English Name
       中文：≤120 字，输入 → 输出 + 一句技术特点
       EN:   ≤90 词
       已知差异：（可选）
       算法 ID：provider:algorithm

详细说明不进 here 的摘要，写进各自的 `help/index.html`。
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# 工具箱
# ---------------------------------------------------------------------------
# provider id 是硬契约：模型、脚本、历史记录里写的是 "topo_tools:<alg>"，
# 一旦改动，用户已有的模型会全部失效。显示名可以随便改，这个不能。
PROVIDER_ID = 'topo_tools'

NAME_ZH = '水环工具箱'
NAME_EN = 'Water & Environment Toolbox'

TAGLINE_ZH = '面向水文、水资源与环境分析的 QGIS 处理工具集。'
TAGLINE_EN = 'QGIS processing tools for hydrology, water resources and environment.'

HINT_ZH = ('全部工具集中在「处理工具箱 → 水环工具箱」下，'
           '统一参数风格、运行日志与中文帮助。')

AUTHOR = '张浩然'
LICENSE = 'GPL-2.0'
CATEGORY = 'Raster'      # plugins.qgis.org 只认 Raster/Vector/Database/Mesh/Web

# ---------------------------------------------------------------------------
# 外链（plugins.qgis.org 上传时会逐个访问，必须是公网可达的合法 URL）
# ---------------------------------------------------------------------------
# repository 是**必填**项，且必须能打开；tracker / homepage 可留空，
# 留空就不写进 metadata.txt，免得校验时报 "could not reach the link"。
# 换成自己的仓库后跑一次 python tools/gen_metadata.py 即可同步。
REPOSITORY = 'https://github.com/zhorsex/water_env_toolbox'
TRACKER = 'https://github.com/zhorsex/water_env_toolbox/issues'
HOMEPAGE = REPOSITORY    # plugins.qgis.org 不允许 homepage 为空，指向仓库即可


# ---------------------------------------------------------------------------
# 工具清单
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ToolInfo:
    """一个工具的全部展示文案。"""

    alg_id: str          # QgsProcessingAlgorithm.name()，构成 <provider>:<alg_id>
    name_zh: str
    name_en: str
    brief_zh: str        # 插件列表里那一行摘要用的一句话（≤30 字）
    summary_zh: str      # about 里的中文摘要（≤120 字）
    summary_en: str      # about 里的英文摘要（≤90 词）
    limits_zh: str = ''  # 已知差异 / 未实现项，没有就留空
    limits_en: str = ''


TOOLS: tuple[ToolInfo, ...] = (
    ToolInfo(
        alg_id='topo_to_raster',
        name_zh='地形转栅格',
        name_en='Topo to Raster',
        brief_zh='点或等高线→连续 DEM，ANUDEM 内核',
        summary_zh=(
            '由高程点或等高线（可加边界）生成连续 DEM，两者至少一项；'
            'ANUDEM 变分内核，λ 与像元自动标定，稀疏区自动外推、可填浅洼，'
            '支持交叉验证。'
        ),
        summary_en=(
            'Builds a continuous DEM from spot heights or contour lines '
            '(optionally with a boundary polygon); at least one input is '
            'required, and contours alone are supported. Same variational '
            'kernel as ArcGIS Topo to Raster (ANUDEM): data fidelity plus a '
            'thin-plate curvature penalty, finite differences on a regular '
            'grid, sparse solver. Lambda and cell size are calibrated '
            'automatically; sparse areas and zones outside the boundary are '
            'extrapolated; shallow sinks can be filled. Accuracy can be '
            'estimated by spatial cross-validation.'
        ),
        limits_zh=(
            '未实现 drainage enforcement（河流线约束、伪洼地消除），'
            '输入仅支持点、等高线、边界三类；'
            '需要水文一致性请选「全部填平」或另跑填洼。'
        ),
        limits_en=(
            'No drainage enforcement (stream-line constraints / sink removal); '
            'inputs limited to points, contours and a boundary.'
        ),
    ),
)


# ---------------------------------------------------------------------------
# 渲染
# ---------------------------------------------------------------------------
def provider_long_name() -> str:
    """Processing 选项里显示的 provider 全称（带英文名与工具数）。"""
    return f'{NAME_ZH} · {NAME_EN}（{len(TOOLS)} 个工具）'


def description_text() -> str:
    """metadata.txt 的 description：一行，出现在插件管理器列表里。"""
    items = '；'.join(
        f'{t.name_zh} / {t.name_en}（{t.brief_zh}）' for t in TOOLS)
    return (f'{NAME_ZH}（{NAME_EN}）：{TAGLINE_ZH}'
            f'当前含 {len(TOOLS)} 个工具——{items}。')


def about_text(version: str = '') -> str:
    """metadata.txt 的 about：多行文本。

    写成 INI 的多行值（首行跟在 about= 后，其余行缩进 4 空格）。
    QGIS 插件管理器用 configparser 读取，续行会拼成真正的换行；
    注意**不能出现空行**（旧版 configparser 会在空行处截断取值），
    所以用「·」当项目符号、留着视觉层次。
    """
    lines = [
        f'{NAME_ZH}（{NAME_EN}）｜{TAGLINE_ZH}',
        HINT_ZH,
        f'本版工具 {len(TOOLS)} 个：',
    ]
    for i, t in enumerate(TOOLS, 1):
        lines.append(f'{i}. {t.name_zh} / {t.name_en} —— {t.brief_zh}')
        lines.append(f'· 中文：{t.summary_zh}')
        lines.append(f'· EN: {t.summary_en}')
        if t.limits_zh:
            lines.append(f'· 已知差异：{t.limits_zh}')
        if t.limits_en:
            lines.append(f'· Known limits: {t.limits_en}')
        lines.append(f'· 算法 ID：{PROVIDER_ID}:{t.alg_id}')
    tail = f'版本 {version} ｜ 作者 {AUTHOR} ｜ {LICENSE}' if version else \
        f'作者 {AUTHOR} ｜ {LICENSE}'
    lines.append(tail)
    return '\n'.join(lines)


def readme_index() -> str:
    """README / help 里的工具索引段（Markdown）。"""
    out = ['| 工具 | 说明 | 算法 ID |', '|---|---|---|']
    for t in TOOLS:
        out.append(f'| {t.name_zh} / {t.name_en} | {t.brief_zh} | '
                   f'`{PROVIDER_ID}:{t.alg_id}` |')
    return '\n'.join(out)
