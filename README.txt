水环工具箱 · Water & Environment Toolbox
========================================

面向水文、水资源与环境分析的 QGIS 处理工具集。所有工具集中在
「处理工具箱 → 水环工具箱」下。

工具
----
  地形转栅格 / Topo to Raster   —— 点或等高线 → 连续 DEM（ANUDEM 内核）
  算法 ID：topo_tools:topo_to_raster

安装
----
1. 把整个 water_env_toolbox 目录复制到 QGIS 插件目录：
      C:/Users/<你>/AppData/Roaming/QGIS/QGIS4/profiles/default/python/plugins/
2. 插件菜单 → 管理并安装插件 → 已安装 → 勾选「水环工具箱」。
3. 工具出现在「处理工具箱 → 水环工具箱 → 地形转栅格」。

注意：如果装过旧的 topo_to_raster 目录，请先删掉再装这一版。两边的
provider id 都是 topo_tools，同时启用会报 Provider topo_tools already
registered。算法 ID 未变，旧模型和脚本可以继续用。

依赖
----
QGIS 自带 numpy / scipy / GDAL(osgeo)，无需额外安装。
可选：格网超过 6 万节点时装 pyamg 可明显加速（不装会自动降级为
ILU 预条件共轭梯度，不影响结果）。

开发
----
  python test/test_core_mask.py        # 掩膜
  python test/test_core_tiling.py      # 分块阈值
  python test/test_core_contours.py    # 等高线权重
  python test/test_core_autocell.py    # 自动像元（含等高线间距）
  python test/test_toolbox_metadata.py # 文案与注册表一致性
  # 端到端（需 pytest-qgis）：test_contours_only_algorithm.py 纯等高线出图

加新工具：在 toolbox.py 的 TOOLS 里加一条 → 在 provider 的 _ALGORITHMS
里加一行映射 → 运行 python tools/gen_metadata.py 更新 metadata 与 README。

完整说明见 README.md 与工具内的「帮助」面板。
