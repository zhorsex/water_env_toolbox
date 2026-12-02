# coding=utf-8
"""插件加载与发布包的回归测试。

两件事曾经真的坏过，且都不容易被普通测试发现：

1. Plugin Builder 的模板会在主模块里 ``sys.path.insert(0, 插件目录)``。QGIS 卸载
   插件时只从 ``sys.modules`` 删除包、不清 ``sys.path``；再次加载时
   ``import water_env_toolbox`` 就会命中同目录下的 ``water_env_toolbox.py``
   （单文件），相对导入报 "attempted relative import with no known parent
   package"。这里锁住"导入不得改写 sys.path"。
2. 本地跑 lint / pytest 会在仓库里留下 ``.ruff_cache`` 之类的目录，打包脚本
   曾把它们一起打进 zip（插件库会因此警告有隐藏文件）。
"""

import importlib
import importlib.util
import sys
from pathlib import Path

import water_env_toolbox

ROOT = Path(__file__).resolve().parent.parent


def test_import_does_not_insert_plugin_dir_into_sys_path():
    """导入插件不能把插件目录塞进 sys.path，否则 QGIS 重载时会解析错模块。"""
    pkg_dir = str(Path(water_env_toolbox.__file__).resolve().parent)
    saved = sys.path[:]
    # QGIS 里插件目录本来不在 sys.path；先还原成这个初始状态
    sys.path[:] = [p for p in sys.path if p != pkg_dir]
    try:
        sys.modules.pop("water_env_toolbox.water_env_toolbox", None)
        importlib.import_module("water_env_toolbox.water_env_toolbox")
        assert pkg_dir not in sys.path, (
            "导入插件不能把插件目录加进 sys.path：QGIS 重载插件时会因此把 "
            "water_env_toolbox.py 当成顶层模块，相对导入失败")
    finally:
        sys.path[:] = saved


def test_package_includes_init_and_excludes_caches():
    """发布包必须含 __init__.py（QGIS 靠它当包加载），且不含本地缓存。"""
    spec = importlib.util.spec_from_file_location(
        "_make_package_for_test", ROOT / "tools" / "make_package.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rels = [rel.as_posix() for _, rel in module.iter_files()]
    assert "__init__.py" in rels
    assert "metadata.txt" in rels
    assert not [r for r in rels if "__pycache__" in r or ".ruff_cache" in r
                or ".pytest_cache" in r or ".qgis-settings" in r], rels
