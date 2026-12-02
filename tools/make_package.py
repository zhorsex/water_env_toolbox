# -*- coding: utf-8 -*-
"""打 plugins.qgis.org 用的发布包。

产物：dist/<包名>-<版本>.zip，内部只有一个顶层目录（服务器要求）：

    water_env_toolbox/
        __init__.py  metadata.txt  *.py  icon.png  LICENSE  README.*  help/

开发用的东西（test/、tools/、Makefile、pb_tool.cfg 等）不进发布包。

用法：python tools/make_package.py
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / 'dist'
NAME = ROOT.name

EXCLUDE_DIRS = {
    'dist', 'test', 'tools', 'assets', '__pycache__', '.git', '.idea',
    # 本地跑 lint / pytest / QGIS 留下的缓存与设置，绝不能进发布包
    '.ruff_cache', '.pytest_cache', '.mypy_cache', '.qgis-settings',
}
EXCLUDE_FILES = {
    'Makefile', 'pb_tool.cfg', 'pyproject.toml', 'mypy.ini',
    'requirements-dev.txt', '.pre-commit-config.yaml', '.gitattributes',
    'README.html',
}


def version() -> str:
    text = (ROOT / 'metadata.txt').read_text(encoding='utf-8')
    return re.search(r'^version=(.+)$', text, re.MULTILINE).group(1).strip()


def iter_files():
    for p in sorted(ROOT.rglob('*')):
        rel = p.relative_to(ROOT)
        if not p.is_file():
            continue
        if any(part in EXCLUDE_DIRS for part in rel.parts[:-1]):
            continue
        if rel.parts[0] in EXCLUDE_DIRS:
            continue
        if rel.name in EXCLUDE_FILES or rel.suffix == '.pyc':
            continue
        if rel.name.startswith('.'):          # .gitignore / .gitattributes 之类
            continue
        posix = rel.as_posix()
        # help 只发布渲染好的 index.html；source/ 与构建脚本是文档构建期用的，
        # 打进包里只会给插件库的 Flake8 报告添噪声
        if (posix.startswith('help/source/')
                or posix in ('help/make.py', 'help/Makefile')):
            continue
        yield p, rel


def main() -> int:
    DIST.mkdir(exist_ok=True)
    out = DIST / f'{NAME}-{version()}.zip'
    count = 0
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as zf:
        for path, rel in iter_files():
            zf.write(path, f'{NAME}/{rel.as_posix()}')
            count += 1
    size = out.stat().st_size / 1024
    print(f'已生成 {out}（{count} 个文件，{size:.0f} KB）')
    print(f'下一步：python tools/check_metadata.py {out.as_posix()}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
