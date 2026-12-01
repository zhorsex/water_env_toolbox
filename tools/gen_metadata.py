# -*- coding: utf-8 -*-
"""从 toolbox.TOOLS 生成 metadata.txt 与 README 里的工具清单。

为什么要有这个脚本：`metadata.txt` 是纯静态文件，QGIS 不会运行时生成它，
而工具清单同时出现在 metadata 的 description/about、README、help 三处。
手改必然漂移，所以统一由本脚本从注册表生成，`test/test_toolbox_metadata.py`
会检查磁盘内容与注册表是否一致。

用法：

    python tools/gen_metadata.py           # 就地生成
    python tools/gen_metadata.py --check   # 只检查，不一致时退出码 1

关于 metadata 的多行值（踩过一次坑，记在这里）：
QGIS 插件管理器读 metadata.txt 用的是 **configparser**（`qgis/utils.py`
的 `findPlugins()`），不是 QSettings。所以：
  * 续行（缩进 4 空格）会被拼成真正的换行 —— 这是正确写法；
  * 不能写空行，旧版 configparser 会在空行处把值截断；
  * 写 `\\n` 字面不会变成换行，只会原样显示成两个字符。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import toolbox  # noqa: E402

METADATA = ROOT / 'metadata.txt'
README = ROOT / 'README.md'

BEGIN = '<!-- BEGIN TOOLS -->'
END = '<!-- END TOOLS -->'

INDENT = '    '


def _version() -> str:
    text = METADATA.read_text(encoding='utf-8')
    m = re.search(r'^version=(.+)$', text, re.MULTILINE)
    return m.group(1).strip() if m else ''


def _replace_key(text: str, key: str, value: str | None) -> str:
    """把 key= 及其续行整体换成 value；value 为 None 时整行删掉。

    value 可含换行，续行自动缩进 4 空格。
    """
    if value is None:
        block: list[str] = []
    else:
        lines = value.split('\n')
        block = [f'{key}={lines[0]}'] + [INDENT + ln for ln in lines[1:]]

    src = text.split('\n')
    out: list[str] = []
    i = 0
    replaced = False
    while i < len(src):
        if src[i].startswith(f'{key}='):
            out.extend(block)
            i += 1
            # 跳过原来的续行（缩进且非空）
            while i < len(src) and src[i][:1] in (' ', '\t') and src[i].strip():
                i += 1
            replaced = True
            continue
        out.append(src[i])
        i += 1
    if not replaced:
        raise SystemExit(f'metadata.txt 里找不到 {key}= 这一行')
    return '\n'.join(out)


def render_metadata(text: str) -> str:
    """重写 description= / about= / 外链 / 分类，其余内容原样保留。"""
    text = _replace_key(text, 'description', toolbox.description_text())
    text = _replace_key(text, 'about', toolbox.about_text(_version()))
    for key in ('tracker', 'repository', 'homepage'):
        val = getattr(toolbox, key.upper())
        # 空的外链不能写成 "homepage="——插件库会报
        # "Please provide valid url link for ... homepage"；直接不写这一行
        text = _replace_key(text, key, val or None)
    text = _replace_key(text, 'category', toolbox.CATEGORY)
    return text


def render_readme(text: str) -> str:
    """替换 README 里 <!-- BEGIN TOOLS --> 与 <!-- END TOOLS --> 之间的一段。"""
    if BEGIN not in text or END not in text:
        return text
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    return f'{head}{BEGIN}\n{toolbox.readme_index()}\n{END}{tail}'


def main(argv: list[str]) -> int:
    check = '--check' in argv

    old_md = METADATA.read_text(encoding='utf-8')
    new_md = render_metadata(old_md)

    changed = []
    if new_md != old_md:
        changed.append(METADATA.name)
        if not check:
            METADATA.write_text(new_md, encoding='utf-8')

    if README.exists():
        old_rm = README.read_text(encoding='utf-8')
        new_rm = render_readme(old_rm)
        if new_rm != old_rm:
            changed.append(README.name)
            if not check:
                README.write_text(new_rm, encoding='utf-8')

    if check:
        if changed:
            print('以下文件与 toolbox.TOOLS 不一致：' + '、'.join(changed))
            print('请运行：python tools/gen_metadata.py')
            return 1
        print('metadata.txt / README.md 与 toolbox.TOOLS 一致。')
        return 0

    print('已更新：' + ('、'.join(changed) if changed else '无变化'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
