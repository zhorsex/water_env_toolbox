# -*- coding: utf-8 -*-
"""上传 plugins.qgis.org 之前的本地自检。

服务器那边的报错很笼统（"There were errors reading plugin package"），
本地先把能查的都查掉：压缩包结构、必填字段、外链可达性、HTML 混入、
分类取值、布尔标志、图标与许可证。

用法：

    python tools/check_metadata.py                     # 只查当前目录
    python tools/check_metadata.py dist/xxx.zip        # 查发布包（连结构一起查）

退出码 0 = 通过（可能有警告），1 = 有错误。
"""

from __future__ import annotations

import configparser
import re
import sys
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

REQUIRED = [
    'name', 'description', 'about', 'version', 'qgisMinimumVersion',
    'author', 'email', 'repository', 'license',
]
URL_KEYS = ['repository', 'tracker', 'homepage']
CATEGORIES = {'Raster', 'Vector', 'Database', 'Mesh', 'Web'}
HTML_RE = re.compile(r'<\s*/?\s*[a-zA-Z][^>]*>')


class Report:
    def __init__(self) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []

    def error(self, msg: str) -> None:
        self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)

    def show(self) -> None:
        for m in self.errors:
            print('  [错误] ' + m)
        for m in self.warnings:
            print('  [警告] ' + m)
        print(f'\n错误 {len(self.errors)} 个，警告 {len(self.warnings)} 个。')


def parse_metadata(text: str) -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None)
    parser.read_string(text)
    return parser


def check_urls(cfg, rep: Report, reachable: bool = True) -> None:
    for key in URL_KEYS:
        val = (cfg.get('general', key, fallback='') or '').strip()
        if not val:
            # 留空是允许的（repository 为空已由 check_fields 报过）；
            # 空值不会触发服务器的链接检查
            continue
        elif not re.match(r'^https?://[^\s]+$', val):
            rep.error(f'{key}={val!r} 不是合法 URL（不能含空格，要以 http(s):// 开头）')
            continue
        elif reachable:
            status, detail = _reachable(val)
            if status == 'bad':
                rep.error(f'{key}={val} 打不开：{detail}。'
                          '插件库会逐个访问这三个链接，必须是公网可访问页面')
            elif status == 'unknown':
                rep.warn(f'{key}={val} 本机网络访问不了（{detail}），未验证；'
                         '请自己在浏览器里确认能打开')


def _reachable(url: str, timeout: float = 10.0) -> tuple[str, str]:
    """返回 (状态, 说明)。状态：ok / bad（明确打不开）/ unknown（本机网络不通）。"""
    req = urllib.request.Request(
        url, method='GET',
        headers={'User-Agent': 'qgis-plugin-precheck/1.0'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return ('ok' if 200 <= r.status < 400 else 'bad'), f'HTTP {r.status}'
    except urllib.error.HTTPError as exc:
        return 'bad', f'HTTP {exc.code}'
    except urllib.error.URLError as exc:
        reason = str(getattr(exc, 'reason', exc))
        if any(k in reason for k in ('Tunnel', 'getaddrinfo', 'timed out',
                                     'Temporary failure', 'Name or service')):
            return 'unknown', reason
        return 'bad', reason
    except Exception as exc:                     # noqa: BLE001
        return 'unknown', f'{type(exc).__name__}: {exc}'


def check_fields(cfg, rep: Report) -> None:
    if not cfg.has_section('general'):
        rep.error('metadata.txt 缺少 [general] 段')
        return
    for key in REQUIRED:
        if not (cfg.get('general', key, fallback='') or '').strip():
            rep.error(f'必填字段 {key} 为空')

    ver = cfg.get('general', 'version', fallback='')
    if ver and not re.match(r'^\d+(\.\d+)+', ver.strip()):
        rep.warn(f'version={ver!r} 不是点分版本号（建议 0.7.0 这种）')

    for key in ('description', 'about', 'changelog'):
        val = cfg.get('general', key, fallback='')
        if HTML_RE.search(val):
            rep.error(f'{key} 里含 HTML 标签，插件库明令禁止（纯文本）')

    cat = (cfg.get('general', 'category', fallback='') or '').strip()
    if cat and cat not in CATEGORIES:
        rep.error(f'category={cat!r} 不是允许值，只能是 '
                  + '/'.join(sorted(CATEGORIES)))

    for key in ('experimental', 'deprecated', 'server'):
        val = (cfg.get('general', key, fallback='') or '').strip().lower()
        if val and val not in ('true', 'false'):
            rep.error(f'{key} 必须是 True/False，当前是 {val!r}')

    lo = cfg.get('general', 'qgisMinimumVersion', fallback='')
    hi = cfg.get('general', 'qgisMaximumVersion', fallback='')
    if lo and hi and _ver(hi) < _ver(lo):
        rep.error(f'qgisMaximumVersion({hi}) 小于 qgisMinimumVersion({lo})')

    ex = (cfg.get('general', 'experimental', fallback='') or '').strip().lower()
    if ex == 'true':
        rep.warn('experimental=True：上传表单里的 Experimental 勾选框必须**勾上**，'
                 '否则会报 flag 不匹配')
    else:
        rep.warn('experimental=False：上传表单里的 Experimental 勾选框必须**不勾**')


def _ver(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r'\d+', v)[:3])


def check_dir(path: Path, rep: Report) -> None:
    meta = path / 'metadata.txt'
    if not meta.exists():
        rep.error(f'{path} 下没有 metadata.txt')
        return
    if not (path / '__init__.py').exists():
        rep.error('缺少 __init__.py（QGIS 入口）')

    cfg = parse_metadata(meta.read_text(encoding='utf-8'))
    check_fields(cfg, rep)
    check_urls(cfg, rep)

    icon = cfg.get('general', 'icon', fallback='')
    if icon and not (path / icon).exists():
        rep.error(f'icon={icon} 指向的文件不存在')
    if not (path / 'LICENSE').exists():
        rep.error('根目录缺少 LICENSE（上传到插件库必须有许可证文件）')

    stubs = [p for p in path.rglob('__pycache__')]
    if stubs:
        rep.warn(f'有 {len(stubs)} 个 __pycache__ 目录，打包时会被排除')


def check_zip(zip_path: Path, rep: Report) -> None:
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()

    tops = {n.split('/')[0] for n in names if n.strip()}
    if len(tops) != 1:
        rep.error(f'压缩包根下应当只有一个插件目录，实际有：{sorted(tops)}')
        return
    top = tops.pop()
    if f'{top}/metadata.txt' not in names or f'{top}/__init__.py' not in names:
        rep.error(f'{top}/ 下缺少 metadata.txt 或 __init__.py，'
                  '服务器会报 "Cannot find __init__.py or metadata.txt"')
        return
    if any('__pycache__' in n or n.endswith('.pyc') for n in names):
        rep.warn('压缩包里带 __pycache__ / .pyc，建议清掉')
    if any(n.startswith('__MACOSX') or '/.' in n for n in names):
        rep.warn('压缩包里有隐藏文件或 __MACOSX，建议清掉')

    with zipfile.ZipFile(zip_path) as zf:
        text = zf.read(f'{top}/metadata.txt').decode('utf-8')
        names_in_zip = set(zf.namelist())
    cfg = parse_metadata(text)
    check_fields(cfg, rep)
    check_urls(cfg, rep)

    icon = cfg.get('general', 'icon', fallback='')
    if icon and f'{top}/{icon}' not in names_in_zip:
        rep.error(f'icon={icon} 在压缩包里找不到')
    if f'{top}/LICENSE' not in names_in_zip:
        rep.error('压缩包里缺少 LICENSE')


def main(argv: list[str]) -> int:
    target = Path(argv[0]) if argv else ROOT
    print(f'检查：{target}')
    rep = Report()
    if target.is_file() and target.suffix.lower() == '.zip':
        check_zip(target, rep)
    else:
        check_dir(target, rep)
    rep.show()
    return 1 if rep.errors else 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
