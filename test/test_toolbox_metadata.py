# coding=utf-8
"""水环工具箱：文案与注册表一致性检查（纯 python，不需要 QGIS）。

`metadata.txt` 和 README 的工具清单都是 `toolbox.TOOLS` 生成的产物，
这里确保磁盘上的内容没有被人手改后忘记重新生成。
"""

import configparser
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))

import gen_metadata  # noqa: E402
import toolbox  # noqa: E402


class TestToolboxMetadata(unittest.TestCase):
    def setUp(self):
        self.metadata = gen_metadata.METADATA.read_text(encoding='utf-8')
        parser = configparser.ConfigParser(interpolation=None)
        parser.read(gen_metadata.METADATA, encoding='utf-8')
        self.parser = parser

    def test_metadata_in_sync(self):
        self.assertEqual(
            gen_metadata.render_metadata(self.metadata), self.metadata,
            'metadata.txt 与 toolbox.TOOLS 不一致，请运行 '
            'python tools/gen_metadata.py')

    def test_readme_in_sync(self):
        readme = gen_metadata.README.read_text(encoding='utf-8')
        self.assertEqual(
            gen_metadata.render_readme(readme), readme,
            'README.md 的工具索引与 toolbox.TOOLS 不一致，请运行 '
            'python tools/gen_metadata.py')

    def test_about_is_multiline_ini_value(self):
        """QGIS 用 configparser 读 metadata：续行缩进 4 空格即为换行。"""
        lines = self.metadata.splitlines()
        idx = [i for i, ln in enumerate(lines) if ln.startswith('about=')]
        self.assertEqual(len(idx), 1, 'about 应当只有一处')
        start = idx[0]
        # 紧随其后的缩进行都是续行
        cont = []
        for ln in lines[start + 1:]:
            if not ln.strip() or ln[:1] not in (' ', '\t'):
                break
            cont.append(ln)
        self.assertGreaterEqual(len(cont), 5, 'about 的续行太少，可能被写坏了')
        for ln in cont:
            self.assertTrue(ln.startswith('    '), f'续行缩进应为 4 空格：{ln!r}')

    def test_about_has_no_blank_line_or_literal_escape(self):
        about = self.parser['general']['about']
        self.assertNotIn('\n\n', about, 'about 里不能有空行（旧版 configparser 会截断）')
        self.assertNotIn('\\n', about, 'about 里不该出现字面 \\n，直接写续行')

    def test_about_is_bilingual(self):
        about = self.parser['general']['about']
        for info in toolbox.TOOLS:
            self.assertIn(info.name_zh, about)
            self.assertIn(info.name_en, about)
            self.assertIn(f'{toolbox.PROVIDER_ID}:{info.alg_id}', about)
        self.assertIn('中文：', about)
        self.assertIn('EN: ', about)

    def test_description_single_line(self):
        desc = self.parser['general']['description']
        self.assertNotIn('\n', desc)
        self.assertIn(toolbox.NAME_ZH, desc)
        self.assertIn(toolbox.NAME_EN, desc)

    def test_alg_ids_unique_and_ascii(self):
        ids = [t.alg_id for t in toolbox.TOOLS]
        self.assertEqual(len(ids), len(set(ids)), 'alg_id 重复')
        for i in ids:
            self.assertRegex(i, r'^[a-z][a-z0-9_]*$',
                             f'算法 id 必须小写 ASCII、下划线分隔：{i}')

    def test_links_and_category_follow_toolbox(self):
        """外链与分类只在 toolbox.py 里改，metadata 由脚本同步。"""
        for key in ('repository', 'tracker', 'homepage'):
            self.assertEqual(
                self.parser['general'].get(key, ''), getattr(toolbox, key.upper()),
                f'{key} 与 toolbox.{key.upper()} 不一致，请运行 gen_metadata.py')
        self.assertEqual(self.parser['general'].get('category', ''),
                         toolbox.CATEGORY)
        repo = self.parser['general'].get('repository', '')
        if repo:
            self.assertRegex(repo, r'^https?://\S+$', 'repository 必须是合法 URL')

    def test_provider_id_is_locked(self):
        """provider id 是契约，改了就废掉用户已有模型。"""
        self.assertEqual(toolbox.PROVIDER_ID, 'topo_tools')

    def test_summary_lengths(self):
        for t in toolbox.TOOLS:
            self.assertLessEqual(len(t.summary_zh), 120,
                                 f'{t.name_zh} 的中文摘要超过 120 字')
            self.assertLessEqual(len(t.summary_en.split()), 90,
                                 f'{t.name_en} 的英文摘要超过 90 词')
            self.assertLessEqual(len(t.brief_zh), 30,
                                 f'{t.name_zh} 的 brief 超过 30 字')

    def test_required_metadata_fields(self):
        # tracker / repository 属于「发布合规」项，由 tools/check_metadata.py
        # 在上传前把关（它们允许为空，上传时必须非空且可访问）
        for field in ('name', 'description', 'about', 'version',
                      'qgisMinimumVersion', 'author', 'email', 'license'):
            self.assertTrue(self.parser['general'].get(field),
                            f'metadata 缺少 {field}')
        self.assertEqual(self.parser['general']['name'], toolbox.NAME_ZH)
        self.assertEqual(self.parser['general']['version'],
                         gen_metadata._version())
        self.assertNotIn('\\n', self.parser['general']['changelog'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
