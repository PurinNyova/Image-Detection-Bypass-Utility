import ast
import os
from pathlib import Path
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import ui_languages as ui
import run


class LanguageTests(unittest.TestCase):
    def test_catalogs(self):
        root = Path(ui.__file__).parent
        sources = [root / "run.py", root / "ui_languages.py", *root.glob("ui_utils/*.py")]
        keys = {node.args[0].value for path in sources
                for node in ast.walk(ast.parse(path.read_text(encoding="utf8")))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "tr" and isinstance(node.args[0], ast.Constant)}
        for code in ("zh_CN", "ja", "es", "fr"):
            self.assertEqual(keys, set(ui.packs[code][1]), code)

    def test_windows(self):
        app = run.QApplication.instance() or run.QApplication([])
        self.addCleanup(setattr, ui, "language", ui.language)
        for code in ui.packs:
            ui.language = code
            window = run.MainWindow()
            ui.install_menu(window)
            window.show()
            app.processEvents()
            self.assertTrue(window.isVisible())
            self.assertEqual(window.input_btn.text(), ui.tr("Choose Input"))
            self.assertEqual(ui.tr("unknown"), "unknown")
            for combo, expected in [
                (window.fft_mode_combo, ["auto", "ref", "model"]),
                (window.fft_variant_combo, ["v1 (Original)", "v2", "v3", "v4"]),
            ]:
                self.assertEqual([combo.itemData(i) for i in range(combo.count())], expected)
            window.close()
