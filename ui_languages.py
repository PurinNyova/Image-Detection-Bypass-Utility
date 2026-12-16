"""Optional, data-only UI translations. English source strings are the keys."""
import json
import os
from pathlib import Path
from string import Formatter

from PyQt5.QtCore import QSettings
from PyQt5.QtWidgets import QActionGroup, QMessageBox


def fields(text):
    return sorted((name, spec, conversion or "") for _, name, spec, conversion
                  in Formatter().parse(text) if name is not None)


def load_packs(directory):
    packs = {"en": ("English", {})}
    for path in sorted(directory.glob("*.json")):
        if path.stem == "en":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            name, messages = data["name"], data["messages"]
            if not isinstance(name, str) or not name or not isinstance(messages, dict):
                continue
            valid = {k: v for k, v in messages.items()
                     if isinstance(v, str) and v and fields(k) == fields(v)}
            packs[path.stem] = (name, valid)
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return packs


packs = load_packs(Path(__file__).with_name("languages"))
settings = QSettings("IDBU", "Desktop")
language = os.getenv("IDBU_LANG") or settings.value(
    "language", os.getenv("IDBU_DEFAULT_LANG", "en"))
if language not in packs:
    language = "en"


def tr(source):
    return packs[language][1].get(source, source)


def install_menu(window):
    menu = window.menuBar().addMenu(tr("Language"))
    group = QActionGroup(menu)
    for code, (name, _) in packs.items():
        action = menu.addAction(name)
        action.setCheckable(True)
        action.setChecked(code == language)
        action.setData(code)
        group.addAction(action)

    def select(action):
        settings.setValue("language", action.data())
        settings.sync()
        QMessageBox.information(window, tr("Language"),
                                tr("Restart the application to apply the language."))

    group.triggered.connect(select)
