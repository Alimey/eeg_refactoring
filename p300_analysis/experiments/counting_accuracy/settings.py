"""Настройки анализа ответов испытуемых."""

from pathlib import Path
from config import SAVE_DPI

SUBJECTS = None  # None — config.SUBJECTS; иначе [(центр, индекс записи), ...].
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DPI = SAVE_DPI

_LOCAL = Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
