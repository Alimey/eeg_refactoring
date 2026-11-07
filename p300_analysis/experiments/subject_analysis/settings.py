"""Настройки предварительного анализа отдельного испытуемого."""

from pathlib import Path

from config import SAVE_DPI

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DPI = SAVE_DPI
# Окна пиков, компоненты xDAWN, нормировка и режим переходов — в config.py основного анализа.
