"""Настройки пересчёта CIE XYZ → CAM16-UCS → Huang 2015.

Условия наблюдения задаются референсом reference/check_gamut_Huang2015.py.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
# Исходные P300_measured_contrasts.csv основного анализа.
DATA_DIR = HERE.parents[1] / "data"
# Папка таблиц пересчёта; её читает основной анализ (config.CONTRAST_TABLE).
OUTPUT_DIR = HERE / "tables"
