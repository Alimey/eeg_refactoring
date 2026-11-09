"""Настройки пересчёта CIE XYZ → CAM16-UCS → Huang 2015.

Условия наблюдения задаются референсом reference/check_gamut_Huang2015.py.
"""

from pathlib import Path

HERE = Path(__file__).resolve().parent
# Исходные P300_measured_contrasts.csv основного анализа.
DATA_DIR = HERE.parents[1] / "data"
# Папка таблиц пересчёта; её читает основной анализ (config.CONTRAST_TABLE).
OUTPUT_DIR = HERE / "tables"


# Личные настройки, которых нет в Git: settings_local.py рядом с этим файлом
# переопределяет любые значения выше (пример — settings_local.example.py).
_LOCAL = __import__("pathlib").Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
