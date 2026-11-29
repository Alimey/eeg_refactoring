"""Настройки экспериментов STRESS."""

from pathlib import Path

# "interobserver", "intraobserver" или "both".
ANALYSIS = "both"
CENTER = 0
# Для межиндивидуального расчёта объединяет участников всех центров.
ALL_CENTERS = False
# None — режим переходов из config.py. Также: "both", "to_test", "to_reference".
EPOCH_TRANSITION = None
# Начальное значение для воспроизводимого разбиения на половины.
SEED = 42

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DPI = 180
