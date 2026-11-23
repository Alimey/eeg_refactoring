"""Настройки сравнения VEP при переходах Reference → Test и Test → Reference."""

from pathlib import Path

from config import SAVE_DPI

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DPI = SAVE_DPI

# Испытуемые этого исследования: [(центр, индекс записи в DATA_FOLDERS_DICT), ...].
# None — как в config.SUBJECTS основного анализа. Пример: [(0, 0), (0, 3)]
SUBJECTS = None
# Режим переходов здесь не выбирается: сравниваются оба перехода.

# На каких эпохах обучается и выбирается компонента xDAWN: "both", "to_test"
# или "to_reference". Фильтр общий для обоих переходов, поэтому кривые сравнимы.
XDAWN_TRAINING = "both"

# Временной диапазон графиков, мс.
PLOT_WINDOW_MS = (-50, 350)
# Строить ли для каждого испытуемого и для группы панели по направлениям.
BY_DIRECTION = True
# Групповое среднее: кривые каждого человека делятся на размах его общего
# ответа P100–N145 (обоих переходов вместе), чтобы люди весили одинаково.
NORMALIZE_GROUP = True

TRANSITIONS = ("to_test", "to_reference")
TRANSITION_LABELS = {"to_test": "Reference → Test", "to_reference": "Test → Reference"}
TRANSITION_COLORS = {"to_test": "#C0392B", "to_reference": "#2E6FBA"}
