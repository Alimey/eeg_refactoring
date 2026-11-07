"""Параметры отдельного исследования; времена в миллисекундах."""

from pathlib import Path

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"

ROI_CHANNELS = ("O1", "Oz", "O2")
SEARCH_INTERVALS = ((50, 500), (500, 780))
SMOOTH_MS = 10
MIN_PEAK_DISTANCE_MS = 40
WINDOW_HALF_MS = 25
AMPLITUDE_HALF_MS = 10
MIN_PROMINENCE_UV = 0.1
BASELINE_SD_FACTOR = 2.0

# None: окна по групповому VEP отдельно для каждого перехода и направления.
# Фиксированные окна для повторного анализа: [("P100", 60, 130, 1),
#                                           ("N145", 130, 190, -1)]
CANDIDATE_WINDOWS = None
