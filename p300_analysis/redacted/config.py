"""Настройки анализа ранних VEP; времена окон указаны в миллисекундах."""

from pathlib import Path

# Сохранение и оформление
SAVE_FIG = True
SAVE_DIR = str(Path(__file__).resolve().parent / "results")
SAVE_DPI = 300
FIG_NAMES = {
    "amplitude": "p100_amplitude_by_direction.png",
    "latency": "p100_latency_by_direction.png",
    "amplitude_pooled": "p100_amplitude_pooled.png",
    "latency_pooled": "p100_latency_pooled.png",
    "neg_amplitude": "post_p100_negative_amplitude_by_direction.png",
    "neg_latency": "post_p100_negative_latency_by_direction.png",
    "neg_amplitude_pooled": "post_p100_negative_amplitude_pooled.png",
    "neg_latency_pooled": "post_p100_negative_latency_pooled.png",
    "peak_diagnostics": "peak_search_windows.png",
    "topomaps": "xdawn_topomaps.png",
}

# Испытуемые и выбранные компоненты (нумерация с 1)
SUBJECTS = [
    (1, 0),
    (1, 1),
    (1, 2),
    (1, 3)
]
DEFAULT_COMPONENT = 1
SUBJECT_COMPONENTS = {
    (0, 0): 1,
    (0, 1): 2,
    (0, 2): 2,
    (0, 3): 2,
    (0, 4): 1,
    (1, 0): 1,
    (1, 1): 1,
    (1, 2): 1,
    (1, 3): 1,
}

# Окна пиков, мс. Настраиваются один раз на среднем ERP человека.
# P100 — рабочая метка положительного пика; поиск до 155 мс.
P100_TEMPLATE_WINDOW = (60, 155)
NEG_TEMPLATE_END = 210
PEAK_MIN_GAP_MS = 20
PEAK_MAX_GAP_MS = 120
P100_HALF_WINDOW_MS = 25
NEG_HALF_WINDOW_MS = 30
PEAK_WINDOW_GAP_MS = 6
PEAK_SMOOTH_MS = 10
# Например: {(0, 0): {"p100": (80, 130), "neg": (140, 190)}}
SUBJECT_PEAK_WINDOW_OVERRIDES = {}

# Нормировка и диагностика
# P100 и NEG нормируются РАЗДЕЛЬНО; латентности не нормируются.
AMP_NORM = "subject"
SHOW_SUBJECT_LINES = True
TOPO_SPHERE = None
TOPO_MAX_COLS = 3

# Подготовка данных и обучение xDAWN
ALIGN_MAX_ISI_ERR_MS = 25.0
N_COMPONENTS = 4
# Окно обучения xDAWN, мс; сохраняем исходный выбор.
XDAWN_TRAIN_START = 70
XDAWN_TRAIN_END = 180

# Пути не зависят от рабочей директории
BASE_DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}
FILE_NAMES = {
    'EEG': 'rec.bdf',
    'timestamps': 'timestamps.json'
}
CONTRASTS = [3, 6, 9, 12, 15]
DIRECTIONS = ["+a", "-a", "+b", "-b"]

# Оформление групповых графиков
AMP_COLOR = "#6A4C93"
LAT_COLOR = "#1B998B"
SUBJECT_CMAP = "tab10"
SUBJECT_LINE_ALPHA = 0.35
# Линия и корреляции описательные; p-value не учитывает повторные измерения.
SHOW_FIT_LINE = True
POSTER_MODE = True
POSTER_FONT_SCALE = 2.2
POSTER_LINE_SCALE = 1.6
