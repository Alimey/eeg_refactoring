"""Параметры анализа ранних VEP; временные окна заданы в миллисекундах."""

from pathlib import Path

# Сохранение и оформление
SAVE_FIG = False
SAVE_DIR = str(Path(__file__).resolve().parent / "results")
SAVE_DPI = 300
FIG_NAMES = {
    "amplitude": "p100_amplitude_by_direction.png",
    "amplitude_pooled": "p100_amplitude_pooled.png",
    "neg_amplitude": "post_p100_negative_amplitude_by_direction.png",
    "neg_amplitude_pooled": "post_p100_negative_amplitude_pooled.png",
    "peak_diagnostics": "peak_search_windows.png",
    "peak_diagnostics_annotated": "peak_search_windows_annotated.png",
    "topomaps": "xdawn_topomaps.png",
}

# Испытуемые; компонента выбирается автоматически по раннему ответу и фону.
SUBJECTS = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5)
]

# Необязательное ручное исключение: {(центр, индекс_записи): номер_компоненты_с_1}.
SUBJECT_COMPONENTS = {}

# Окна пиков, мс; общие для всех условий человека.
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
# AMP_NORM: "subject", "group" или None; P100 и NEG нормируются раздельно.
AMP_NORM = "subject"
SHOW_SUBJECT_LINES = True
TOPO_SPHERE = None
TOPO_MAX_COLS = 3

# Подготовка данных и обучение xDAWN
# "both": оба перехода; "to_test": Reference → Test; "to_reference": Test → Reference.
EPOCH_TRANSITION = "to_test"
ALIGN_MAX_ISI_ERR_MS = 25.0
N_COMPONENTS = 4
# Окно обучения xDAWN, мс
XDAWN_TRAIN_START = 70
XDAWN_TRAIN_END = 180

# Входные данные
BASE_DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2', '2026_08_17', '2026_10_26', '2026_10_30'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11', '2026_08_17', '2026_10_26']
}
FILE_NAMES = {
    'EEG': 'rec.bdf',
    'timestamps': 'timestamps.json'
}
# Исходные метки условий в JSON; используются для выбора эпох.
CONTRASTS = [3, 6, 9, 12, 15]
DIRECTIONS = ["+a", "-a", "+b", "-b"]
CONTRAST_TABLE = (
    Path(__file__).resolve().parent / "experiments" / "de_recalculation" / "tables"
    / "contrasts_cam16_huang2015.csv"
)
CONTRAST_COLUMN = "dE_CAM16_UCS_Huang2015"
CONTRAST_LABEL = "Colour difference ΔE"
# Оси X групповых графиков амплитуд: ключ → столбец таблицы пересчёта или
# производная величина из contrasts.DERIVED_COLUMNS, подпись и суффикс файла.
# "dE" — основная ось; для остальных к имени графика добавляется суффикс.
CONTRAST_AXES = {
    "dE": dict(column=CONTRAST_COLUMN, label=CONTRAST_LABEL, suffix=""),
    "luminance": dict(column="luminance_contrast_pct",
                      label="Luminance contrast |ΔY|/Y (%)", suffix="_vs_luminance"),
    "cone": dict(column="cone_contrast_pct",
                 label="Cone contrast √(ΔL²/L²+ΔM²/M²+ΔS²/S²) (%)", suffix="_vs_cone_contrast"),
}

# Оформление групповых графиков
AMP_COLOR = "#6A4C93"
NEG_COLOR = "#1B998B"
SUBJECT_CMAP = "tab10"
SUBJECT_LINE_ALPHA = 0.35

SHOW_FIT_LINE = True
POSTER_MODE = True
POSTER_FONT_SCALE = 2.2
POSTER_LINE_SCALE = 1.6
