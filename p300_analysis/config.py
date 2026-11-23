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

# Испытуемые: (центр, индекс записи в DATA_FOLDERS_DICT).
ZERO_CENTER_SUBJECTS = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4),
    (0, 5),
    (0, 6),
    (0, 7),
    (0, 8)
]

FIRST_CENTER_SUBJECTS = [
    (1, 0),
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6)
]

SUBJECTS = ZERO_CENTER_SUBJECTS

# Компоненты xDAWN, выбранные вручную по форме ответа: {(центр, индекс_записи): номер_с_1}.
# Для записей, которых здесь нет, компонента подбирается автоматически
# (component_selection.py); автоподбор проверяйте по component_candidates.png.
SUBJECT_COMPONENTS = {
    (0, 0): 1,
    (0, 1): 2,
    (0, 2): 2,
    (0, 3): 2,
    (0, 4): 1,
    (0, 5): 1,
    (1, 0): 1,
    (1, 1): 1,
    (1, 2): 1,
    (1, 3): 1,
    (1, 4): 1,
}

# Окна пиков, мс; общие для всех условий человека.
P100_TEMPLATE_WINDOW = (60, 155)
NEG_TEMPLATE_END = 210
PEAK_MIN_GAP_MS = 20
PEAK_MAX_GAP_MS = 120
# Негативный пик — первый заметный минимум после P100: допустимый промежуточный
# подъём сигнала, доля размаха P100 → негативный пик.
PEAK_MAX_REBOUND = 0.25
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
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2', '2026_08_17', '2026_10_26', '2026_10_30', '2026_11_09'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11', '2026_08_17', '2026_10_26', '2026_11_13']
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

# Оформление групповых графиков
AMP_COLOR = "#6A4C93"
NEG_COLOR = "#1B998B"
SUBJECT_CMAP = "tab10"
SUBJECT_LINE_ALPHA = 0.35

SHOW_FIT_LINE = True
POSTER_MODE = True
POSTER_FONT_SCALE = 2.2
POSTER_LINE_SCALE = 1.6


# Личные настройки, которых нет в Git: config_local.py рядом с этим файлом
# переопределяет любые значения выше (пример — config_local.example.py).
_LOCAL = __import__("pathlib").Path(__file__).with_name("config_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
