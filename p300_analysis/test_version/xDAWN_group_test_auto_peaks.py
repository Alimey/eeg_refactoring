"""
Групповой анализ P100 и следующего за ним негативного пика.

Для каждого испытуемого обучается единый xDAWN-фильтр (на всех эпохах сразу,
без разбиения по контрастам), берётся заданная компонента и по СРЕДНЕМУ ERP
этого человека один раз автоматически находятся P100 и следующий локальный
негативный пик. Вокруг них строятся два неперекрывающихся индивидуальных окна.
После этого во всех ячейках (направление, контраст) пики ищутся только как
локальные экстремумы внутри этих фиксированных для человека окон.

Это не даёт np.argmax/np.argmin «прилипать» к границе окна: если внутри окна
нет локального экстремума нужной полярности, для этой ячейки возвращается NaN.
"""


import mne
import numpy as np
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from scipy import stats
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d

from mne.preprocessing import Xdawn
from clock_sync import fit_clock
from event_filtering import filter_bad_json_events


#####################
# Параметры скрипта #
#####################

SAVE_FIG = True

# Куда сохранять картинки. И в пути, и в именах файлов можно использовать поля
# {n} — число испытуемых в анализе, {norm} — режим нормировки амплитуд.
# Расширение задаёт формат: .png, .pdf, .svg — всё, что умеет matplotlib.
SAVE_DIR = "test_results/calling"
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

# Набор людей для анализа: (центр, индекс человека в DATA_FOLDERS_DICT)
SUBJECTS = [
    (1, 0),
    (1, 1),
    (1, 2),
    (1, 3)
]

# Компонента xDAWN для каждого человека (нумерация с 1 до N_COMPONENTS).
# Кого нет в словаре — берётся DEFAULT_COMPONENT.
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

# Автоматический поиск P100 и следующего за ним негативного пика.
# Широкие окна используются только ОДИН раз — на среднем ERP человека.
# Затем для всех направлений/контрастов используются уже узкие индивидуальные
# окна. Так окно не «подстраивается» под конкретный контраст.
# Диапазон кандидатов для положительного пика намеренно чуть шире классического
# P100. Это важно для xDAWN: у некоторых людей доминирующий положительный пик
# комплекса P->N может быть сдвинут к 140-150 мс. Финальный выбор всё равно
# делается не по латентности самой по себе, а по силе всей пары P->N.
P100_TEMPLATE_WINDOW = (60, 155)
NEG_TEMPLATE_END = 210
PEAK_MIN_GAP_MS = 20          # негативный пик хотя бы на 20 мс позже P100
PEAK_MAX_GAP_MS = 120         # не слишком далеко, чтобы не схватить позднюю компоненту
P100_HALF_WINDOW_MS = 25      # итоговое окно вокруг шаблонного P100
NEG_HALF_WINDOW_MS = 30       # итоговое окно вокруг следующего негативного пика
PEAK_WINDOW_GAP_MS = 6        # зазор между двумя итоговыми окнами
PEAK_SMOOTH_MS = 10           # сглаживание только для определения латентности

# Необязательные ручные исключения для редких испытуемых, если после просмотра
# peak_search_windows.png потребуется поправить автоматику.
# Формат: (center, person_idx): {"p100": (lo, hi), "neg": (lo, hi)}
SUBJECT_PEAK_WINDOW_OVERRIDES = {}

# Нормировка амплитуд (латентности не нормируются), применяется ДО усреднения.
# Один положительный масштаб строится по ОБОИМ пикам: P100 и следующему NEG.
# В масштаб входят абсолютные значения амплитуд, чтобы положительный P100 и
# отрицательный NEG не сокращали друг друга. Тем же делителем нормируются
# обе компоненты, поэтому их относительная амплитуда и знак NEG сохраняются.
#   "group"   — один масштаб mean(|P100|, |NEG|) на всю группу;
#   "subject" — свой масштаб mean(|P100|, |NEG|) для каждого человека;
#   None      — без нормировки, мкВ.
AMP_NORM = "subject"

# Тонкие линии отдельных испытуемых на заднем плане
SHOW_SUBJECT_LINES = True

# Радиус сферы головы для топографии, м. None — подобрать автоматически так,
# чтобы все электроды оказались внутри контура головы.
TOPO_SPHERE = None

# Максимальное число топографий в одной строке полотна
TOPO_MAX_COLS = 3

# Порог невязки при выравнивании EEG-триггеров и JSON-стимулов, мс
ALIGN_MAX_ISI_ERR_MS = 25.0

N_COMPONENTS = 4

XDAWN_TRAIN_START = 70
XDAWN_TRAIN_END = 180

BASE_DATA_DIR = Path('data')

DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}

ZONES = {
    'Frontal Pole': ['Fp1', 'Fp2', 'Fpz'],
    'Frontal': ['F3', 'F4', 'Fz', 'F7', 'F8', 'FC1', 'FC2', 'FC5', 'FC6', 'Cz'],
    'Temporal': ['T7', 'T8', 'P7', 'P8', 'TP9', 'TP10'],
    'Central': ['C3', 'C4', 'C1', 'C2', 'CP1', 'CP2'],
    'Parietal': ['P3', 'P4', 'Pz', 'P1', 'P2', 'CP3', 'CP4', 'CPz', 'PO3', 'PO4'],
    'Occipital': ['O1', 'Oz', 'O2']
}

CHANNEL_SETS = [
    [],
    ZONES['Occipital'],
    ZONES['Occipital'] + ZONES['Parietal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'] + ZONES['Frontal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'] + ZONES['Frontal'] + ZONES['Frontal Pole']
]

FILE_NAMES = {
    'EEG': 'rec.bdf',
    'contrasts': 'P300_measured_contrasts.csv',
    'timestamps': 'timestamps.json'
}

CONTRASTS = [3, 6, 9, 12, 15]
DIRECTIONS = ["+a", "-a", "+b", "-b"]

#########
# Стиль #
#########

AMP_COLOR = "#6A4C93"       # линия амплитуды
LAT_COLOR = "#1B998B"       # линия латентности

SUBJECT_CMAP = "tab10"      # палитра для линий отдельных людей
SUBJECT_LINE_WIDTH = 1.0
SUBJECT_LINE_ALPHA = 0.35

GROUP_LINE_WIDTH = 2.0      # основная (усреднённая) линия
GROUP_HALO_WIDTH = 4.5      # белая обводка под ней, чтобы не терялась на фоне

SHOW_FIT_LINE = True        # пунктирная линейная аппроксимация + коэффициенты

# ------------------------------------------------------------------
# Режим постера A1. Экранные настройки рассчитаны на чтение с ~50 см,
# постер A1 читают с 1-2 метров, поэтому шрифты/линии нужно кратно
# увеличить, а второстепенный текст (легенды, служебные подписи) убрать,
# иначе на большом листе всё превращается в нечитаемую кашу мелких букв.
# ------------------------------------------------------------------
POSTER_MODE = True

POSTER_FONT_SCALE = 2.2     # во сколько раз крупнее шрифты относительно экранных
POSTER_LINE_SCALE = 1.6     # во сколько раз толще линии

if POSTER_MODE:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#C7C7C7",
        "axes.labelcolor": "#444444",
        "axes.labelsize": 10 * POSTER_FONT_SCALE,
        "axes.titlesize": 11 * POSTER_FONT_SCALE,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "xtick.labelsize": 9 * POSTER_FONT_SCALE,
        "ytick.labelsize": 9 * POSTER_FONT_SCALE,
        "legend.fontsize": 9 * POSTER_FONT_SCALE,
        "font.family": "DejaVu Sans",
        "axes.linewidth": 1.0 * POSTER_LINE_SCALE,
        "xtick.major.width": 1.0 * POSTER_LINE_SCALE,
        "ytick.major.width": 1.0 * POSTER_LINE_SCALE,
    })
    GROUP_LINE_WIDTH = 2.0 * POSTER_LINE_SCALE
    GROUP_HALO_WIDTH = 4.5 * POSTER_LINE_SCALE
    SUBJECT_LINE_WIDTH = 1.0 * POSTER_LINE_SCALE
else:
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#C7C7C7",
        "axes.labelcolor": "#444444",
        "axes.labelsize": 10,
        "axes.titlesize": 11,
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "font.family": "DejaVu Sans",
    })


def _smooth_peak_signal(data_uV, times_ms):
    """Лёгкое Gaussian-сглаживание только для устойчивого поиска латентности."""
    if len(times_ms) < 2:
        return np.asarray(data_uV, dtype=float)
    dt_ms = float(np.median(np.diff(times_ms)))
    sigma_samples = max(0.5, (PEAK_SMOOTH_MS / 2.355) / dt_ms)
    return gaussian_filter1d(np.asarray(data_uV, dtype=float), sigma=sigma_samples)


def _all_local_extrema(signal, polarity):
    """Индексы локальных максимумов (+1) или минимумов (-1) и prominence."""
    target = signal if polarity > 0 else -signal
    idx, props = find_peaks(target, prominence=0)
    prominences = props.get("prominences", np.zeros(len(idx), dtype=float))
    return idx, prominences


def detect_subject_peak_pair(data_uV, times_ms):
    """
    На среднем ERP человека одновременно выбирает знак компоненты, P100 и
    следующий за ним негативный пик.

    Для обоих возможных знаков перебираются пары ЛОКАЛЬНЫХ экстремумов P->N,
    удовлетворяющие временным ограничениям. Положительный кандидат разрешён
    вплоть до 155 мс: это предотвращает ситуацию, когда выраженный пик около
    140-150 мс оказывается за границей, а алгоритм вынужден брать маленький
    ранний бугорок. Выбирается пара с максимальным peak-to-trough размахом с
    небольшой прибавкой за prominence обоих пиков.
    """
    smoothed = _smooth_peak_signal(data_uV, times_ms)
    best = None

    for sign in (1.0, -1.0):
        y = smoothed * sign
        p_idx_all, p_prom_all = _all_local_extrema(y, +1)
        n_idx_all, n_prom_all = _all_local_extrema(y, -1)

        p_keep = (
            (times_ms[p_idx_all] > P100_TEMPLATE_WINDOW[0]) &
            (times_ms[p_idx_all] < P100_TEMPLATE_WINDOW[1])
        )
        p_idx = p_idx_all[p_keep]
        p_prom = p_prom_all[p_keep]

        for p_i, p_pr in zip(p_idx, p_prom):
            p_t = float(times_ms[p_i])
            n_lo = p_t + PEAK_MIN_GAP_MS
            n_hi = min(float(NEG_TEMPLATE_END), p_t + PEAK_MAX_GAP_MS)
            n_keep = (times_ms[n_idx_all] > n_lo) & (times_ms[n_idx_all] < n_hi)

            for n_i, n_pr in zip(n_idx_all[n_keep], n_prom_all[n_keep]):
                excursion = float(y[p_i] - y[n_i])
                score = excursion + 0.25 * float(p_pr + n_pr)
                if best is None or score > best[0]:
                    best = (score, sign, int(p_i), int(n_i))

    if best is None:
        raise RuntimeError(
            "Не удалось найти последовательность локальных пиков P100 -> negative "
            f"в диапазоне {P100_TEMPLATE_WINDOW[0]}-{NEG_TEMPLATE_END} мс. "
            "Посмотрите средний ERP этого испытуемого и при необходимости "
            "расширьте P100_TEMPLATE_WINDOW / NEG_TEMPLATE_END."
        )

    _, sign, p_i, n_i = best
    return sign, float(times_ms[p_i]), float(times_ms[n_i])


def make_adaptive_peak_windows(p100_latency, neg_latency):
    """Строит два узких неперекрывающихся окна вокруг шаблонных пиков."""
    midpoint = 0.5 * (p100_latency + neg_latency)
    half_gap = 0.5 * PEAK_WINDOW_GAP_MS

    p_window = (
        max(P100_TEMPLATE_WINDOW[0], p100_latency - P100_HALF_WINDOW_MS),
        min(p100_latency + P100_HALF_WINDOW_MS, midpoint - half_gap),
    )
    n_window = (
        max(neg_latency - NEG_HALF_WINDOW_MS, midpoint + half_gap),
        min(neg_latency + NEG_HALF_WINDOW_MS, NEG_TEMPLATE_END),
    )

    if p_window[1] <= p_window[0] or n_window[1] <= n_window[0]:
        raise RuntimeError(
            f"Некорректные автоокна: P100={p_window}, negative={n_window}. "
            "Уменьшите PEAK_WINDOW_GAP_MS или half-window параметры."
        )
    return p_window, n_window


def extract_local_peak(data_uV, times_ms, window, sign, polarity, template_latency):
    """
    Извлекает один локальный пик из ячейки (direction, contrast).

    Латентность определяется по слегка сглаженной кривой, амплитуда берётся из
    исходной (несглаженной) усреднённой кривой в найденной точке. Концы окна
    специально НЕ могут стать пиком. Если внутри окна нет локального экстремума
    нужной полярности, возвращаются NaN, NaN вместо ложного «пика на границе».
    """
    if data_uV is None or len(data_uV) == 0:
        return np.nan, np.nan

    oriented = np.asarray(data_uV, dtype=float) * sign
    smoothed = _smooth_peak_signal(oriented, times_ms)
    idx_all, prom_all = _all_local_extrema(smoothed, polarity)

    keep = (times_ms[idx_all] > window[0]) & (times_ms[idx_all] < window[1])
    idx = idx_all[keep]
    prom = prom_all[keep]
    if len(idx) == 0:
        return np.nan, np.nan

    # Окно уже привязано к шаблонному пику человека, поэтому внутри него выбираем
    # наиболее выраженный локальный экстремум. При практически равной prominence
    # предпочтение получает тот, что ближе к шаблонной латентности.
    max_prom = float(np.max(prom))
    near_best = np.flatnonzero(prom >= max_prom - max(1e-12, 0.02 * max_prom))
    distances = np.abs(times_ms[idx[near_best]] - template_latency)
    peak_i = int(idx[near_best[np.argmin(distances)]])

    return float(oriented[peak_i]), float(times_ms[peak_i])


def topomap_picks(info):
    """
    Индексы каналов с реальными координатами в монтаже.

    Каналы, которых физически не было в записи (нет позиции в монтаже: NaN или
    нулевые координаты), в топографию не попадают — иначе интерполяция строится
    по несуществующим электродам.
    """
    picks = []
    for idx, ch in enumerate(info["chs"]):
        loc = ch["loc"][:3]
        if np.all(np.isfinite(loc)) and not np.allclose(loc, 0.0):
            picks.append(idx)
    return picks


def head_radius(info, margin=1.03):
    """
    Радиус головы, при котором все электроды попадают внутрь контура.

    Повторяет проекцию MNE (азимутальная равнопромежуточная): 2D-радиус
    электрода = полярный угол * |loc| / (pi/2). Электроды ниже экватора
    (Fp1/Fp2, TP9/TP10) при фиксированном радиусе 0.095 уезжают за окружность —
    отсюда точки "на носу".
    """
    loc = np.array([ch["loc"][:3] for ch in info["chs"]])
    r = np.linalg.norm(loc, axis=1)
    pol = np.arccos(np.clip(loc[:, 2] / r, -1.0, 1.0))
    return float(np.max(pol * r / (np.pi / 2.0)) * margin)


def clip_to_head(ax, im, cn, sphere):
    """
    Обрезает интерполяцию и изолинии окружностью головы.

    Даже с extrapolate="head" MNE растягивает маску до самых дальних электродов
    (TP9/TP10 и другие ниже экватора проецируются за контур головы), из-за чего
    цвет вылезает наружу. Здесь на артистов вешается clip-path ровно по той
    окружности, которой нарисована голова.
    """
    if isinstance(sphere, str):
        return

    arr = np.asarray(sphere, dtype=float).ravel()
    radius = float(arr[-1])
    origin = (float(arr[0]), float(arr[1])) if arr.size == 4 else (0.0, 0.0)

    clip = plt.Circle(origin, radius, transform=ax.transData)
    im.set_clip_path(clip)

    if cn is not None:
        try:
            cn.set_clip_path(clip)
        except AttributeError:
            for coll in cn.collections:
                coll.set_clip_path(clip)


###################
# Загрузка данных #
###################

def align_events_to_json(events_base, sfreq, stim_timestamps):
    """
    Выравнивает поток EEG-триггеров с потоком стимулов из JSON.

    Разбираются оба перекоса:
      * триггеров БОЛЬШЕ — в записи есть лишние импульсы по краям (прогрев,
        тестовый триггер до старта). Обрезается поток EEG.
      * триггеров МЕНЬШЕ — регистратор запущен позже старта программы или
        остановлен до её конца. Обрезается поток JSON.

    Сдвиг ищется по совпадению последовательностей межстимульных интервалов.
    Работает до применения keep_mask.

    Returns
    -------
    events_base : np.ndarray
        Триггеры, обрезанные до длины использованного куска JSON.
    json_slice : slice
        Какой диапазон стимулов JSON соответствует этим триггерам.
    """
    n_json = len(stim_timestamps)
    n_eeg = len(events_base)

    if n_eeg == n_json:
        return events_base, slice(0, n_json)

    eeg_ms = events_base[:, 0] / float(sfreq) * 1000.0
    ts = np.asarray(stim_timestamps, dtype=float)

    if n_eeg > n_json:
        d_json = np.diff(ts)
        best_offset, best_err = 0, np.inf
        for offset in range(n_eeg - n_json + 1):
            err = float(np.median(np.abs(np.diff(eeg_ms[offset:offset + n_json]) - d_json)))
            if err < best_err:
                best_err, best_offset = err, offset

        print(
            f"[align] триггеров {n_eeg}, стимулов в JSON {n_json}: "
            f"отброшено триггеров {best_offset} в начале / "
            f"{n_eeg - n_json - best_offset} в конце, "
            f"медианная невязка ISI = {best_err:.2f} мс"
        )
        _check_align_err(best_err)
        return events_base[best_offset:best_offset + n_json], slice(0, n_json)

    d_eeg = np.diff(eeg_ms)
    best_offset, best_err = 0, np.inf
    for offset in range(n_json - n_eeg + 1):
        err = float(np.median(np.abs(d_eeg - np.diff(ts[offset:offset + n_eeg]))))
        if err < best_err:
            best_err, best_offset = err, offset

    print(
        f"[align] триггеров {n_eeg}, стимулов в JSON {n_json}: "
        f"без триггеров осталось {best_offset} стимулов в начале / "
        f"{n_json - n_eeg - best_offset} в конце (запись начата позже / оборвана раньше), "
        f"медианная невязка ISI = {best_err:.2f} мс"
    )
    _check_align_err(best_err)
    return events_base, slice(best_offset, best_offset + n_eeg)


def _check_align_err(best_err):
    """Общая проверка качества найденного выравнивания."""
    if best_err > ALIGN_MAX_ISI_ERR_MS:
        raise ValueError(
            "Не удалось выровнять триггеры обрезкой по краям "
            f"(невязка {best_err:.1f} мс). Вероятно, пропуск/лишний триггер "
            "в середине записи."
        )


def person_process(center, folder_name):
    """Обработка данных от 1 человека"""

    input_folder = BASE_DATA_DIR / f"center_{center}" / folder_name
    eeg_path = input_folder / FILE_NAMES["EEG"]
    timestamps_path = input_folder / FILE_NAMES["timestamps"]

    raw = mne.io.read_raw_bdf(eeg_path, preload=True)
    raw.set_montage("standard_1020", match_case=False, on_missing="warn")

    raw.filter(0.5, 70.0)
    raw.notch_filter([50, 100, 150])

    with open(timestamps_path, "r", encoding="utf-8") as f:
        timestamps_json = json.load(f)

    # Применяем фильтрацию некорректных событий JSON
    filtered_timestamps_json, keep_mask = filter_bad_json_events(timestamps_json)

    all_events = mne.events_from_annotations(raw)
    events_base = all_events[0][all_events[0][:, 2] == 1]

    # Выравнивание триггеров с ПОЛНЫМ списком стимулов JSON (до keep_mask)
    all_stim_timestamps = [
        e["timestamp"] for e in timestamps_json
        if e.get("type") in ("Reference", "Test")
    ]
    events_base, json_slice = align_events_to_json(
        events_base, raw.info["sfreq"], all_stim_timestamps
    )

    # JSON-сторона обрезается тем же срезом, что и триггеры: keep_mask задан
    # относительно ПОЛНОГО массива стимулов, а filtered_timestamps_json — только
    # относительно сохранённых, поэтому отбор идёт по позициям сохранённых стимулов.
    kept_indices = np.flatnonzero(keep_mask)
    in_range = (kept_indices >= json_slice.start) & (kept_indices < json_slice.stop)
    timestamps = pd.DataFrame(
        [rec for rec, ok in zip(filtered_timestamps_json, in_range) if ok]
    )
    keep_mask = keep_mask[json_slice]

    # Фильтруем EEG-события той же маской для сохранения соответствия 1:1
    events = events_base[keep_mask]

    print(f'events: {len(events)}, timestamps: {len(timestamps)}')

    eeg_events_time = raw.times[events[:, 0]] * 1000
    predicted_pc_t = fit_clock(eeg_events_time, timestamps["timestamp"].values)

    matched_dir = []
    matched_dE = []
    max_diff_ms = 50.0

    for t_pred in predicted_pc_t:
        diffs = np.abs(timestamps["timestamp"].values - t_pred)
        best_idx = np.argmin(diffs)

        if diffs[best_idx] < max_diff_ms:
            matched_dir.append(timestamps.iloc[best_idx]["direction"])
            matched_dE.append(timestamps.iloc[best_idx]["dE"])
        else:
            matched_dir.append(None)
            matched_dE.append(np.nan)

    n_unmatched = sum(d is None for d in matched_dir)
    if n_unmatched:
        print(f"ВНИМАНИЕ: {n_unmatched} / {len(matched_dir)} событий не сматчились "
              f"с JSON в пределах {max_diff_ms} мс")

    df_meta = pd.DataFrame(
        {
            "direction": matched_dir,
            "dE": matched_dE,
            "eeg_time_ms": eeg_events_time,
        }
    )

    all_epochs = mne.Epochs(
        raw,
        events=events,
        tmin=-0.2,
        tmax=0.8,
        baseline=(-0.2, 0),
        metadata=df_meta,
        preload=True,
    )

    return all_epochs


#########
# xDAWN #
#########

def fit_xdawn(all_epochs):
    """
    Обучает xDAWN на окне XDAWN_TRAIN_START..XDAWN_TRAIN_END.

    Вариант A: обучение идёт на ОДНОМ классе "stim" по всем эпохам сразу, без
    разбиения по dE. Так фильтр не подгоняется под конкретный контраст и его
    одинаково честно применять к эпохам любого dE.
    """
    train_epochs = all_epochs.copy().crop(
        tmin=XDAWN_TRAIN_START / 1000.0,
        tmax=XDAWN_TRAIN_END / 1000.0
    )

    xdawn_events = train_epochs.events.copy()
    xdawn_events[:, 2] = 1

    train_epochs_xdawn = mne.EpochsArray(
        data=train_epochs.get_data(),
        info=train_epochs.info,
        events=xdawn_events,
        event_id={"stim": 1},
        tmin=train_epochs.tmin,
        verbose=False,
    )

    xd = Xdawn(n_components=N_COMPONENTS, correct_overlap=False)
    xd.fit(train_epochs_xdawn)

    return xd.filters_["stim"][:N_COMPONENTS], xd.patterns_["stim"][:N_COMPONENTS]


###########################################
# Сбор амплитуд и латентностей по группе  #
###########################################

# По одной записи на человека. amp/lat = P100; neg_amp/neg_lat = следующий negative.
subject_results = []

# Для контрольной картинки автоокон
peak_diagnostics = []

# (подпись, паттерн компоненты, info) — для полотна с топографиями
topo_entries = []

for center, person_idx in SUBJECTS:
    key = (center, person_idx)
    folder = DATA_FOLDERS_DICT[center][person_idx]
    comp_1based = SUBJECT_COMPONENTS.get(key, DEFAULT_COMPONENT)

    print(f"\n=== center {center} / {folder}: компонента {comp_1based} ===")

    all_epochs = person_process(center, folder)
    W_top, patterns = fit_xdawn(all_epochs)

    comp_idx = comp_1based - 1
    times = all_epochs.times * 1000

    # Проекция всех эпох этого человека в выбранную компоненту
    vchan = np.einsum('c,nct->nt', W_top[comp_idx], all_epochs.get_data())

    info_vc = mne.create_info(
        ch_names=[f"xDAWN_Comp_{comp_1based}"],
        sfreq=all_epochs.info["sfreq"],
        ch_types=["eeg"]
    )
    epochs_vc = mne.EpochsArray(
        data=vchan[:, np.newaxis, :],
        info=info_vc,
        tmin=all_epochs.tmin,
        metadata=all_epochs.metadata,
        verbose=False
    )

    # P100/N-пара и знак определяются ОДИН раз по среднему всех трайлов человека.
    # Поэтому конкретный contrast/direction не может сам сдвигать себе окно поиска.
    erp_uV = epochs_vc.average().data[0] * 1e6
    component_sign, p100_template, neg_template = detect_subject_peak_pair(erp_uV, times)
    p100_window, neg_window = make_adaptive_peak_windows(p100_template, neg_template)

    if key in SUBJECT_PEAK_WINDOW_OVERRIDES:
        override = SUBJECT_PEAK_WINDOW_OVERRIDES[key]
        p100_window = tuple(override.get("p100", p100_window))
        neg_window = tuple(override.get("neg", neg_window))

    print(f"  знак компоненты: {component_sign:+.0f}")
    print(f"  P100 template: {p100_template:.1f} мс, окно {p100_window[0]:.1f}-{p100_window[1]:.1f} мс")
    print(f"  NEG  template: {neg_template:.1f} мс, окно {neg_window[0]:.1f}-{neg_window[1]:.1f} мс")

    peak_diagnostics.append({
        "label": folder,
        "times": times.copy(),
        "erp": erp_uV * component_sign,
        "p100_template": p100_template,
        "neg_template": neg_template,
        "p100_window": p100_window,
        "neg_window": neg_window,
    })

    amp_by_cell, lat_by_cell = {}, {}
    neg_amp_by_cell, neg_lat_by_cell = {}, {}

    for d in DIRECTIONS:
        for c in CONTRASTS:
            sub_epochs = epochs_vc[f'direction == "{d}" and dE == {c}']
            if len(sub_epochs) == 0:
                print(f"  нет эпох для ({d}, dE = {c})")
                continue

            data_uV = sub_epochs.average().data[0] * 1e6

            p_amp, p_lat = extract_local_peak(
                data_uV, times, p100_window, component_sign,
                polarity=+1, template_latency=p100_template,
            )
            n_amp, n_lat = extract_local_peak(
                data_uV, times, neg_window, component_sign,
                polarity=-1, template_latency=neg_template,
            )

            amp_by_cell[(d, c)] = p_amp
            lat_by_cell[(d, c)] = p_lat
            neg_amp_by_cell[(d, c)] = n_amp
            neg_lat_by_cell[(d, c)] = n_lat

            if np.isnan(p_lat):
                print(f"  [peak] нет локального P100 для ({d}, dE={c}) -> NaN")
            if np.isnan(n_lat):
                print(f"  [peak] нет локального NEG после P100 для ({d}, dE={c}) -> NaN")

    subject_results.append({
        "label": folder,
        "amp": amp_by_cell,
        "lat": lat_by_cell,
        "neg_amp": neg_amp_by_cell,
        "neg_lat": neg_lat_by_cell,
    })

    # Паттерн разворачивается тем же знаком, что и сигнал компоненты, иначе
    # топографии разных людей несравнимы по полярности
    topo_entries.append(
        (f"{folder} (comp {comp_1based})",
         patterns[comp_idx] * component_sign,
         all_epochs.info.copy())
    )


#######################
# Нормировка амплитуд #
#######################

def normalize_amplitudes(subject_results, mode):
    """
    Нормирует P100 и следующий негативный пик РАЗДЕЛЬНО.

    P100 делится на среднюю абсолютную P100-амплитуду,
    NEG  — на среднюю абсолютную NEG-амплитуду.
    Поэтому обе компоненты приводятся к собственному характерному масштабу,
    а знак негативного пика сохраняется.
    """
    if mode is None:
        return

    if mode == "group":
        p_values = [
            abs(v) for rec in subject_results for v in rec["amp"].values()
            if not np.isnan(v)
        ]
        n_values = [
            abs(v) for rec in subject_results for v in rec["neg_amp"].values()
            if not np.isnan(v)
        ]
        if not p_values or not n_values:
            return

        p_scale = float(np.mean(p_values))
        n_scale = float(np.mean(n_values))
        print(f"\nНормировка по группе: P100 scale = {p_scale:.4f} мкВ, "
              f"NEG scale = {n_scale:.4f} мкВ")

        for rec in subject_results:
            rec["amp"] = {k: v / p_scale for k, v in rec["amp"].items()}
            rec["neg_amp"] = {k: v / n_scale for k, v in rec["neg_amp"].items()}

    elif mode == "subject":
        print("\nРаздельная нормировка P100 и NEG на собственный масштаб каждого человека:")
        for rec in subject_results:
            p_values = [abs(v) for v in rec["amp"].values() if not np.isnan(v)]
            n_values = [abs(v) for v in rec["neg_amp"].values() if not np.isnan(v)]
            if not p_values or not n_values:
                continue

            p_scale = float(np.mean(p_values))
            n_scale = float(np.mean(n_values))
            print(f"  {rec['label']}: P100 = {p_scale:.4f} мкВ, NEG = {n_scale:.4f} мкВ")

            rec["amp"] = {k: v / p_scale for k, v in rec["amp"].items()}
            rec["neg_amp"] = {k: v / n_scale for k, v in rec["neg_amp"].items()}

    else:
        raise ValueError(f"Неизвестный режим нормировки: {mode}")


normalize_amplitudes(subject_results, AMP_NORM)


########
# PLOT #
########

def figure_path(key):
    """Путь картинки по ключу из FIG_NAMES с подстановкой {n} / {norm}."""
    fields = {"n": len(SUBJECTS), "norm": AMP_NORM}
    return Path(SAVE_DIR.format(**fields)) / FIG_NAMES[key].format(**fields)


def save_figure(fig, key, tight=True):
    """
    Сохраняет фигуру, создавая папку при необходимости.

    bbox_inches="tight" пересчитывает поля по фактическому tight-bbox всех
    артистов — для боксов с коэффициентами (clip_on=False, вынесенных за
    пределы axes через y>1 в fit_and_annotate) это давало обрезанный верх:
    авто-расчёт tight bbox не всегда корректно учитывает такие вынесенные
    элементы. Для фигур из plot_group_measure в POSTER_MODE поля уже явно
    зафиксированы через fig.subplots_adjust(top=...), поэтому для них нужно
    передавать tight=False — иначе bbox_inches="tight" всё равно попытается
    «подрезать» уже правильно посчитанные поля и снова срежет верхний бокс.
    Остальные фигуры (диагностика пиков, топографии) полей не резервируют,
    для них по-прежнему нужен tight=True.
    """
    if not SAVE_FIG:
        return
    path = figure_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    bbox = "tight" if tight else None
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches=bbox)
    print(f"сохранено: {path}")

# Цвет закрепляется за человеком и одинаков на полотнах амплитуды и латентности
_cmap = plt.get_cmap(SUBJECT_CMAP)
subject_colors = {
    rec["label"]: _cmap(i % _cmap.N) for i, rec in enumerate(subject_results)
}


def subject_value(rec, field, d, c):
    """
    Значение испытуемого в ячейке.

    d=None — панель "все направления вместе": берётся среднее по направлениям
    этого же человека, чтобы каждый по-прежнему давал одну линию и один вклад
    в среднее (иначе люди с бо́льшим числом заполненных направлений весили бы
    больше остальных).
    """
    if d is not None:
        return rec[field].get((d, c), np.nan)

    values = [
        rec[field][(dd, c)] for dd in DIRECTIONS
        if not np.isnan(rec[field].get((dd, c), np.nan))
    ]
    return float(np.mean(values)) if values else np.nan


def fit_and_annotate(ax, points_x, points_y, label, title_prefix=None):
    """
    Аппроксимирующая прямая по точкам отдельных испытуемых + статистика связи.

    Пишет коэффициенты на график и в консоль. Пирсон отвечает на вопрос о
    линейной связи, Спирмен — о монотонной (устойчив к выбросам), p-value —
    именно та величина, которая говорит, есть ли основания считать зависимость
    отличной от нуля, R² — какую долю разброса она объясняет.

    В POSTER_MODE текстовый блок урезается до r и p (самая суть для зрителя
    постера издалека), полная версия с уравнением прямой и Спирменом остаётся
    в consle-логе и в обычном (не постерном) режиме отображения. Если передан
    title_prefix (название направления), он вшивается ПЕРВОЙ строкой в тот же
    бокс — раньше заголовок панели и бокс с коэффициентами рисовались
    независимо друг от друга и на постере визуально накладывались.

    Бокс рисуется ВНУТРИ осей (в координатах axes, y ближе к 1.0), а не над
    ними: текст за пределами axes (y>1 с clip_on=False) ненадёжно учитывается
    и tight_layout, и bbox_inches="tight" при сохранении — из-за этого бокс то
    обрезался по краю файла, то наезжал на соседние элементы. Настоящее место
    под бокс резервируется отдельно через ax.set_ylim в plot_group_measure.
    """
    if len(points_x) < 3:
        return None

    x = np.asarray(points_x, dtype=float)
    y = np.asarray(points_y, dtype=float)

    fit = stats.linregress(x, y)
    rho, rho_p = stats.spearmanr(x, y)

    x_line = np.array([min(CONTRASTS) - 1.0, max(CONTRASTS) + 1.0])
    ax.plot(
        x_line, fit.slope * x_line + fit.intercept,
        linewidth=(1.2 * POSTER_LINE_SCALE if POSTER_MODE else 1.2),
        linestyle="--", color="#333333", alpha=0.85, zorder=4,
    )

    if POSTER_MODE:
        stat_line = f"r = {fit.rvalue:+.2f} (p = {fit.pvalue:.3g})"
        annotation = f"{title_prefix}\n{stat_line}" if title_prefix else stat_line
        annotation_fontsize = 9 * POSTER_FONT_SCALE * 0.95
    else:
        annotation = (
            f"y = {fit.slope:+.4g}·dE {fit.intercept:+.4g}\n"
            f"Pearson r = {fit.rvalue:+.2f} (p = {fit.pvalue:.3g}), R² = {fit.rvalue ** 2:.2f}\n"
            f"Spearman ρ = {rho:+.2f} (p = {rho_p:.3g})"
        )
        annotation_fontsize = 8

    if POSTER_MODE:
        text_color = "#222222"
        bbox_style = dict(boxstyle="round,pad=0.45", facecolor="white",
                          edgecolor="#333333", linewidth=1.6 * POSTER_LINE_SCALE,
                          alpha=0.95)
        font_weight = "bold"
    else:
        text_color = "#444444"
        bbox_style = dict(boxstyle="round,pad=0.35", facecolor="white",
                          edgecolor="#DDDDDD", alpha=0.85)
        font_weight = "normal"

    ax.text(
        0.02, 1.16,
        annotation,
        transform=ax.transAxes, ha="left", va="top",
        fontsize=annotation_fontsize, color=text_color, linespacing=1.35,
        fontweight=font_weight,
        bbox=bbox_style,
        clip_on=False,
        zorder=10,
    )

    print(f"[fit] {label}: slope = {fit.slope:+.5g}, intercept = {fit.intercept:+.5g}, "
          f"r = {fit.rvalue:+.3f} (p = {fit.pvalue:.4g}), R2 = {fit.rvalue ** 2:.3f}, "
          f"rho = {rho:+.3f} (p = {rho_p:.4g}), точек = {len(x)}")

    return fit


def plot_group_measure(subject_results, field, ylabel, suptitle, color, legend_label,
                       panels=None):
    """
    Полотно с зависимостью меры от контраста.

    panels=None    — 2х2, по одному графику на направление;
    panels=[None]  — один график, направления объединены.

    Тонкие линии — отдельные испытуемые, жирная линия с усами — среднее и SD по
    людям, пунктир — линейная аппроксимация по точкам испытуемых.

    В POSTER_MODE: общий suptitle и итоговая fig.legend не рисуются вовсе —
    на панелях 2х2 единственной подписью остаётся направление (Direction ...),
    а на pooled-графике (panels=[None]) не остаётся заголовка совсем, так как
    сам ylabel уже говорит, что показано.
    """
    panels = DIRECTIONS if panels is None else panels
    single = len(panels) == 1

    if single:
        fig, axes = plt.subplots(1, 1, figsize=(7.5, 5.5), squeeze=False)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True,
                                 squeeze=False)
    axes_flat = axes.flatten()

    for pos, (ax, d) in enumerate(zip(axes_flat, panels)):
        title = f"Direction {d}" if d is not None else "All directions pooled"
        fit_x, fit_y = [], []

        # --- отдельные испытуемые ---
        for rec in subject_results:
            xs, ys = [], []
            for c in CONTRASTS:
                value = subject_value(rec, field, d, c)
                if np.isnan(value):
                    continue
                xs.append(c)
                ys.append(value)

            fit_x += xs
            fit_y += ys

            if SHOW_SUBJECT_LINES and xs:
                ax.plot(
                    xs, ys,
                    linewidth=SUBJECT_LINE_WIDTH, color=subject_colors[rec["label"]],
                    alpha=SUBJECT_LINE_ALPHA, solid_capstyle="round", zorder=1,
                )

        # --- среднее по группе ---
        xs, means, stds, counts = [], [], [], []
        for c in CONTRASTS:
            values = [
                v for v in (subject_value(rec, field, d, c) for rec in subject_results)
                if not np.isnan(v)
            ]
            if not values:
                continue
            xs.append(c)
            means.append(float(np.mean(values)))
            stds.append(float(np.std(values, ddof=1)) if len(values) > 1 else 0.0)
            counts.append(len(values))

        container = ax.errorbar(
            xs, means, yerr=stds,
            color=color, linewidth=GROUP_LINE_WIDTH, zorder=5,
            marker="o", markersize=(7.0 * POSTER_LINE_SCALE if POSTER_MODE else 7.0),
            markerfacecolor="white",
            markeredgecolor=color, markeredgewidth=(2.0 * POSTER_LINE_SCALE if POSTER_MODE else 2.0),
            elinewidth=(1.6 * POSTER_LINE_SCALE if POSTER_MODE else 1.6),
            capsize=(6 * POSTER_LINE_SCALE if POSTER_MODE else 6),
            capthick=(2.0 * POSTER_LINE_SCALE if POSTER_MODE else 2.0),
        )
        # Обводка вешается ТОЛЬКО на саму линию: на усах она съедала кресты.
        # Усы и капсы вместо этого поднимаются над линией по zorder.
        container.lines[0].set_path_effects(
            [pe.Stroke(linewidth=GROUP_HALO_WIDTH, foreground="white"), pe.Normal()]
        )
        for cap in container.lines[1]:
            cap.set_zorder(6)
        for bar in container.lines[2]:
            bar.set_zorder(6)

        # --- аппроксимирующая прямая ---
        fit_drawn = False
        if SHOW_FIT_LINE:
            poster_title = title if (POSTER_MODE and not single) else None
            fit_result = fit_and_annotate(ax, fit_x, fit_y, f"{suptitle} | {title}",
                                          title_prefix=poster_title)
            fit_drawn = fit_result is not None

        if not POSTER_MODE:
            n_str = f"{min(counts)}" if counts and min(counts) == max(counts) else \
                    (f"{min(counts)}–{max(counts)}" if counts else "0")
            ax.text(
                0.98, 0.04, f"n = {n_str} subjects", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color="#8A8A8A",
            )

        # В POSTER_MODE направление уже вшито первой строкой в бокс
        # коэффициентов (см. fit_and_annotate), отдельный заголовок панели не
        # нужен — раньше они дублировали друг друга и налезали друг на друга.
        # Исключение: если бокс с коэффициентами не был нарисован (мало точек
        # или SHOW_FIT_LINE=False), направление нужно подписать отдельно,
        # иначе панель 2х2 останется вообще без подписи.
        if not POSTER_MODE:
            ax.set_title(title, loc="left", pad=8, fontsize=11, color="#333333")
        elif not single and not fit_drawn:
            ax.set_title(title, loc="left", pad=8,
                         fontsize=11 * POSTER_FONT_SCALE, color="#333333")
        ax.set_xticks(CONTRASTS)
        ax.set_xlim(min(CONTRASTS) - 1.5, max(CONTRASTS) + 1.5)
        ax.grid(True, axis="y", linewidth=0.6, color="#DDDDDD", alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # В POSTER_MODE подписи осей X и Y убраны целиком (мелкий текст,
        # суть графика и так ясна из контекста постера рядом с картинкой).
        if not POSTER_MODE and (single or pos >= 2):
            ax.set_xlabel("Contrast (dE)")
        if not POSTER_MODE and (single or pos % 2 == 0):
            ax.set_ylabel(ylabel)

    if POSTER_MODE:
        # Ни figure-заголовка, ни легенды — постер не место для списка
        # испытуемых и служебных строк "Mean across subjects"/"Linear fit".
        # Бокс с коэффициентами рисуется НАД осями (y>1, clip_on=False в
        # fit_and_annotate), чтобы не перекрывать сами данные графика (иначе,
        # как показала практика, эрбары приходится искусственно сжимать вниз
        # через ylim, что портит масштаб оси). Поэтому здесь явно освобождаем
        # верхнее поле фигуры: сначала обычный tight_layout, затем поверх него
        # subplots_adjust с фиксированным top — так место под текст стабильно
        # выделяется независимо от того, как tight_layout расположил всё
        # остальное, и текст больше не обрезается при savefig.
        fig.tight_layout()
        top_margin = 0.82 if single else 0.80
        fig.subplots_adjust(top=top_margin)
        return fig

    # Легенда собирается вручную: групповая кривая + по строке на испытуемого
    handles = [Line2D(
        [0], [0], color=color, linewidth=GROUP_LINE_WIDTH, marker="o", markersize=7.0,
        markerfacecolor="white", markeredgecolor=color, markeredgewidth=2.0,
        label=legend_label,
    )]
    if SHOW_FIT_LINE:
        handles.append(Line2D([0], [0], color="#333333", linewidth=1.2,
                              linestyle="--", label="Linear fit"))
    if SHOW_SUBJECT_LINES:
        handles += [
            Line2D([0], [0], color=subject_colors[rec["label"]],
                   linewidth=SUBJECT_LINE_WIDTH + 0.8, alpha=SUBJECT_LINE_ALPHA + 0.25,
                   label=rec["label"])
            for rec in subject_results
        ]

    n_col = min(len(handles), 5)
    n_legend_rows = int(np.ceil(len(handles) / n_col))
    fig.legend(
        handles=handles, loc="lower center", ncol=n_col,
        frameon=False, bbox_to_anchor=(0.5, 0.0),
    )

    fig.suptitle(suptitle, fontsize=13, fontweight="bold", color="#222222")
    fig.tight_layout(rect=(0, 0.02 + 0.045 * n_legend_rows, 1, 1))
    return fig


amp_ylabel = "P100 Peak Amplitude (µV)" if AMP_NORM is None else \
             f"P100 Peak Amplitude (normalized, {AMP_NORM} P100 mean)"
neg_amp_ylabel = "Post-P100 negative Peak Amplitude (µV)" if AMP_NORM is None else \
                 f"Post-P100 negative Peak Amplitude (normalized, {AMP_NORM} |NEG| mean)"

fig_amp = plot_group_measure(
    subject_results, field="amp", ylabel=amp_ylabel,
    suptitle=f"Group P100 Amplitude vs Contrast — {len(SUBJECTS)} subjects",
    color=AMP_COLOR, legend_label="Mean across subjects (±SD)",
)

fig_lat = plot_group_measure(
    subject_results, field="lat", ylabel="P100 Peak Latency (ms)",
    suptitle=f"Group P100 Latency vs Contrast — {len(SUBJECTS)} subjects",
    color=LAT_COLOR, legend_label="Mean across subjects (±SD)",
)

fig_neg_amp = plot_group_measure(
    subject_results, field="neg_amp", ylabel=neg_amp_ylabel,
    suptitle=f"Group post-P100 negative Amplitude vs Contrast — {len(SUBJECTS)} subjects",
    color=AMP_COLOR, legend_label="Mean across subjects (±SD)",
)

fig_neg_lat = plot_group_measure(
    subject_results, field="neg_lat", ylabel="Post-P100 negative Peak Latency (ms)",
    suptitle=f"Group post-P100 negative Latency vs Contrast — {len(SUBJECTS)} subjects",
    color=LAT_COLOR, legend_label="Mean across subjects (±SD)",
)

# --- То же самое, но направления объединены в один график ---
fig_amp_all = plot_group_measure(
    subject_results, field="amp", ylabel=amp_ylabel,
    suptitle=f"P100 Amplitude vs Contrast, directions pooled — {len(SUBJECTS)} subjects",
    color=AMP_COLOR, legend_label="Mean across subjects (±SD)", panels=[None],
)

fig_lat_all = plot_group_measure(
    subject_results, field="lat", ylabel="P100 Peak Latency (ms)",
    suptitle=f"P100 Latency vs Contrast, directions pooled — {len(SUBJECTS)} subjects",
    color=LAT_COLOR, legend_label="Mean across subjects (±SD)", panels=[None],
)

fig_neg_amp_all = plot_group_measure(
    subject_results, field="neg_amp", ylabel=neg_amp_ylabel,
    suptitle=f"Post-P100 negative Amplitude vs Contrast, directions pooled — {len(SUBJECTS)} subjects",
    color=AMP_COLOR, legend_label="Mean across subjects (±SD)", panels=[None],
)

fig_neg_lat_all = plot_group_measure(
    subject_results, field="neg_lat", ylabel="Post-P100 negative Peak Latency (ms)",
    suptitle=f"Post-P100 negative Latency vs Contrast, directions pooled — {len(SUBJECTS)} subjects",
    color=LAT_COLOR, legend_label="Mean across subjects (±SD)", panels=[None],
)

# --- Контрольная картинка: что именно автоматика выбрала у каждого человека ---
n_diag = len(peak_diagnostics)
n_diag_cols = min(TOPO_MAX_COLS, n_diag)
n_diag_rows = int(np.ceil(n_diag / n_diag_cols))
fig_peak_diag, axes_peak_diag = plt.subplots(
    n_diag_rows, n_diag_cols, figsize=(4.0 * n_diag_cols, 3.0 * n_diag_rows),
    squeeze=False, sharex=True,
)
axes_peak_diag = axes_peak_diag.flatten()

for ax, rec in zip(axes_peak_diag, peak_diagnostics):
    t = rec["times"]
    y = rec["erp"]
    ax.plot(t, y, linewidth=1.3, color="#333333")
    ax.axvspan(*rec["p100_window"], alpha=0.14, color=AMP_COLOR)
    ax.axvspan(*rec["neg_window"], alpha=0.14, color=LAT_COLOR)
    p_i = int(np.argmin(np.abs(t - rec["p100_template"])))
    n_i = int(np.argmin(np.abs(t - rec["neg_template"])))
    ax.plot(t[p_i], y[p_i], "o", markersize=6, color=AMP_COLOR)
    ax.plot(t[n_i], y[n_i], "o", markersize=6, color=LAT_COLOR)
    ax.axhline(0, linewidth=0.7, color="#AAAAAA")
    ax.set_xlim(P100_TEMPLATE_WINDOW[0] - 15, NEG_TEMPLATE_END + 15)
    ax.set_title(
        f"{rec['label']} | P={rec['p100_template']:.0f} ms, N={rec['neg_template']:.0f} ms",
        fontsize=9,
    )
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("xDAWN amplitude (µV)")
    ax.grid(True, axis="x", linewidth=0.5, color="#E0E0E0")

for ax in axes_peak_diag[n_diag:]:
    ax.axis("off")

fig_peak_diag.suptitle("Automatic P100 -> negative peak templates and search windows",
                       fontsize=13, fontweight="bold")
fig_peak_diag.tight_layout()

# --- Топографии использованных компонент: до TOPO_MAX_COLS штук в ряд ---
n_subj = len(topo_entries)
n_cols = min(TOPO_MAX_COLS, n_subj)
n_rows = int(np.ceil(n_subj / n_cols))

fig_topo, axes_topo = plt.subplots(
    n_rows, n_cols, figsize=(3.2 * n_cols, 3.6 * n_rows), squeeze=False
)
axes_topo = axes_topo.flatten()

for ax, (label, pattern, info) in zip(axes_topo, topo_entries):
    picks = topomap_picks(info)
    info_t = mne.pick_info(info, picks)
    sphere = TOPO_SPHERE if TOPO_SPHERE is not None else head_radius(info_t)

    im, cn = mne.viz.plot_topomap(
        pattern[picks],
        info_t,
        axes=ax,
        show=False,
        sphere=sphere,
        extrapolate="head",
        contours=6,
    )
    clip_to_head(ax, im, cn, sphere)
    ax.set_title(label, fontsize=9.5, color="#333333", pad=4)

for ax in axes_topo[n_subj:]:
    ax.axis("off")

fig_topo.suptitle("xDAWN Component Patterns by Subject", fontsize=13,
                  fontweight="bold", color="#222222")
fig_topo.tight_layout()

# --- Сохранение ---
# Восемь полотен group/pooled из plot_group_measure сами резервируют верхнее
# поле под бокс с коэффициентами через subplots_adjust в POSTER_MODE, поэтому
# им нужен tight=False (не пересчитывать поля повторно при сохранении).
# fig_peak_diag и fig_topo строятся отдельно и такого резерва не имеют — для
# них tight=True (значение по умолчанию) остаётся верным всегда.
save_figure(fig_amp, "amplitude", tight=not POSTER_MODE)
save_figure(fig_lat, "latency", tight=not POSTER_MODE)
save_figure(fig_amp_all, "amplitude_pooled", tight=not POSTER_MODE)
save_figure(fig_lat_all, "latency_pooled", tight=not POSTER_MODE)
save_figure(fig_neg_amp, "neg_amplitude", tight=not POSTER_MODE)
save_figure(fig_neg_lat, "neg_latency", tight=not POSTER_MODE)
save_figure(fig_neg_amp_all, "neg_amplitude_pooled", tight=not POSTER_MODE)
save_figure(fig_neg_lat_all, "neg_latency_pooled", tight=not POSTER_MODE)
save_figure(fig_peak_diag, "peak_diagnostics")
save_figure(fig_topo, "topomaps")

plt.show()