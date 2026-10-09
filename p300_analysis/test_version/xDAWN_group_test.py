"""
Групповой анализ. Для каждого испытуемого обучается единый xDAWN-фильтр (на всех
эпохах сразу, без разбиения по контрастам), берётся заданная для этого человека
компонента, эпохи усредняются по парам (направление, контраст), и из заданного
для этого человека окна извлекаются амплитуда и латентность пика.

Полученные от всех людей значения складываются по парам (направление, контраст)
и рисуются три полотна:
  * амплитуда vs контраст (2х2, точка — среднее по людям, ус — SD,
    тонкие линии на заднем плане — отдельные испытуемые),
  * латентность vs контраст (2х2, то же),
  * топографии использованных компонент (по одной на человека, до 3 в ряд).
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
SAVE_DIR = "test_results/group_0subj"
SAVE_DPI = 300

FIG_NAMES = {
    "amplitude": "p300_amplitude_by_direction.png",
    "latency": "p300_latency_by_direction.png",
    "amplitude_pooled": "p300_amplitude_pooled.png",
    "latency_pooled": "p300_latency_pooled.png",
    "topomaps": "xdawn_topomaps.png",
}

# Набор людей для анализа: (центр, индекс человека в DATA_FOLDERS_DICT)
SUBJECTS = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (0, 4)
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
    (1, 2): 2,
    (1, 3): 1,
}

# Окно поиска амплитуды и латентности для каждого человека, мс.
# Кого нет в словаре — берётся DEFAULT_AMP_WINDOW.
DEFAULT_AMP_WINDOW = (70, 180)
SUBJECT_AMP_WINDOWS = {
    (0, 0): (105, 180),
    (0, 1): (105, 180),
    (0, 2): (105, 180),
    (0, 3): (105, 180),
    (0, 4): (105, 180),
    (1, 0): (70, 180),
    (1, 1): (70, 180),
    (1, 2): (70, 180),
    (1, 3): (70, 180),
}

# Нормировка амплитуд (латентности не нормируются), применяется ДО усреднения
# по группе и подсчёта усов:
#   "group"   — все амплитуды делятся на одно число: среднюю амплитуду по всем
#               выбранным испытуемым и всем ячейкам (направление, контраст);
#   "subject" — амплитуды каждого человека делятся на его собственное среднее,
#               что убирает произвольный масштаб xDAWN-фильтра у разных людей;
#   None      — без нормировки, мкВ.
AMP_NORM = "subject"

# Тонкие линии отдельных испытуемых на заднем плане
SHOW_SUBJECT_LINES = True

# Ориентация компоненты xDAWN. Фильтр определён с точностью до знака, поэтому у
# разных людей компонента может оказаться перевёрнутой, и усреднение по группе
# всё смажет. Ориентируемся по форме ответа: первый пик (~100 мс) смотрит вверх,
# следующий за ним — вниз.
ORIENT_POS_WINDOW = (60, 140)   # где ищется первый (позитивный) пик
ORIENT_NEG_END = 210            # до какого времени ищется следующая за ним впадина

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


def orientation_sign(data_uV, times_ms):
    """
    Знак компоненты xDAWN по форме ответа.

    Для каждого из двух знаков ищется максимум в ORIENT_POS_WINDOW, затем
    минимум ПОСЛЕ него (до ORIENT_NEG_END), и считается размах "пик -> впадина".
    У правильно ориентированной компоненты сначала идёт позитивный пик, а за ним
    негативный, поэтому такой размах заметно больше, чем у перевёрнутой, где
    порядок обратный. Берётся знак с большим размахом.
    """
    pos_idx = np.flatnonzero(
        (times_ms >= ORIENT_POS_WINDOW[0]) & (times_ms <= ORIENT_POS_WINDOW[1])
    )
    if len(pos_idx) == 0:
        return 1.0

    best_sign, best_score = 1.0, -np.inf
    for sign in (1.0, -1.0):
        oriented = data_uV * sign
        peak_idx = pos_idx[np.argmax(oriented[pos_idx])]

        trough_idx = np.flatnonzero(
            (times_ms > times_ms[peak_idx]) & (times_ms <= ORIENT_NEG_END)
        )
        if len(trough_idx) == 0:
            continue

        score = float(oriented[peak_idx] - np.min(oriented[trough_idx]))
        if score > best_score:
            best_sign, best_score = sign, score

    return best_sign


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


def compute_p300_amplitude(data_uV, times_ms, window, sign):
    """
    Извлекает пиковую амплитуду (в мкВ) в окне window.
    sign задаётся снаружи (один раз на человека), чтобы знак не переопределялся
    шумом на каждом усреднении.
    """
    if data_uV is None or len(data_uV) == 0:
        return np.nan

    oriented_signal = data_uV * sign
    search_mask = (times_ms >= window[0]) & (times_ms <= window[1])
    return float(np.max(oriented_signal[search_mask]))


def compute_p300_latency(data_uV, times_ms, window, sign):
    """Извлекает латентность пика (в мс) в окне window."""
    if data_uV is None or len(data_uV) == 0:
        return np.nan

    oriented_signal = data_uV * sign
    search_mask = (times_ms >= window[0]) & (times_ms <= window[1])
    search_times = times_ms[search_mask]
    return float(search_times[np.argmax(oriented_signal[search_mask])])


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

# По одной записи на человека: {"label", "amp": {(d, c): v}, "lat": {(d, c): v}}
subject_results = []

# (подпись, паттерн компоненты, info) — для полотна с топографиями
topo_entries = []

for center, person_idx in SUBJECTS:
    key = (center, person_idx)
    folder = DATA_FOLDERS_DICT[center][person_idx]
    comp_1based = SUBJECT_COMPONENTS.get(key, DEFAULT_COMPONENT)
    window = SUBJECT_AMP_WINDOWS.get(key, DEFAULT_AMP_WINDOW)

    print(f"\n=== center {center} / {folder}: компонента {comp_1based}, "
          f"окно {window[0]}-{window[1]} мс ===")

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

    # Знак компоненты определяется ОДИН раз по среднему всех трайлов этого человека
    erp_uV = epochs_vc.average().data[0] * 1e6
    component_sign = orientation_sign(erp_uV, times)
    print(f"  знак компоненты: {component_sign:+.0f} "
          f"(первый пик на {compute_p300_latency(erp_uV, times, ORIENT_POS_WINDOW, component_sign):.0f} мс)")

    amp_by_cell, lat_by_cell = {}, {}

    for d in DIRECTIONS:
        for c in CONTRASTS:
            sub_epochs = epochs_vc[f'direction == "{d}" and dE == {c}']
            if len(sub_epochs) == 0:
                print(f"  нет эпох для ({d}, dE = {c})")
                continue

            data_uV = sub_epochs.average().data[0] * 1e6
            amp_by_cell[(d, c)] = compute_p300_amplitude(data_uV, times, window, component_sign)
            lat_by_cell[(d, c)] = compute_p300_latency(data_uV, times, window, component_sign)

    subject_results.append({"label": folder, "amp": amp_by_cell, "lat": lat_by_cell})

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
    Делит амплитуды на среднее. Делается ДО построения графиков и подсчёта усов.

    mode="group"   — общий делитель на всех: среднее по всем людям и всем ячейкам.
    mode="subject" — свой делитель у каждого человека (его собственное среднее).
    """
    if mode is None:
        return

    if mode == "group":
        all_values = [
            v for rec in subject_results for v in rec["amp"].values() if not np.isnan(v)
        ]
        if not all_values:
            return
        scale = float(np.mean(all_values))
        print(f"\nНормировка амплитуд на среднее по группе: {scale:.4f} мкВ")
        for rec in subject_results:
            rec["amp"] = {k: v / scale for k, v in rec["amp"].items()}

    elif mode == "subject":
        print("\nНормировка амплитуд на собственное среднее каждого человека:")
        for rec in subject_results:
            values = [v for v in rec["amp"].values() if not np.isnan(v)]
            if not values:
                continue
            scale = float(np.mean(values))
            print(f"  {rec['label']}: {scale:.4f} мкВ")
            rec["amp"] = {k: v / scale for k, v in rec["amp"].items()}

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


def save_figure(fig, key):
    """Сохраняет фигуру, создавая папку при необходимости."""
    if not SAVE_FIG:
        return
    path = figure_path(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=SAVE_DPI, bbox_inches="tight")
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


def fit_and_annotate(ax, points_x, points_y, label):
    """
    Аппроксимирующая прямая по точкам отдельных испытуемых + статистика связи.

    Пишет коэффициенты на график и в консоль. Пирсон отвечает на вопрос о
    линейной связи, Спирмен — о монотонной (устойчив к выбросам), p-value —
    именно та величина, которая говорит, есть ли основания считать зависимость
    отличной от нуля, R² — какую долю разброса она объясняет.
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
        linewidth=1.2, linestyle="--", color="#333333", alpha=0.85, zorder=4,
    )

    ax.text(
        0.02, 0.97,
        f"y = {fit.slope:+.4g}·dE {fit.intercept:+.4g}\n"
        f"Pearson r = {fit.rvalue:+.2f} (p = {fit.pvalue:.3g}), R² = {fit.rvalue ** 2:.2f}\n"
        f"Spearman ρ = {rho:+.2f} (p = {rho_p:.3g})",
        transform=ax.transAxes, ha="left", va="top",
        fontsize=8, color="#444444", linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white",
                  edgecolor="#DDDDDD", alpha=0.85),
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
            marker="o", markersize=7.0, markerfacecolor="white",
            markeredgecolor=color, markeredgewidth=2.0,
            elinewidth=1.6, capsize=6, capthick=2.0,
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
        if SHOW_FIT_LINE:
            fit_and_annotate(ax, fit_x, fit_y, f"{suptitle} | {title}")

        n_str = f"{min(counts)}" if counts and min(counts) == max(counts) else \
                (f"{min(counts)}–{max(counts)}" if counts else "0")
        ax.text(
            0.98, 0.04, f"n = {n_str} subjects", transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, color="#8A8A8A",
        )

        ax.set_title(title, loc="left", fontsize=11, color="#333333", pad=8)
        ax.set_xticks(CONTRASTS)
        ax.set_xlim(min(CONTRASTS) - 1.5, max(CONTRASTS) + 1.5)
        ax.grid(True, axis="y", linewidth=0.6, color="#DDDDDD", alpha=0.9)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        if single or pos >= 2:
            ax.set_xlabel("Contrast (dE)")
        if single or pos % 2 == 0:
            ax.set_ylabel(ylabel)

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


amp_ylabel = "P300 Peak Amplitude (µV)" if AMP_NORM is None else \
             f"P300 Peak Amplitude (normalized, {AMP_NORM} mean)"

fig_amp = plot_group_measure(
    subject_results,
    field="amp",
    ylabel=amp_ylabel,
    suptitle=f"Group P300 Amplitude vs Contrast — {len(SUBJECTS)} subjects",
    color=AMP_COLOR,
    legend_label="Mean across subjects (±SD)",
)

fig_lat = plot_group_measure(
    subject_results,
    field="lat",
    ylabel="P300 Peak Latency (ms)",
    suptitle=f"Group P300 Latency vs Contrast — {len(SUBJECTS)} subjects",
    color=LAT_COLOR,
    legend_label="Mean across subjects (±SD)",
)

# --- То же самое, но направления объединены в один график ---
fig_amp_all = plot_group_measure(
    subject_results,
    field="amp",
    ylabel=amp_ylabel,
    suptitle=f"P300 Amplitude vs Contrast, directions pooled — {len(SUBJECTS)} subjects",
    color=AMP_COLOR,
    legend_label="Mean across subjects (±SD)",
    panels=[None],
)

fig_lat_all = plot_group_measure(
    subject_results,
    field="lat",
    ylabel="P300 Peak Latency (ms)",
    suptitle=f"P300 Latency vs Contrast, directions pooled — {len(SUBJECTS)} subjects",
    color=LAT_COLOR,
    legend_label="Mean across subjects (±SD)",
    panels=[None],
)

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
save_figure(fig_amp, "amplitude")
save_figure(fig_lat, "latency")
save_figure(fig_amp_all, "amplitude_pooled")
save_figure(fig_lat_all, "latency_pooled")
save_figure(fig_topo, "topomaps")

plt.show()