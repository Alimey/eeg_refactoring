"""
Обучает единый xDAWN-фильтр (на всех эпохах сразу, без разбиения по контрастам)
и строит по 3 полотна на каждую выбранную компоненту (ERP, амплитуда P300,
латентность P300) плюс отдельное полотно с топографией этой компоненты.
Полотна ERP/амплитуды/латентности — 2х2: по одному графику на направление,
разноцветные линии на ERP — контрасты.
"""


import mne
import numpy as np
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

from mne.preprocessing import Xdawn
from clock_sync import fit_clock
from event_filtering import filter_bad_json_events


#####################
# Параметры скрипта #
#####################

TARGET_CENTER = 1
TARGET_PERSON = 2
SAVE_FIG = True

# Номера компонент xDAWN для построения и сохранения графиков (нумерация с 1 до N_COMPONENTS)
COMPONENTS_TO_PLOT = [1]

# Окно, в котором ищутся амплитуда и латентность пика
AMP_START = 70
AMP_END = 180

# Окно, по которому один раз определяется знак компоненты xDAWN
ORIENT_START = AMP_START
ORIENT_END = AMP_END

# Радиус сферы головы для топографии, м. None — подобрать автоматически так,
# чтобы все электроды оказались внутри контура головы.
TOPO_SPHERE = None

# Порог невязки при выравнивании EEG-триггеров и JSON-стимулов, мс
ALIGN_MAX_ISI_ERR_MS = 25.0

XDAWN_TRAIN_START = 70
XDAWN_TRAIN_END = 180

BASE_DATA_DIR = Path(f'data/center_{TARGET_CENTER}')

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


def orientation_sign(data_uV, times_ms):
    """Знак компоненты (xDAWN) по среднему в окне ORIENT_START..ORIENT_END."""
    orient_mask = (times_ms >= ORIENT_START) & (times_ms <= ORIENT_END)
    return -1.0 if np.mean(data_uV[orient_mask]) < 0 else 1.0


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


def compute_p300_amplitude(data_uV, times_ms, sign=None):
    """
    Извлекает пиковую амплитуду P300 (в мкВ) в окне AMP_START..AMP_END.
    sign задаётся снаружи (один раз на компоненту), чтобы знак не переопределялся
    шумом на каждом усреднении/трайле.
    """
    if data_uV is None or len(data_uV) == 0:
        return np.nan

    if sign is None:
        sign = orientation_sign(data_uV, times_ms)
    oriented_signal = data_uV * sign

    search_mask = (times_ms >= AMP_START) & (times_ms <= AMP_END)
    return float(np.max(oriented_signal[search_mask]))


def compute_p300_latency(data_uV, times_ms, sign=None):
    """
    Извлекает латентность пика P300 (в мс) в окне AMP_START..AMP_END.
    """
    if data_uV is None or len(data_uV) == 0:
        return np.nan

    if sign is None:
        sign = orientation_sign(data_uV, times_ms)
    oriented_signal = data_uV * sign

    search_mask = (times_ms >= AMP_START) & (times_ms <= AMP_END)
    search_times = times_ms[search_mask]
    return float(search_times[np.argmax(oriented_signal[search_mask])])


def jackknife_se(trial_data_uV, times_ms, measure_func, sign):
    """
    Стандартная ошибка нелинейной меры (пик/латентность), измеренной НА СРЕДНЕМ.

    Метод складных ножей (Miller, Patterson & Ulrich, 1998): строим n leave-one-out
    средних, измеряем меру на каждом, SE = sqrt((n-1)/n * sum((theta_i - mean)^2)).
    Это корректная оценка разброса именно той величины, которая нарисована точкой,
    в отличие от SEM по одиночным трайлам.
    """
    n = len(trial_data_uV)
    if n < 2:
        return np.nan

    total = np.sum(trial_data_uV, axis=0)
    values = np.array([
        measure_func((total - trial_data_uV[i]) / (n - 1), times_ms, sign)
        for i in range(n)
    ])
    return float(np.sqrt((n - 1) / n * np.sum((values - values.mean()) ** 2)))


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


def person_process(folder_name):
    """Обработка данных от 1 человека"""

    input_folder = BASE_DATA_DIR / folder_name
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


#######################
# Препроцессинг людей #
#######################

subject_folder = DATA_FOLDERS_DICT[TARGET_CENTER][TARGET_PERSON]
all_epochs = person_process(subject_folder)


#########
# xDAWN #
#########

train_epochs = all_epochs.copy().crop(
    tmin=XDAWN_TRAIN_START / 1000.0,
    tmax=XDAWN_TRAIN_END / 1000.0
)

N_COMPONENTS = 4

# Вариант A: xDAWN обучается на ОДНОМ классе "stim" по всем эпохам сразу, без
# разбиения по dE. Так фильтр не подгоняется под конкретный контраст и его
# одинаково честно применять к эпохам любого dE — как раньше с TRCA.
event_id_xdawn = {"stim": 1}
xdawn_events = train_epochs.events.copy()
xdawn_events[:, 2] = 1

train_epochs_xdawn = mne.EpochsArray(
    data=train_epochs.get_data(),
    info=train_epochs.info,
    events=xdawn_events,
    event_id=event_id_xdawn,
    tmin=train_epochs.tmin,
    verbose=False,
)

xd = Xdawn(n_components=N_COMPONENTS, correct_overlap=False)
xd.fit(train_epochs_xdawn)

# Единый фильтр/паттерн на все эпохи (аналог W_top для TRCA)
W_top = xd.filters_["stim"][:N_COMPONENTS]       # (N_COMPONENTS, n_channels)
patterns = xd.patterns_["stim"][:N_COMPONENTS]   # (N_COMPONENTS, n_channels)

full_data = all_epochs.get_data()
times = all_epochs.times * 1000

# Проекция всех эпох (всех контрастов) в компоненты одним и тем же фильтром
vchans = np.einsum('kc,nct->knt', W_top, full_data)  # (N_COMPONENTS, n_epochs, n_times)


########
# PLOT #
########

if SAVE_FIG:
    save_dir = Path("test_results") / f"center_{TARGET_CENTER}_{subject_folder}"
    save_dir.mkdir(parents=True, exist_ok=True)

# Каналы с реальными координатами — только они идут в топографию
picks_topo = topomap_picks(all_epochs.info)
info_topo = mne.pick_info(all_epochs.info, picks_topo)
topo_sphere = TOPO_SPHERE if TOPO_SPHERE is not None else head_radius(info_topo)

for comp_idx_1based in COMPONENTS_TO_PLOT:
    comp_idx = comp_idx_1based - 1

    info_vc = mne.create_info(
        ch_names=[f"xDAWN_Comp_{comp_idx + 1}"],
        sfreq=all_epochs.info["sfreq"],
        ch_types=["eeg"]
    )
    epochs_vc = mne.EpochsArray(
        data=vchans[comp_idx][:, np.newaxis, :],
        info=info_vc, 
        tmin=all_epochs.tmin, 
        metadata=all_epochs.metadata,
        verbose=False
    )

    # Знак компоненты определяется ОДИН раз по среднему всех трайлов
    component_sign = orientation_sign(epochs_vc.average().data[0] * 1e6, times)

    # --- Топография паттерна этой компоненты (отдельное полотно) ---
    fig_topo, ax_topo = plt.subplots(figsize=(5, 5))
    im_topo, cn_topo = mne.viz.plot_topomap(
        patterns[comp_idx][picks_topo],
        info_topo,
        axes=ax_topo,
        show=False,
        sphere=topo_sphere,
        extrapolate="head",
        contours=6,
    )
    # Заливка и изолинии обрезаются ровно контуром головы
    clip_to_head(ax_topo, im_topo, cn_topo, topo_sphere)
    fig_topo.suptitle(
        f"xDAWN Component {comp_idx + 1} Pattern — Subject: {subject_folder}",
        fontweight="bold"
    )
    fig_topo.tight_layout()

    # 3 полотна 2x2: каждая ось - направление, разноцветные линии на ERP - контрасты
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes = axes.flatten()

    fig_amp, axes_amp = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes_amp = axes_amp.flatten()

    fig_lat, axes_lat = plt.subplots(2, 2, figsize=(14, 10), sharex=True, sharey=True)
    axes_lat = axes_lat.flatten()

    for d_idx, d in enumerate(DIRECTIONS):
        ax = axes[d_idx]
        ax_amp = axes_amp[d_idx]
        ax_lat = axes_lat[d_idx]

        amps_dict = {}
        amps_sem_dict = {}
        lat_dict = {}
        lat_sem_dict = {}

        for c in CONTRASTS:
            sub_epochs = epochs_vc[f'direction == "{d}" and dE == {c}']
            n_trials = len(sub_epochs)

            if n_trials > 0:
                evoked = sub_epochs.average()
                data_uV = evoked.data[0] * 1e6
                amps_dict[c] = compute_p300_amplitude(data_uV, times, component_sign)
                lat_dict[c] = compute_p300_latency(data_uV, times, component_sign)

                # Усы: SE меры, измеренной на СРЕДНЕМ (метод складных ножей),
                # а не SEM по одиночным трайлам
                trial_data_uV = sub_epochs.get_data()[:, 0, :] * 1e6
                amps_sem_dict[c] = jackknife_se(
                    trial_data_uV, times, compute_p300_amplitude, component_sign
                )
                lat_sem_dict[c] = jackknife_se(
                    trial_data_uV, times, compute_p300_latency, component_sign
                )

                ax.plot(
                    times,
                    data_uV,
                    linewidth=1.8,
                    label=f"dE = {c} (N = {n_trials})"
                )
            else:
                amps_dict[c] = np.nan
                amps_sem_dict[c] = np.nan
                lat_dict[c] = np.nan
                lat_sem_dict[c] = np.nan

        # --- Оформление ERP подграфика ---
        ax.axvspan(
            XDAWN_TRAIN_START, XDAWN_TRAIN_END, color="red", alpha=0.1,
            label=f"xDAWN Train Window ({XDAWN_TRAIN_START}–{XDAWN_TRAIN_END} ms)"
        )
        ax.axvspan(
            AMP_START, AMP_END, color="blue", alpha=0.1,
            label=f"Amplitude/Latency Search Window ({AMP_START}–{AMP_END} ms)"
        )
        ax.axhline(0, color="black", linestyle="--", alpha=0.4)
        ax.axvline(0, color="black", linestyle="--", alpha=0.4)
        ax.set_title(f"Direction: {d}")
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Amplitude (µV)")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper right", fontsize=8)

        # --- P300 amplitude vs contrast ---
        valid_contrasts = [c for c in CONTRASTS if not np.isnan(amps_dict[c])]
        ax_amp.errorbar(
            valid_contrasts,
            [amps_dict[c] for c in valid_contrasts],
            yerr=[amps_sem_dict[c] for c in valid_contrasts],
            marker="o", linewidth=2.0, color="purple", capsize=4,
            label="P300 Peak (±SE, jackknife)"
        )
        ax_amp.set_title(f"P300 Amplitude — Direction: {d}")
        ax_amp.set_xlabel("Contrast (dE)")
        ax_amp.set_ylabel("P300 Peak Amplitude (µV)")
        ax_amp.set_xticks(CONTRASTS)
        ax_amp.grid(True, linestyle=":", alpha=0.6)
        ax_amp.legend(loc="upper left", fontsize=8)

        # --- P300 latency vs contrast ---
        ax_lat.errorbar(
            valid_contrasts,
            [lat_dict[c] for c in valid_contrasts],
            yerr=[lat_sem_dict[c] for c in valid_contrasts],
            marker="o", linewidth=2.0, color="teal", capsize=4,
            label="P300 Latency (±SE, jackknife)"
        )
        ax_lat.set_title(f"P300 Latency — Direction: {d}")
        ax_lat.set_xlabel("Contrast (dE)")
        ax_lat.set_ylabel("P300 Peak Latency (ms)")
        ax_lat.set_xticks(CONTRASTS)
        ax_lat.grid(True, linestyle=":", alpha=0.6)
        ax_lat.legend(loc="upper left", fontsize=8)

    # --- Заголовки полотен и layout ---
    fig.suptitle(f"xDAWN Component {comp_idx + 1} ERP — Subject: {subject_folder}", fontsize=14, fontweight="bold")
    fig.tight_layout()

    fig_amp.suptitle(f"xDAWN Component {comp_idx + 1} P300 Amplitude vs Contrast — Subject: {subject_folder}", fontsize=14, fontweight="bold")
    fig_amp.tight_layout()

    fig_lat.suptitle(f"xDAWN Component {comp_idx + 1} P300 Latency vs Contrast — Subject: {subject_folder}", fontsize=14, fontweight="bold")
    fig_lat.tight_layout()

    # --- Сохранение ---
    if SAVE_FIG:
        dirs_str = "_".join([d.replace("+", "pos_").replace("-", "neg_") for d in DIRECTIONS])

        fig_topo.savefig(save_dir / f"xdawn_comp_{comp_idx + 1}_topomap.png", dpi=300, bbox_inches="tight")
        fig.savefig(save_dir / f"xdawn_comp_{comp_idx + 1}_dirs_{dirs_str}.png", dpi=300, bbox_inches="tight")
        fig_amp.savefig(save_dir / f"xdawn_comp_{comp_idx + 1}_p300_amplitude_dirs_{dirs_str}.png", dpi=300, bbox_inches="tight")
        fig_lat.savefig(save_dir / f"xdawn_comp_{comp_idx + 1}_p300_latency_dirs_{dirs_str}.png", dpi=300, bbox_inches="tight")

        print(f"Сохранены графики для компоненты {comp_idx + 1}")

    plt.show()