"""Выбор ICA и оценка альфа-фазы в непрерывной записи."""

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA, read_ica
from scipy.signal import hilbert, welch


OCCIPITAL = ("O1", "Oz", "O2")
CENTRAL = ("C3", "Cz", "C4")
ALPHA_BAND_HZ = (8, 12)


def read_eeg(path):
    raw = mne.io.read_raw_bdf(path, preload=False)
    raw.set_montage("standard_1020", match_case=False, on_missing="warn")
    eeg = mne.pick_types(raw.info, eeg=True, exclude="bads")
    picks = []
    for i in eeg:
        position = raw.info["chs"][i]["loc"][:3]
        if np.isfinite(position).all() and np.linalg.norm(position) > 0:
            picks.append(i)
    if len(picks) < 4:
        raise ValueError(f"{path}: нужно минимум четыре EEG-канала с координатами для ICA.")
    raw.pick(picks).load_data()
    return raw


def roi_indices(names, roi):
    roi_names = {name.lower() for name in roi}
    return [i for i, name in enumerate(names) if name.lower() in roi_names]


def save_figures(figures, folder, name):
    for i, figure in enumerate(np.atleast_1d(figures), start=1):
        figure.savefig(folder / f"{name}_{i:02}.png", dpi=130, bbox_inches="tight")
        plt.close(figure)


def plot_component_diagnostics(ica, diagnostic, index, freqs, spectrum):
    fig, (map_ax, spectrum_ax) = plt.subplots(1, 2, figsize=(8, 3.2),
                                              width_ratios=(1, 1.6), layout="constrained")
    ica.plot_components(picks=[index], inst=diagnostic, axes=map_ax, show=False)
    power_db = 10 * np.log10(np.where(spectrum > 0, spectrum, np.nan))
    spectrum_ax.axvspan(*ALPHA_BAND_HZ, color="#4477AA", alpha=0.15)
    spectrum_ax.axvline(diagnostic.info["lowpass"], color="0.7", linestyle="--")
    spectrum_ax.plot(freqs, power_db, color="0.15")
    spectrum_ax.set(title="Спектр", xlabel="Частота (Гц)",
                    ylabel="Мощность (дБ отн. 1 у.е.²/Гц)", xlim=(0, 50))
    return fig


def fit_alpha_ica(diagnostic):
    """Выбирает число устойчивых PCA-компонент для FastICA на EEG-каналах."""
    data = diagnostic.get_data(reject_by_annotation="omit")
    if data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError("Для ICA нужны конечные данные ЭЭГ после исключения плохих интервалов.")
    variances = np.maximum(np.linalg.eigvalsh(np.cov(data))[::-1], 0)
    del data
    # MNE использует один масштаб для EEG-каналов и считает матрицу смешивания
    # неустойчивой при отношении наибольшей дисперсии к наименьшей от 10⁶.
    n_stable = np.count_nonzero(variances > variances[0] * 1e-6)
    if n_stable < 2:
        raise ValueError(
            f"После предобработки ЭЭГ имеет {n_stable} устойчивых PCA-компонент. "
            "Для разделения источников ICA нужны хотя бы две. "
            "Проверьте, есть ли независимый сигнал на нескольких каналах."
        )

    variance_fraction = variances.cumsum() / variances.sum()
    n_at_99_percent = np.searchsorted(variance_fraction, 0.99, side="right") + 1
    n_components = min(n_at_99_percent, n_stable)
    if n_at_99_percent == 1:
        n_components = n_stable
        mne.utils.logger.info(
            f"Первая PCA-компонента объясняет {variance_fraction[0]:.3%} дисперсии. "
            f"Для ICA используются все устойчивые компоненты ({n_components})."
        )
    return ICA(n_components=int(n_components), method="fastica", random_state=42,
               max_iter=1000).fit(diagnostic)


def inspect_ica(raw, folder, n_plots, show_sources):
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "alpha-ica.fif"
    # Диагностические спектры показываются на той же полосе, что и при обучении.
    diagnostic = raw.copy().resample(128, npad="auto").filter(1, 40)
    if model_path.is_file():
        ica = read_ica(model_path)
    else:
        ica = fit_alpha_ica(diagnostic)
        ica.save(model_path)
    components = ica.get_components()
    names = ica.ch_names
    occipital = roi_indices(names, OCCIPITAL)
    central = roi_indices(names, CENTRAL)
    if not occipital:
        raise ValueError("В ICA отсутствуют каналы O1/Oz/O2 для определения знака.")
    sources = ica.get_sources(diagnostic).get_data()
    freqs, power = welch(sources, fs=diagnostic.info["sfreq"],
                         nperseg=min(sources.shape[1], 512), axis=-1)
    band = (freqs >= ALPHA_BAND_HZ[0]) & (freqs <= ALPHA_BAND_HZ[1])
    flanks = ((freqs >= 5) & (freqs <= 7)) | ((freqs >= 13) & (freqs <= 16))
    rows = []
    for i, spectrum in enumerate(power):
        topography = components[:, i]
        posterior_rms = np.sqrt(np.mean(topography[occipital] ** 2))
        central_rms = np.sqrt(np.mean(topography[central] ** 2)) if central else np.nan
        peak_power = spectrum[band].max()
        flank_power = spectrum[flanks].mean()
        rows.append(dict(ica_index=i, peak_hz=freqs[band][spectrum[band].argmax()],
                         alpha_peak_to_flanks=peak_power / flank_power if flank_power else np.nan,
                         strongest_channel=names[np.abs(topography).argmax()],
                         occipital_to_central_rms=posterior_rms / central_rms if central_rms else np.nan))
    pd.DataFrame(rows).to_csv(folder / "ica_candidates.csv", index=False)

    save_figures(ica.plot_components(inst=diagnostic, show=False), folder, "topographies")
    for i in range(min(n_plots, ica.n_components_)):
        figure = plot_component_diagnostics(ica, diagnostic, i, freqs, power[i])
        save_figures(figure, folder, f"ICA{i:03}_properties")
    if show_sources:
        ica.plot_sources(diagnostic, block=True)


def read_alpha_phase(raw, model_path, index):
    ica = read_ica(model_path)
    if not 0 <= index < ica.n_components_:
        raise ValueError(f"ICA {index} вне диапазона 0…{ica.n_components_ - 1} для {model_path}")
    posterior = roi_indices(ica.ch_names, OCCIPITAL)
    if not posterior:
        raise ValueError(f"В {model_path} нет каналов O1/Oz/O2 для определения знака.")
    topography = ica.get_components()[:, index]
    anchor = topography[posterior].mean()
    if abs(anchor) <= 1e-6 * np.abs(topography).max():
        raise ValueError(f"Знак ICA {index} по O1/Oz/O2 не определён. Проверьте топографию.")
    sign = float(np.sign(anchor))
    # ICA обучена на отдельной фильтрованной копии. Фаза берётся из исходной
    # непрерывной записи в исходных отсчётах, без ресемплинга эпох.
    source = ica.get_sources(raw).get_data(picks=[index])[0]
    bandpassed = mne.filter.filter_data(sign * source, raw.info["sfreq"], *ALPHA_BAND_HZ)
    analytic = hilbert(bandpassed)
    return analytic, raw.first_samp, raw.info["sfreq"], sign


def phase_at_events(analytic, events, first_samp, sfreq, latency_ms):
    delay = int(round(latency_ms * sfreq / 1000))
    indices = np.asarray(events, dtype=np.int64) - first_samp + delay
    # По одной секунде с обоих концов отбрасываем из-за краевых эффектов фильтра.
    margin = int(np.ceil(sfreq))
    valid = (indices >= margin) & (indices < len(analytic) - margin)
    samples = np.full(len(indices), complex(np.nan, np.nan))
    samples[valid] = analytic[indices[valid]]
    envelope = np.abs(samples)
    # Фаза arg(Hilbert) равна 0° на максимуме cos. Сдвиг даёт синусную конвенцию.
    phase_deg = (np.rad2deg(np.angle(samples)) + 90) % 360
    phase_deg[envelope == 0] = np.nan
    return phase_deg, envelope, delay
