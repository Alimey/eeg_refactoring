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
ICA_BAND_HZ = (2, 40)
ICA_N_COMPONENTS = 20
ICA_N_CANDIDATES = 5
ICA_DIRECTORY = f"ica_{ICA_BAND_HZ[0]}_{ICA_BAND_HZ[1]}_{ICA_N_COMPONENTS}"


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
    """Обучает FastICA на 20 устойчивых измерениях ЭЭГ."""
    data = diagnostic.get_data(reject_by_annotation="omit")
    if data.shape[1] < 2 or not np.isfinite(data).all():
        raise ValueError("Для ICA нужны конечные данные ЭЭГ после исключения плохих интервалов.")
    variances = np.maximum(np.linalg.eigvalsh(np.cov(data))[::-1], 0)
    del data
    # MNE использует один масштаб для EEG-каналов и считает матрицу смешивания
    # неустойчивой при отношении наибольшей дисперсии к наименьшей от 10⁶.
    n_stable = np.count_nonzero(variances > variances[0] * 1e-6)
    if n_stable < ICA_N_COMPONENTS:
        raise ValueError(f"Доступно устойчивых PCA-компонент: {n_stable}; "
                         f"для этого анализа нужно {ICA_N_COMPONENTS}.")
    return ICA(n_components=ICA_N_COMPONENTS, method="fastica", random_state=42,
               max_iter=1000).fit(diagnostic)


def rank_alpha_components(names, components, freqs, power):
    """Ранжирует компоненты по выраженности пика и доле весов на O1/O2."""
    occipital = roi_indices(names, ("O1", "O2"))
    if not occipital:
        raise ValueError("Для отбора затылочной альфы нужен хотя бы один канал O1 или O2.")
    posterior = roi_indices(names, OCCIPITAL)
    central = roi_indices(names, CENTRAL)
    band = (freqs >= ALPHA_BAND_HZ[0]) & (freqs <= ALPHA_BAND_HZ[1])
    flanks = ((freqs >= 5) & (freqs <= 7)) | ((freqs >= 13) & (freqs <= 16))
    if not band.any() or not flanks.any():
        raise ValueError("Недостаточно частотных отсчётов для оценки альфа-пика.")

    rows = []
    for i, spectrum in enumerate(power):
        topography = components[:, i]
        weights_squared = topography ** 2
        total_weight = weights_squared.sum()
        occipital_fraction = weights_squared[occipital].sum() / total_weight if total_weight else 0
        posterior_rms = np.sqrt(weights_squared[posterior].mean())
        central_rms = np.sqrt(weights_squared[central].mean()) if central else np.nan
        peak_index = spectrum[band].argmax()
        peak_power = spectrum[band][peak_index]
        flank_power = spectrum[flanks].mean()
        total_power = peak_power + flank_power
        prominence = max(0, (peak_power - flank_power) / total_power) if total_power else 0
        rows.append(dict(
            ica_index=i, peak_hz=freqs[band][peak_index],
            alpha_peak_to_flanks=peak_power / flank_power if flank_power else np.nan,
            alpha_peak_prominence=prominence, occipital_weight_fraction=occipital_fraction,
            alpha_score=prominence * occipital_fraction,
            strongest_channel=names[np.abs(topography).argmax()],
            occipital_to_central_rms=posterior_rms / central_rms if central_rms > 0 else np.nan,
        ))
    ranked = pd.DataFrame(rows).sort_values(["alpha_score", "ica_index"], ascending=[False, True])
    return ranked.assign(rank=np.arange(1, len(ranked) + 1))


def inspect_ica(raw, folder, n_plots, show_sources):
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "alpha-ica.fif"
    # Диагностические спектры показываются на той же полосе, что и при обучении.
    diagnostic = raw.copy().resample(128, npad="auto").filter(*ICA_BAND_HZ)
    if model_path.is_file():
        ica = read_ica(model_path)
    else:
        ica = fit_alpha_ica(diagnostic)
        ica.save(model_path)
    if ica.n_components_ != ICA_N_COMPONENTS:
        raise ValueError(f"{model_path}: ожидалось {ICA_N_COMPONENTS} компонент.")
    sources = ica.get_sources(diagnostic).get_data()
    freqs, power = welch(sources, fs=diagnostic.info["sfreq"],
                         nperseg=min(sources.shape[1], 512), axis=-1)
    ranked = rank_alpha_components(ica.ch_names, ica.get_components(), freqs, power)
    ranked.to_csv(folder / "ica_scores.csv", index=False)
    ranked.head(ICA_N_CANDIDATES).to_csv(folder / "ica_candidates.csv", index=False)

    save_figures(ica.plot_components(inst=diagnostic, show=False), folder, "topographies")
    for i in ranked["ica_index"].head(n_plots):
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
