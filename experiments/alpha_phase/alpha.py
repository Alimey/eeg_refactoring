"""Выбор SSD и оценка альфа-фазы в непрерывной записи."""

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.signal import hilbert, welch


OCCIPITAL = ("O1", "Oz", "O2")
ALPHA_BAND_HZ = (8, 12)
ALPHA_PEAK_SEARCH_HZ = (8, 13)
PHASE_HALF_BANDWIDTH_HZ = 2.0
SSD_FLANKS_HZ = ((6, 8), (12, 14))
SSD_N_CANDIDATES = 5
SSD_TRANSITION_HZ = 0.5
SSD_DIRECTORY = "ssd_8_12_flanks_6_8_12_14"
SKIP_ANNOTATIONS = ("edge", "bad_acq_skip", "BAD_alpha_artifact")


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
        raise ValueError(f"{path}: нужно минимум четыре EEG-канала с координатами для SSD.")
    raw.pick(picks).load_data()
    return raw


def find_bad_intervals(raw):
    """Detect gross excursions in one-second windows, in seconds from recording start."""
    sfreq = raw.info["sfreq"]
    width = round(sfreq)
    data = raw.get_data()
    complete, remainder = divmod(raw.n_times, width)
    ranges = np.ptp(data[:, :complete * width].reshape(len(raw.ch_names), complete, width), axis=2)
    if remainder:
        ranges = np.column_stack((ranges, np.ptp(data[:, complete * width:], axis=1)))
    typical = np.median(ranges, axis=1)
    common = np.median(ranges, axis=0)
    # Absolute floors (volts) keep ordinary EEG and blinks out of this gross-artifact check.
    local_bad = np.any(ranges > np.maximum(12 * typical, 1500e-6)[:, None], axis=0)
    common_bad = common > max(8 * np.median(common), 250e-6)
    bad = np.flatnonzero(local_bad | common_bad)
    groups = np.split(bad, np.flatnonzero(np.diff(bad) > 16) + 1)
    intervals = []
    for group in groups:
        if group.size:
            start = max(0.0, group[0] * width / sfreq - 2)
            stop = min(raw.n_times / sfreq, (group[-1] + 1) * width / sfreq + 2)
            intervals.append([start, stop])
    return intervals


def roi_indices(names, roi):
    roi_names = {name.lower() for name in roi}
    return [i for i, name in enumerate(names) if name.lower() in roi_names]


def fit_alpha_ssd(diagnostic):
    """Solve the SSD variance ratio using the two explicit flanking bands."""
    covariances = []
    for band in (ALPHA_BAND_HZ, *SSD_FLANKS_HZ):
        filtered = diagnostic.copy().filter(
            *band, l_trans_bandwidth=SSD_TRANSITION_HZ, h_trans_bandwidth=SSD_TRANSITION_HZ,
            skip_by_annotation=SKIP_ANNOTATIONS, verbose=False,
        )
        data = filtered.get_data(reject_by_annotation="omit")
        if data.shape[1] < 2 or not np.isfinite(data).all():
            raise ValueError("SSD requires usable finite EEG samples.")
        covariances.append(np.cov(data))
    signal, lower, upper = covariances
    noise = lower + upper
    values, vectors = np.linalg.eigh(noise)
    stable = values > values[-1] * 1e-6
    if not stable.any():
        raise ValueError("SSD flanking-band covariance has no stable directions.")
    whitening = vectors[:, stable] / np.sqrt(values[stable])
    ratios, directions = np.linalg.eigh(whitening.T @ signal @ whitening)
    filters = whitening @ directions[:, ::-1]
    # Scale the filters to unit Euclidean norm so projected signals retain voltage units.
    filters /= np.linalg.norm(filters, axis=0)
    patterns = signal @ filters @ np.linalg.pinv(filters.T @ signal @ filters, hermitian=True)
    return filters, patterns, ratios[::-1]


def inspect_ssd(raw, folder, n_plots, show_sources, force_refit=False):
    folder.mkdir(parents=True, exist_ok=True)
    model_path = folder / "alpha-ssd.npz"
    diagnostic = raw.copy().resample(128, npad="auto")
    if model_path.is_file() and not force_refit:
        with np.load(model_path) as model:
            filters, patterns, ratios = (model[key] for key in ("filters", "patterns", "ratios"))
            if list(model["channels"]) != diagnostic.ch_names:
                raise ValueError("SSD model channels differ from the recording.")
            force_refit = model.get("transition_hz") != SSD_TRANSITION_HZ
    if not model_path.is_file() or force_refit:
        filters, patterns, ratios = fit_alpha_ssd(diagnostic)
    sources = filters.T @ diagnostic.get_data(reject_by_annotation="omit")
    freqs, power = welch(sources, fs=diagnostic.info["sfreq"],
                         nperseg=min(sources.shape[1], 512), axis=-1)
    posterior = roi_indices(diagnostic.ch_names, OCCIPITAL)
    fraction = (patterns[posterior] ** 2).sum(axis=0) / np.maximum(
        (patterns ** 2).sum(axis=0), np.finfo(float).tiny,
    )
    scores = pd.DataFrame(dict(ssd_index=np.arange(len(ratios)), variance_ratio=ratios,
                               occipital_fraction=fraction))
    scores.to_csv(folder / "ssd_scores.csv", index=False)
    scores.head(SSD_N_CANDIDATES).to_csv(folder / "ssd_candidates.csv", index=False)
    np.savez(model_path, channels=diagnostic.ch_names, filters=filters, patterns=patterns,
             ratios=ratios, transition_hz=SSD_TRANSITION_HZ)
    for index in range(min(n_plots, len(ratios))):
        fig, (map_ax, spectrum_ax) = plt.subplots(1, 2, figsize=(8, 3.2), layout="constrained")
        mne.viz.plot_topomap(patterns[:, index], diagnostic.info, axes=map_ax, show=False)
        map_ax.set_title(f"SSD {index}")
        spectrum_ax.plot(freqs, 10 * np.log10(np.maximum(power[index], np.finfo(float).tiny)))
        spectrum_ax.axvspan(*ALPHA_BAND_HZ, alpha=0.25, color="tab:blue")
        for flank in SSD_FLANKS_HZ:
            spectrum_ax.axvspan(*flank, alpha=0.2, color="tab:orange")
        spectrum_ax.set(xlim=(3, 25), xlabel="Hz", ylabel="PSD (dB)")
        fig.savefig(folder / f"SSD{index:03}_properties_01.png", dpi=130)
        plt.close(fig)
    if show_sources:
        info = mne.create_info([f"SSD{i:03}" for i in range(len(ratios))], diagnostic.info["sfreq"])
        projected = filters.T @ diagnostic.get_data(reject_by_annotation="NaN")
        mne.io.RawArray(projected, info).plot(scalings="auto", block=True)


def dominant_alpha_peak(source, segments, sfreq):
    """Estimate a Welch spectrum without joining across bad intervals."""
    window = round(4 * sfreq)
    total_power = None
    for start, stop in segments:
        length = stop - start
        if length < window:
            continue
        overlap = window // 2
        n_windows = 1 + (length - window) // (window - overlap)
        freqs, power = welch(source[start:stop], fs=sfreq, nperseg=window, noverlap=overlap)
        total_power = n_windows * power if total_power is None else total_power + n_windows * power
    if total_power is None:
        raise ValueError("Alpha peak estimation requires a clean segment of at least four seconds.")
    low, high = ALPHA_PEAK_SEARCH_HZ
    band = (freqs >= low) & (freqs <= high)
    if not band.any() or not np.isfinite(total_power[band]).all() or total_power[band].max() <= 0:
        raise ValueError("No spectral power available in the alpha peak search band.")
    return float(freqs[band][np.argmax(total_power[band])])


def read_alpha_phase(raw, model_path, index):
    with np.load(model_path) as model:
        channels = list(model["channels"])
        if not 0 <= index < model["filters"].shape[1]:
            raise ValueError(f"SSD index {index} is out of range for {model_path}.")
        weights = model["filters"][:, index]
        pattern = model["patterns"][:, index]
    posterior = roi_indices(channels, OCCIPITAL)
    if not posterior:
        raise ValueError(f"{model_path}: SSD sign requires O1, Oz or O2.")
    anchor = pattern[posterior].mean()
    if abs(anchor) <= 1e-6 * np.abs(pattern).max():
        raise ValueError(f"{model_path}: SSD {index} has no reliable occipital sign.")
    sign = float(np.sign(anchor))
    source = weights @ raw.get_data(picks=channels, reject_by_annotation="NaN")
    analytic, peak_hz, phase_band = alpha_analytic(sign * source, raw.info["sfreq"])
    return analytic, raw.first_samp, raw.info["sfreq"], sign, peak_hz, phase_band


def alpha_analytic(source, sfreq):
    margin = int(np.ceil(2 * sfreq))
    analytic = np.full(source.shape, complex(np.nan, np.nan))
    boundaries = np.flatnonzero(np.diff(np.r_[False, np.isfinite(source), False]))
    segments = boundaries.reshape(-1, 2)
    peak_hz = dominant_alpha_peak(source, segments, sfreq)
    phase_band = (peak_hz - PHASE_HALF_BANDWIDTH_HZ, peak_hz + PHASE_HALF_BANDWIDTH_HZ)
    for start, stop in segments:
        if stop - start <= 2 * margin:
            continue
        bandpassed = mne.filter.filter_data(
            source[start:stop], sfreq, *phase_band,
            l_trans_bandwidth=1.0, h_trans_bandwidth=1.0, verbose=False,
        )
        analytic[start + margin:stop - margin] = hilbert(bandpassed)[margin:-margin]
    return analytic, peak_hz, phase_band


def phase_at_events(analytic, events, first_samp, sfreq, latency_ms):
    delay = int(np.floor(latency_ms * sfreq / 1000 + 0.5))
    indices = np.asarray(events, dtype=np.int64) - first_samp + delay
    # По одной секунде с обоих концов отбрасываем из-за краевых эффектов фильтра.
    margin = int(np.ceil(sfreq))
    valid = (indices >= margin) & (indices < len(analytic) - margin)
    samples = np.full(len(indices), complex(np.nan, np.nan))
    samples[valid] = analytic[indices[valid]]
    envelope = np.abs(samples)
    # Hilbert phase is zero at the positive peak and 180 degrees at the trough.
    phase_deg = np.rad2deg(np.angle(samples)) % 360
    phase_deg[envelope == 0] = np.nan
    return phase_deg, envelope, delay
