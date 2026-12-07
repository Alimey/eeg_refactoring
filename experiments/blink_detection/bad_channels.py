"""Поиск плоских, шумных и дрейфующих каналов; сферическая интерполяция."""

import mne
import numpy as np
import pandas as pd
from blink_detection import settings as cfg
from blink_detection.channels import base_name, find_channels


def channel_report(raw, manual=()):
    picks = mne.pick_types(raw.info, eeg=True, exclude=[])
    names = [raw.ch_names[i] for i in picks]
    if len(names) < 4:
        raise ValueError('Для проверки каналов нужно минимум четыре EEG-электрода')
    data = raw.get_data(picks=picks) * 1e6
    if not np.isfinite(data).all():
        raise ValueError('В EEG есть NaN/Inf; проверка каналов невозможна')
    sfreq = raw.info['sfreq']
    # Общая составляющая не должна превращаться в дефект всех электродов.
    relative = data - np.median(data, axis=0)
    slow = mne.filter.filter_data(relative, sfreq, None, .5, verbose=False)
    band = mne.filter.filter_data(data, sfreq, 1., min(40., sfreq * .4), verbose=False)
    noise = 1.4826 * np.median(abs(band - np.median(band, axis=1, keepdims=True)), axis=1)
    window = max(1, round(cfg.BAD_CHANNEL_WINDOW_S * sfreq))
    ranges = [np.diff(np.percentile(slow[:, start:start + window], [5, 95], axis=1), axis=0)[0]
              for start in range(0, slow.shape[1] - window + 1, window)]
    if not ranges:
        raise ValueError('Запись короче окна проверки плохих каналов')
    ranges = np.asarray(ranges).T
    drift_limit = np.maximum(cfg.BAD_CHANNEL_DRIFT_UV,
                             cfg.BAD_CHANNEL_DRIFT_RATIO * np.median(ranges, axis=0))
    fraction = (ranges > drift_limit).mean(axis=1)
    manual_names = find_channels(names, manual)
    missing = [name for name in manual if not find_channels(names, [name])]
    if missing:
        raise ValueError(f'Не найдены ручные плохие каналы: {missing}')
    rows = []
    for i, name in enumerate(names):
        reasons = []
        if noise[i] < cfg.BAD_CHANNEL_FLAT_UV:
            reasons.append('flat')
        other_noise = np.median(np.delete(noise, i))
        if noise[i] > cfg.BAD_CHANNEL_NOISE_UV or noise[i] > cfg.BAD_CHANNEL_NOISE_RATIO * other_noise:
            reasons.append('noise')
        if fraction[i] >= cfg.BAD_CHANNEL_DRIFT_FRACTION:
            reasons.append('drift')
        if name in raw.info['bads']:
            reasons.append('marked_bad')
        if name in manual_names:
            reasons.append('manual')
        rows.append(dict(channel=name, noise_uv=noise[i],
                         drift_p95_uv=np.percentile(ranges[i], 95),
                         drift_fraction=fraction[i], bad=bool(reasons),
                         reason=';'.join(reasons), interpolated=False))
    return pd.DataFrame(rows)


def repair_channels(raw, report):
    bads = report.loc[report.bad, 'channel'].tolist()
    if not bads:
        return
    n = len(report)
    if len(bads) / n > cfg.BAD_CHANNEL_MAX_FRACTION or n - len(bads) < 4:
        raise ValueError(f'Слишком много плохих EEG-каналов для интерполяции: {bads}')
    # Суффиксы референса сохраняем, координаты ищем по базовому имени.
    montage = mne.channels.make_standard_montage('standard_1020')
    lookup = {name.lower(): name for name in montage.ch_names}
    positions = {name: lookup[base_name(name).lower()] for name in report.channel
                 if base_name(name).lower() in lookup}
    missing = set(report.channel) - set(positions)
    if missing:
        raise ValueError(f'Нет координат EEG-каналов для интерполяции: {sorted(missing)}')
    montage.rename_channels({standard: name for name, standard in positions.items()})
    raw.set_montage(montage, on_missing='ignore')
    original_bads = list(raw.info['bads'])
    raw.info['bads'] = list(dict.fromkeys(original_bads + bads))
    raw.interpolate_bads(reset_bads=True, origin=(0., 0., .04), verbose=False)
    raw.info['bads'] = [name for name in original_bads if name not in bads]
    report.loc[report.bad, 'interpolated'] = True
    print(f'  Интерполированы EEG-каналы: {bads}', flush=True)


def preprocessing(center, recording, folder):
    """Callback до фильтрации и эпохирования; сохраняет метрики всех каналов."""
    def apply(raw):
        report = channel_report(raw, cfg.MANUAL_BAD_CHANNELS.get((center, recording), ()))
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'bad_channels.csv'
        report.to_csv(path, index=False)
        repair_channels(raw, report)
        report.to_csv(path, index=False)
    return apply
