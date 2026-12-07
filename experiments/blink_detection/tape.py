"""Вся лента записи в браузере MNE и картинки кусочков вокруг морганий."""

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import mne
import numpy as np

from blink_detection import settings as cfg
from blink_detection.channels import find_channels
from blink_detection.viewer import render

NON_INTERACTIVE = ("agg", "pdf", "ps", "svg", "pgf", "cairo", "template")


def ensure_interactive_backend():
    """
    Оконный режим matplotlib. В PyCharm (графики во вкладке), Spyder (inline)
    и Jupyter картинки неподвижны — пробуем переключиться на окно Qt или Tk.
    """
    backend = matplotlib.get_backend().lower()
    if not (backend in NON_INTERACTIVE or "inline" in backend or backend.startswith("module://")):
        return True
    for candidate in ("QtAgg", "TkAgg"):
        try:
            plt.switch_backend(candidate)
            return True
        except Exception:
            continue
    return False


def view_channels(raw, all_channels=False):
    eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    if all_channels or cfg.VIEW_CHANNELS is None:
        return eeg
    return find_channels(eeg, cfg.VIEW_CHANNELS) or eeg


def tape_annotations(blinks, epochs, first_s):
    """Метки для браузера: моргания и смены цвета (эпохи с морганием отдельно)."""
    names = {"to_test": "Reference→Test", "to_reference": "Test→Reference"}
    onsets, durations, descriptions = [], [], []
    half = cfg.BLINK_HALF_DURATION_MS / 1000
    for time in blinks.time_s:
        onsets.append(time - half)
        durations.append(2 * half)
        descriptions.append("blink")
    for row in epochs.itertuples():
        onsets.append(row.eeg_time_ms / 1000 - first_s)
        durations.append(0.02)  # нулевую длительность браузер почти не показывает
        name = names.get(row.transition, str(row.transition))
        descriptions.append(f"{name} (blink)" if row.blink_analysis_window else name)
    return mne.Annotations(onsets, durations, descriptions)


def open_tape(raw, blinks, epochs, title):
    """Открывает всю ленту; возвращает управление, когда окно закрыто."""
    raw = raw.copy().pick(view_channels(raw))
    raw.set_annotations(tape_annotations(blinks, epochs, raw.first_samp / raw.info["sfreq"]))
    band = (None, None) if cfg.TAPE_RAW else cfg.VIEW_BAND_HZ
    print("  Лента открыта: ← / → — листать, ↑ / ↓ — каналы, + / − — масштаб, "
          "a — метки, закройте окно, чтобы перейти к следующему испытуемому.", flush=True)
    raw.plot(duration=cfg.TAPE_DURATION_S, n_channels=len(raw.ch_names),
             scalings=dict(eeg=cfg.TAPE_SCALE_UV * 1e-6), highpass=band[0], lowpass=band[1],
             title=title, show_scrollbars=True, remove_dc=True, block=True)


def save_snippets(raw, blinks, epochs, folder, label, polarity=None):
    """До SNIPPET_MAX кадров, равномерно по порядку морганий во всей записи."""
    limit = cfg.SNIPPET_MAX
    if limit is None:
        limit = 30
        print("  SNIPPET_MAX=None: применяется лимит 30 кадров на запись.", flush=True)
    if isinstance(limit, bool) or not isinstance(limit, (int, np.integer)) or limit < 0:
        raise ValueError("SNIPPET_MAX должен быть целым числом ≥ 0 (None означает 30)")
    ordered = blinks.sort_values("time_s")
    count = min(len(ordered), limit)
    rows = ordered.iloc[np.linspace(0, len(ordered) - 1, count, dtype=int)]
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("blink_*.png"):
        old.unlink()
    print(f"  Сохранение кадров: {count} из {len(blinks)} морганий", flush=True)
    if not count:
        return 0
    picks = view_channels(raw)
    band = None if cfg.SNIPPET_RAW else cfg.VIEW_BAND_HZ
    duration = raw.n_times / raw.info["sfreq"]
    fig = Figure(figsize=(9, 6), layout="constrained")
    ax = fig.add_subplot()
    band_text = "без фильтра" if band is None else f"{band[0]:g}–{band[1]:g} Гц"
    sign_text = " · поиск обеих полярностей" if polarity == "both" else (
        "" if polarity is None else (" · искались холмы на Fp" if polarity > 0 else " · искались провалы на Fp"))
    saved = 0
    for row in rows.itertuples():
        start = float(np.clip(row.time_s - cfg.SNIPPET_S / 2, 0, max(0.0, duration - cfg.SNIPPET_S)))
        render(ax, raw, picks, start, cfg.SNIPPET_S, epochs, blinks, label, band)
        hit = row.epochs_analysis_window or "нет"
        peak_sign = f" · пик {row.polarity:+.0f}" if hasattr(row, "polarity") else ""
        ax.set_title(f"{label} · моргание {row.blink} · {row.time_s:.2f} с · {row.amplitude_uv:.0f} мкВ · "
                     f"{band_text}{sign_text}{peak_sign}\n"
                     f"эпохи с морганием в окне −200…300 мс: {hit}", fontsize=9, loc="left")
        fig.savefig(folder / f"blink_{row.blink:04d}_{row.time_s:08.2f}s.png", dpi=cfg.SNIPPET_DPI)
        saved += 1
        if saved % 5 == 0 or saved == count:
            print(f"  Кадры: {saved}/{count}", flush=True)
    fig.clear()
    return saved
