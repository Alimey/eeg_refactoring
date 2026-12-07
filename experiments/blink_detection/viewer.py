"""
Просмотр ленты ЭЭГ по одному окну.

С диска читается только текущий фрагмент выбранных каналов, поэтому просмотр
не требует много памяти. Если для записи уже запущен main.py, на ленте
отмечаются смены цвета (эпохи) и найденные моргания.

Клавиши: → / ← — следующее / предыдущее окно; n / p — следующая / предыдущая
эпоха с морганием в окне −200…300 мс; + / − — масштаб; q — выход.
"""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from analysis_scope import configure_experiment, result_directory
from config import BASE_DATA_DIR, DATA_FOLDERS_DICT, FILE_NAMES
from blink_detection import settings as cfg
from blink_detection.channels import find_channels

TRANSITION_COLORS = {"to_test": "#C0392B", "to_reference": "#2E6FBA"}
PAD_S = 2.0


def load_marks(center, recording, root=cfg.RESULTS_DIR):
    """Эпохи и моргания из результатов main.py; пустые таблицы, если их ещё нет."""
    folder = result_directory(root, int(center)) / recording
    epochs = pd.read_csv(folder / "epochs.csv") if (folder / "epochs.csv").is_file() else pd.DataFrame()
    blinks = pd.read_csv(folder / "blinks.csv") if (folder / "blinks.csv").is_file() else pd.DataFrame()
    return epochs, blinks


def read_segment(raw, picks, start_s, length_s, band=cfg.VIEW_BAND_HZ):
    """Фрагмент выбранных каналов в мкВ, отфильтрованный с запасом по краям."""
    sfreq = raw.info["sfreq"]
    first = max(0, int((start_s - PAD_S) * sfreq))
    last = min(raw.n_times, int((start_s + length_s + PAD_S) * sfreq))
    data = raw.get_data(picks=picks, start=first, stop=last) * 1e6
    if band is not None:
        data = mne.filter.filter_data(data, sfreq, band[0], band[1], verbose=False)
    keep_from = int((start_s - first / sfreq) * sfreq)
    keep_to = keep_from + int(length_s * sfreq)
    data = data[:, max(0, keep_from):keep_to]
    times = start_s + np.arange(data.shape[1]) / sfreq
    return times, data - data.mean(axis=1, keepdims=True)


def render(ax, raw, picks, start_s, length_s, epochs, blinks, label, band=cfg.VIEW_BAND_HZ):
    """Рисует одно окно ленты; band=None — сырой сигнал без фильтрации."""
    ax.clear()
    times, data = read_segment(raw, picks, start_s, length_s, band)
    end_s = start_s + length_s
    first_s = raw.first_samp / raw.info["sfreq"]
    if len(blinks):
        # time_s в blinks.csv — секунды от начала ленты.
        half = cfg.BLINK_HALF_DURATION_MS / 1000
        for t in blinks.time_s[(blinks.time_s > start_s - 1) & (blinks.time_s < end_s + 1)]:
            ax.axvspan(t - half, t + half, color="#F5B041", alpha=0.25, linewidth=0)
    shown = 0
    if len(epochs):
        onsets = epochs.eeg_time_ms / 1000 - first_s
        inside = epochs[(onsets >= start_s) & (onsets <= end_s)]
        for row, onset in zip(inside.itertuples(), onsets[inside.index]):
            color = TRANSITION_COLORS.get(row.transition, "#777777")
            ax.axvline(onset, color=color, linewidth=1.0, alpha=0.8)
            if getattr(row, "blink_analysis_window", False):
                ax.axvspan(onset + cfg.ANALYSIS_WINDOW_MS[0] / 1000, onset + cfg.ANALYSIS_WINDOW_MS[1] / 1000,
                           color="#C0392B", alpha=0.08, linewidth=0)
            ax.text(onset, 1.0, f"{row.direction} {row.dE}", transform=ax.get_xaxis_transform(),
                    fontsize=7, color=color, ha="left", va="bottom", rotation=0)
            shown += 1
    offsets = -np.arange(len(picks)) * cfg.VIEW_SPACING_UV
    for channel, offset in zip(data, offsets):
        ax.plot(times, channel + offset, color="#222222", linewidth=0.6)
    ax.set_yticks(offsets, picks)
    ax.set_xlim(start_s, end_s)
    ax.set_ylim(offsets[-1] - cfg.VIEW_SPACING_UV, cfg.VIEW_SPACING_UV)
    ax.set_xlabel("Время записи, с")
    band_text = "без фильтра" if band is None else f"{band[0]:g}–{band[1]:g} Гц"
    ax.set_title(f"{label} · {start_s:.0f}–{end_s:.0f} с · {band_text} · эпох в окне: {shown} · "
                 f"шаг между каналами {cfg.VIEW_SPACING_UV:g} мкВ\n"
                 "линии: красная — Reference → Test, синяя — Test → Reference; "
                 "жёлтое — моргание; розовое — эпоха с морганием в окне −200…300 мс",
                 fontsize=9, loc="left")


def flagged_onsets(epochs, first_s):
    """Времена эпох с морганием в окне −200…300 мс, с от начала ленты."""
    if not len(epochs) or "blink_analysis_window" not in epochs:
        return np.array([])
    return np.sort((epochs.eeg_time_ms[epochs.blink_analysis_window.astype(bool)] / 1000 - first_s).to_numpy())


def next_start(start, step, direction, flagged, segment, duration):
    """Начало следующего окна: шаг по ленте или переход к соседней эпохе с морганием."""
    if step == "window":
        return float(np.clip(start + direction * segment, 0, max(0.0, duration - segment)))
    center = start + segment / 2
    candidates = flagged[flagged > center + 1e-3] if direction > 0 else flagged[flagged < center - 1e-3][::-1]
    if not len(candidates):
        return start
    return float(max(0.0, candidates[0] - segment / 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--center", type=int, required=True, choices=sorted(DATA_FOLDERS_DICT))
    parser.add_argument("--recording", required=True, help="Имя папки записи, например 2026_08_06_1")
    parser.add_argument("--start", type=float, default=0.0, help="Начало первого окна, с")
    parser.add_argument("--segment", type=float, default=cfg.VIEW_SEGMENT_S, help="Длина окна, с")
    parser.add_argument("--blinks-only", action="store_true", help="Показывать только эпохи с морганием")
    parser.add_argument("--save", type=int, metavar="N",
                        help="Не открывать окно, а сохранить N картинок подряд в папку результатов")
    parser.add_argument("--all-channels", action="store_true", help="Все каналы ЭЭГ вместо VIEW_CHANNELS")
    parser.add_argument("--raw", action="store_true", help="Сырой сигнал без фильтрации (вычитается только среднее окна)")
    parser.add_argument("--band", type=float, nargs=2, metavar=("LOW", "HIGH"),
                        help="Своя полоса фильтра, Гц, например --band 0.1 40")
    parser.add_argument("--spacing", type=float, help="Расстояние между каналами, мкВ")
    args = parser.parse_args()
    configure_experiment([(args.center, 0)], cfg.EPOCH_TRANSITION)
    raw = mne.io.read_raw_bdf(BASE_DATA_DIR / f"center_{args.center}" / args.recording / FILE_NAMES["EEG"],
                              preload=False, verbose=False)
    eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    picks = eeg if args.all_channels or cfg.VIEW_CHANNELS is None else find_channels(eeg, cfg.VIEW_CHANNELS)
    if not picks:
        raise SystemExit(f"Нет каналов из VIEW_CHANNELS среди {eeg}; используйте --all-channels")
    band = None if args.raw else (tuple(args.band) if args.band else cfg.VIEW_BAND_HZ)
    if args.spacing:
        cfg.VIEW_SPACING_UV = args.spacing
    epochs, blinks = load_marks(args.center, args.recording)
    if not len(epochs):
        print("Нет результатов main.py для этой записи: эпохи и моргания не отмечаются.")
    first_s = raw.first_samp / raw.info["sfreq"]
    duration = raw.n_times / raw.info["sfreq"]
    flagged = flagged_onsets(epochs, first_s)
    if args.blinks_only and not len(flagged):
        raise SystemExit("Нет эпох с морганием (или не запущен main.py для этой записи)")
    label = f"center {args.center} / {args.recording}"
    step = "blink" if args.blinks_only else "window"
    start = args.start
    if args.blinks_only:
        start = next_start(args.start - args.segment / 2 - 1e-3, "blink", +1, flagged, args.segment, duration)

    if args.save:
        matplotlib.use("Agg")
        folder = result_directory(cfg.RESULTS_DIR, args.center) / args.recording / "tapes"
        folder.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")
        for _ in range(args.save):
            render(ax, raw, picks, start, args.segment, epochs, blinks, label, band)
            path = folder / f"tape_{start:07.1f}s.png"
            fig.savefig(path, dpi=110)
            print(f"сохранено: {path}")
            following = next_start(start, step, +1, flagged, args.segment, duration)
            if following == start:
                break
            start = following
        return

    for key in ("keymap.back", "keymap.forward"):
        plt.rcParams[key] = []
    state = dict(start=start)
    fig, ax = plt.subplots(figsize=(14, 7), layout="constrained")

    def show():
        render(ax, raw, picks, state["start"], args.segment, epochs, blinks, label, band)
        fig.canvas.draw_idle()

    def on_key(event):
        moves = {"right": (step, +1), "left": (step, -1), "n": ("blink", +1), "p": ("blink", -1)}
        if event.key == "q":
            plt.close(fig)
        elif event.key in ("+", "=", "-"):
            # Масштаб: «+» — каналы крупнее (меньше шаг), «−» — мельче.
            cfg.VIEW_SPACING_UV *= 1 / 1.5 if event.key in ("+", "=") else 1.5
            show()
        elif event.key in moves:
            kind, direction = moves[event.key]
            state["start"] = next_start(state["start"], kind, direction, flagged, args.segment, duration)
            show()

    fig.canvas.mpl_connect("key_press_event", on_key)
    show()
    plt.show()


if __name__ == "__main__":
    main()
