"""Запуск меж- и внутрииндивидуального STRESS по settings.py."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import mne
import pandas as pd

from analysis_scope import TRANSITION_TITLES, transition_mode
from data_loading import person_process
from stress import settings
from stress.analysis import compare_records, measure_record
from stress.report import TITLES, plot_stress, save_report


def run():
    mode = transition_mode(settings.EPOCH_TRANSITION)
    if settings.ANALYSIS not in {"both", "interobserver", "intraobserver"}:
        raise ValueError("ANALYSIS должен быть both, interobserver или intraobserver")
    inter = settings.ANALYSIS in {"both", "interobserver"}
    intra = settings.ANALYSIS in {"both", "intraobserver"}
    center = settings.CENTER
    pooled = inter and settings.ALL_CENTERS
    if (intra or not pooled) and not config.DATA_FOLDERS_DICT.get(center):
        raise ValueError(f"Нет записей для центра {center} в DATA_FOLDERS_DICT")

    centers = sorted(config.DATA_FOLDERS_DICT) if pooled else [center]
    if inter and sum(len(config.DATA_FOLDERS_DICT[c]) for c in centers) < 2:
        raise ValueError("Для межиндивидуального STRESS нужны минимум два участника")
    records = []
    for current in centers:
        for index, recording in enumerate(config.DATA_FOLDERS_DICT[current]):
            print(f"Центр {current} / {recording}", flush=True)
            with mne.use_log_level("WARNING"):
                try:
                    epochs = person_process(current, recording, transition=mode)
                    record = measure_record(epochs, current, index, recording, inter,
                                            intra and current == center, settings.SEED)
                except (OSError, ValueError, RuntimeError) as error:
                    raise RuntimeError(f"Центр {current} / {recording}: {error}") from error
            records.append(record)
            del epochs

    root = Path(settings.RESULTS_DIR)
    if inter:
        scope = "all_centers" if pooled else center
        center_folder = scope if pooled else f"{center}_center"
        folder = root / "interobserver" / center_folder / mode
        save_report(folder, "interobserver", scope, mode, *compare_records(records, "interobserver"),
                    dpi=settings.DPI)
    if intra:
        folder = root / "intraobserver" / f"{center}_center" / mode
        selected = [record for record in records if record["center"] == center]
        save_report(folder, "intraobserver", center, mode, *compare_records(selected, "intraobserver"),
                    dpi=settings.DPI, seed=settings.SEED)


def redraw_saved_plots(root, dpi):
    updated = 0
    for table in sorted(root.glob("*/*/*/individual_stress.csv")):
        folder = table.parent
        kind, center_folder, mode = folder.relative_to(root).parts
        if kind not in TITLES or mode not in TRANSITION_TITLES:
            continue
        scope = center_folder.removesuffix("_center")
        plot_stress(pd.read_csv(table), pd.read_csv(folder / "summary.csv"),
                    folder / "stress.png", dpi, kind=kind, scope=scope, mode=mode)
        updated += 1
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plots-only", action="store_true",
                        help="Обновить графики всех сохранённых отчётов из CSV")
    if parser.parse_args().plots_only:
        root = Path(settings.RESULTS_DIR)
        updated = redraw_saved_plots(root, settings.DPI)
        print(f"Обновлено графиков STRESS: {updated}. Папка: {root}")
    else:
        run()


if __name__ == "__main__":
    main()
