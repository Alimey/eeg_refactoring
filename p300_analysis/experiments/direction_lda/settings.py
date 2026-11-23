"""Настройки классификации направлений по данным центров."""

from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parent / "results"
EPOCH_TRANSITION = "both"
EARLY_FALLBACK_WINDOWS_MS = ((60, 130), (130, 210))
LATE_PEAK_WINDOW_MS = (210, 350)
