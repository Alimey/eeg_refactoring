"""Настройки классификации направлений по данным центров."""

from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parent / "results"
EPOCH_TRANSITION = "both"
EARLY_FALLBACK_WINDOWS_MS = ((60, 130), (130, 210))
LATE_PEAK_WINDOW_MS = (210, 350)

_LOCAL = Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
