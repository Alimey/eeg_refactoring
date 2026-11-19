"""Настройки эксперимента и параметры по умолчанию для командной строки."""

from pathlib import Path


RESULTS_DIR = Path(__file__).resolve().parent / "results"
EPOCH_TRANSITION = None  # None — режим основного анализа из config.py
PHASE_LATENCY_MS = 100.0
PHASE_HALF_WIDTH_DEG = 30.0
P1_HALF_WIDTH_MS = 10.0
MIN_EPOCHS = 1
ICA_PROPERTIES = 12

_LOCAL = Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
