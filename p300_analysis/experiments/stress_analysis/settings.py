"""Настройки отдельного сравнения ΔE и величины ответа VEP."""

from pathlib import Path
from config import SAVE_DPI

RESULTS_DIR = Path(__file__).resolve().parent / "results"
DPI = SAVE_DPI
SUBJECTS = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
            (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]
EPOCH_TRANSITION = None
# N145: distance = −amplitude; P100: distance = amplitude.
FIELD = "neg_amp"  # "neg_amp" или "amp"
DE_COLUMNS = {
    "dE_CAM16_UCS": "ΔE CAM16-UCS",
    "dE_CAM16_UCS_Huang2015": "ΔE CAM16-UCS (Huang 2015)",
}
DIRECTION_COLORS = {"+a": "#C0392B", "-a": "#2E8B57", "+b": "#C99A06", "-b": "#2E6FBA"}
CENTER_MARKERS = {0: "o", 1: "s"}

_LOCAL = Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
