"""Настройки анализа ответов испытуемых."""

from pathlib import Path
from config import SAVE_DPI

SUBJECTS = None  # None — config.SUBJECTS; иначе [(центр, индекс записи), ...].
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DPI = SAVE_DPI
