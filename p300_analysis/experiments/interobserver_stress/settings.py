"""Настройки согласованности VEP между людьми от времени регистрации."""

from pathlib import Path
from epoch_count_analysis.settings import Settings

SUBJECTS = None
EPOCH_TRANSITION = None
FIELD = 'neg_amp'  # 'neg_amp' — −N145, 'amp' — P100.
SETTINGS = Settings(n_values=tuple(range(20, 201, 20)), repeats=100, seed=20261109)
RESULTS_DIR = Path(__file__).resolve().parent / 'results'
