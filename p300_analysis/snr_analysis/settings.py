"""Параметры исследования SNR; N — число эпох на условие, не число пар."""

from dataclasses import dataclass

from config import SUBJECTS as MAIN_SUBJECTS

SUBJECTS = list(MAIN_SUBJECTS)


@dataclass(frozen=True)
class Settings:
    n_values: tuple = (20, 40, 60, 80, 100, 120, 160, 200)
    repeats: int = 500
    seed: int = 20261020
    signal_window_ms: tuple = (60., 210.)
    cv_enabled: bool = True
    cv_model_repeats: int = 3
    cv_resamples: int = 50
    cv_guard_seconds: float = 10.
    max_loss_db: float = 3.
    min_peak_rate: float = .9
    max_latency_error_ms: float = 10.
    dpi: int = 180

    def validate(self):
        if not self.n_values or any(n < 4 or n % 4 for n in self.n_values):
            raise ValueError("N должны быть положительными кратными 4: две равные половины пар")
        if min(self.repeats, self.cv_model_repeats, self.cv_resamples) < 1:
            raise ValueError("Число повторов должно быть положительным")
        if self.signal_window_ms[0] >= self.signal_window_ms[1]:
            raise ValueError("Некорректное окно сигнала")
        if self.cv_guard_seconds < 0 or self.dpi < 1:
            raise ValueError("Некорректный защитный интервал или DPI")


SETTINGS = Settings()
