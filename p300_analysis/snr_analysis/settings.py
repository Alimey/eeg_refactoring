"""Настройки индивидуальных графиков SNR."""

from dataclasses import dataclass

from config import SUBJECTS


@dataclass(frozen=True)
class Settings:
    n_values: tuple = tuple(range(20, 201, 20))
    repeats: int = 100
    seed: int = 20261020
    signal_window_ms: tuple = (60., 210.)
    dpi: int = 180

    def validate(self):
        if not self.n_values or any(n < 4 or n % 4 for n in self.n_values):
            raise ValueError("N должны быть кратны 4: две равные половины полных пар")
        if self.repeats < 1 or self.seed < 0 or self.dpi < 1:
            raise ValueError("Некорректные повторы, seed или DPI")
        if self.signal_window_ms[0] >= self.signal_window_ms[1]:
            raise ValueError("Некорректное окно SNR")


SETTINGS = Settings()
