"""Настройки анализа числа эпох: SNR и корреляции показателей VEP."""

from dataclasses import dataclass
from pathlib import Path

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Испытуемые этого исследования: [(центр, индекс записи в DATA_FOLDERS_DICT), ...].
# None — как в config.SUBJECTS основного анализа. Пример: [(0, 0), (0, 3)]
SUBJECTS = None
# Режим переходов: "both", "to_test" или "to_reference".
# None — как в config.EPOCH_TRANSITION основного анализа.
EPOCH_TRANSITION = None


@dataclass(frozen=True)
class Settings:
    n_values: tuple = tuple(range(20, 201, 20))
    repeats: int = 100
    seed: int = 20261020
    signal_window_ms: tuple = (60., 210.)
    noise_window_ms: tuple = (-200., 0.)
    dpi: int = 180

    def validate(self):
        if not self.n_values or any(not isinstance(n, int) or n < 1 for n in self.n_values):
            raise ValueError("N должны быть положительными целыми числами")
        if self.repeats < 1 or self.seed < 0 or self.dpi < 1:
            raise ValueError("Некорректные повторы, seed или DPI")
        for start, end in (self.signal_window_ms, self.noise_window_ms):
            if start >= end:
                raise ValueError("Некорректное временное окно")
        if max(self.signal_window_ms[0], self.noise_window_ms[0]) < min(
                self.signal_window_ms[1], self.noise_window_ms[1]):
            raise ValueError("Окна ответа и фона не должны пересекаться")


SETTINGS = Settings()


# Личные настройки, которых нет в Git: settings_local.py рядом с этим файлом
# переопределяет любые значения выше (пример — settings_local.example.py).
_LOCAL = __import__("pathlib").Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
