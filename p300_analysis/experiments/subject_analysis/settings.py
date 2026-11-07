"""Настройки предварительного анализа отдельного испытуемого."""

from pathlib import Path

from config import SAVE_DPI

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DPI = SAVE_DPI

# Испытуемые без --center/--recording; каждый обрабатывается отдельно: [(центр, индекс записи в DATA_FOLDERS_DICT), ...].
# None — как в config.SUBJECTS основного анализа. Пример: [(0, 0), (0, 3)]
SUBJECTS = None
# Режим переходов: "both", "to_test" или "to_reference".
# None — как в config.EPOCH_TRANSITION основного анализа.
EPOCH_TRANSITION = None
# Окна пиков, компоненты xDAWN и нормировка — в config.py основного анализа.
