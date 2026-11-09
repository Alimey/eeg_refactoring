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

# Проверка отдельных ячеек «направление × уровень dE».
# Число бутстрэп-повторов эпох ячейки для 95% интервала амплитуды; 0 — без бутстрэпа.
CELL_BOOTSTRAP = 200
CELL_SEED = 20261107
# Пик ближе этого к границе окна поиска считается подозрительным, мс.
CELL_EDGE_MS = 4
# Порог устойчивого z: отклонение ячейки от линейного тренда остальных уровней
# того же направления, делённое на 1.4826·MAD таких отклонений у человека.
CELL_OUTLIER_Z = 4.0


# Личные настройки, которых нет в Git: settings_local.py рядом с этим файлом
# переопределяет любые значения выше (пример — settings_local.example.py).
_LOCAL = __import__("pathlib").Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
