"""Настройки исследования contrast_measures."""

from pathlib import Path

from config import SAVE_DPI

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Испытуемые этого исследования: [(центр, индекс записи в DATA_FOLDERS_DICT), ...].
# None — как в config.SUBJECTS основного анализа. Пример: [(0, 0), (0, 3)]
SUBJECTS = None
# Режим переходов: "both", "to_test" или "to_reference".
# None — как в config.EPOCH_TRANSITION основного анализа.
EPOCH_TRANSITION = None
# Нормировка, компоненты xDAWN и окна пиков — из config.py основного анализа.
DPI = SAVE_DPI

# Колбочковые фундаменталы Smith & Pokorny (1975) из CIE XYZ, строки L, M, S.
# Колбочковый контраст не зависит от масштаба строк.
XYZ_TO_LMS = (
    (0.15514, 0.54312, -0.03286),
    (-0.15514, 0.45684, 0.03286),
    (0.0, 0.0, 0.00801),
)

# Оси X графиков амплитуд: подпись и суффикс имени файла.
MEASURE_LABELS = {
    "luminance": "Luminance contrast |ΔY|/Y (%)",
    "cone": "Cone contrast √(ΔL²/L²+ΔM²/M²+ΔS²/S²) (%)",
}
MEASURE_FILES = {"luminance": "vs_luminance", "cone": "vs_cone_contrast"}

# График изменения яркости стимулов от dE (без ЭЭГ).
LUMINANCE_FIGURE = "stimulus_luminance_vs_dE.png"
LUMINANCE_TABLE = "stimulus_luminance.csv"
DIRECTION_COLORS = {"+a": "#C0392B", "-a": "#2E8B57", "+b": "#C99A06", "-b": "#2E6FBA"}


# Личные настройки, которых нет в Git: settings_local.py рядом с этим файлом
# переопределяет любые значения выше (пример — settings_local.example.py).
_LOCAL = __import__("pathlib").Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
