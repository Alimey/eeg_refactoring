"""Настройки: амплитуда VEP по условиям (центр × направление × контраст) против dE CAM16-UCS."""

from pathlib import Path

from config import SAVE_DPI

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
DPI = SAVE_DPI

# Испытуемые обоих центров: 2 центра × 4 направления × 5 уровней = 40 условий.
# По умолчанию — записи с вручную выбранной компонентой xDAWN.
# None — как в config.SUBJECTS основного анализа.
SUBJECTS = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
            (1, 0), (1, 1), (1, 2), (1, 3), (1, 4)]
# Режим переходов: "both", "to_test" или "to_reference"; None — как в config.EPOCH_TRANSITION.
EPOCH_TRANSITION = None

# Пик: "neg_amp" — N145, "amp" — P100. Нормировка — AMP_NORM из config.py.
FIELD = "neg_amp"
# «Расстояние» — амплитуда с этим знаком: для N145 −1, чтобы значение было положительным.
DISTANCE_SIGN = -1.0
# Столбцы таблицы пересчёта dE, от которых строятся зависимости.
DE_COLUMNS = {
    "dE_CAM16_UCS": "ΔE CAM16-UCS",
    "dE_CAM16_UCS_Huang2015": "ΔE CAM16-UCS (Huang 2015)",
}
# Бутстрэп по испытуемым (внутри центра) для 95% интервала коэффициентов корреляции.
BOOTSTRAP = 2000
SEED = 20261109

DIRECTION_COLORS = {"+a": "#C0392B", "-a": "#2E8B57", "+b": "#C99A06", "-b": "#2E6FBA"}
CENTER_MARKERS = {0: "o", 1: "s"}
# Линии, соединяющие уровни каждой серии (центр × направление): тип линии — центр.
SERIES_LINES = True
CENTER_LINESTYLES = {0: "-", 1: "-."}


# Личные настройки, которых нет в Git: settings_local.py рядом с этим файлом
# переопределяет любые значения выше (пример — settings_local.example.py).
_LOCAL = __import__("pathlib").Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
