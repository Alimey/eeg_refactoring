"""Настройки поиска морганий и просмотра лент ЭЭГ."""

from pathlib import Path

from config import SAVE_DPI

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Основной анализ с исключением эпох с морганием (main_analysis.py).
ANALYSIS_RESULTS_DIR = Path(__file__).resolve().parent / "result"
# Восстановление плохих EEG-каналов перед фильтрацией в main_analysis.py.
INTERPOLATE_BAD_CHANNELS = True
BAD_CHANNEL_WINDOW_S = 5.0
BAD_CHANNEL_DRIFT_UV = 200.0
BAD_CHANNEL_DRIFT_RATIO = 5.0
BAD_CHANNEL_DRIFT_FRACTION = 0.1
BAD_CHANNEL_NOISE_UV = 60.0
BAD_CHANNEL_NOISE_RATIO = 5.0
BAD_CHANNEL_FLAT_UV = 0.5
BAD_CHANNEL_MAX_FRACTION = 0.25
# Дополнительно плохие каналы по записи: {(центр, "запись"): ("Fp1",)}.
MANUAL_BAD_CHANNELS = {}
DPI = SAVE_DPI

# Испытуемые этого исследования: [(центр, индекс записи в DATA_FOLDERS_DICT), ...].
# None — как в config.SUBJECTS основного анализа. Пример: [(0, 0), (0, 3)]
SUBJECTS = None
# Режим переходов (какие эпохи проверяются): "both", "to_test" или "to_reference".
# None — как в config.EPOCH_TRANSITION основного анализа.
EPOCH_TRANSITION = None

# Лобные каналы, по которым ищутся моргания (берутся найденные в записи).
# Если ни одного нет, берутся два самых передних канала по стандартной схеме 10–20.
FRONTAL_CHANNELS = ("Fp1", "Fp2", "Fpz", "AF7", "AF8", "AF3", "AF4", "AFz")
# Неисправные лобные каналы исключаются автоматически: разброс в полосе 1–10 Гц
# меньше FLAT_CHANNEL_UV (плоский), больше NOISY_CHANNEL_UV или больше
# NOISY_CHANNEL_RATIO × медианы остальных лобных каналов.
FLAT_CHANNEL_UV = 0.5
NOISY_CHANNEL_UV = 60.0
NOISY_CHANNEL_RATIO = 3.0

# Поиск морганий на среднем лобных каналов, отфильтрованном в полосе BLINK_BAND_HZ.
BLINK_BAND_HZ = (1.0, 10.0)
# "both" — положительные и отрицательные пики; +1 / -1 — только один знак;
# "auto" — один знак по асимметрии распределения всей записи.
BLINK_POLARITY = "both"
# Порог пика: медиана + BLINK_ROBUST_Z · (1.4826·MAD), но не ниже BLINK_MIN_UV.
BLINK_ROBUST_Z = 5.0
BLINK_MIN_UV = 50.0
# Ширина пика на половине высоты и минимальный интервал между морганиями, мс.
BLINK_WIDTH_MS = (40.0, 800.0)
BLINK_MIN_INTERVAL_MS = 300.0
# Полудлительность моргания вокруг пика, мс: эпоха задета, если интервал
# [пик − BLINK_HALF_DURATION_MS; пик + BLINK_HALF_DURATION_MS] пересекает окно.
BLINK_HALF_DURATION_MS = 200.0

# Окна проверки эпох относительно смены цвета, мс.
EPOCH_WINDOW_MS = (-200.0, 800.0)      # вся эпоха основного анализа
ANALYSIS_WINDOW_MS = (-200.0, 300.0)   # фон и ранние пики P100/N145
# Второй, независимый критерий: размах лобного сигнала (полоса BLINK_BAND_HZ) в эпохе.
PTP_THRESHOLD_UV = 100.0

# Что делает main.py для каждого испытуемого после поиска морганий.
# Кадры вокруг морганий, равномерно выбранных по порядку событий (blink_snippets/).
SAVE_BLINK_SNIPPETS = True
SNIPPET_S = 4.0          # длина кусочка, с
SNIPPET_MAX = 30         # максимум кадров на запись; 0 — без кадров, None — лимит 30
SNIPPET_RAW = True       # кусочки без фильтрации (иначе полоса VIEW_BAND_HZ)
SNIPPET_DPI = 80
# Параметры отдельного браузера MNE; main.py окна не открывает.
# Сырая лента без фильтрации: видны дрейф и сетевая наводка 50 Гц.
# False — полоса VIEW_BAND_HZ (0.5–30 Гц), моргания видны лучше.
TAPE_RAW = True
TAPE_DURATION_S = 10.0   # сколько секунд видно в окне
TAPE_SCALE_UV = 100.0    # масштаб каналов в браузере, мкВ

# Просмотр лент (viewer.py)
VIEW_SEGMENT_S = 10.0
VIEW_BAND_HZ = (0.5, 30.0)
# Каналы ленты: лобные для морганий + несколько центральных и затылочных.
# None — все каналы ЭЭГ (тяжелее для слабого компьютера).
VIEW_CHANNELS = ("Fp1", "Fp2", "Fpz", "F3", "Fz", "F4", "Cz", "Pz", "O1", "Oz", "O2")
# Расстояние между каналами на ленте, мкВ.
VIEW_SPACING_UV = 120.0


# Личные настройки, которых нет в Git: settings_local.py рядом с этим файлом
# переопределяет любые значения выше (пример — settings_local.example.py).
_LOCAL = __import__("pathlib").Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
