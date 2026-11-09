"""Настройки анализа синхронизации EEG-триггеров и JSON-событий."""

from pathlib import Path

# Папка результатов этого исследования.
RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Описание аннотации стимульного триггера в BDF.
TRIGGER_DESCRIPTION = r"In\ 8"
# Типы событий JSON, которые сопоставляются с триггерами.
STIM_TYPES = {"Reference", "Test"}
# Записи без --center/--recording: [(центр, индекс записи), ...]; None — как в config.SUBJECTS.
# Режима переходов здесь нет: проверяются все исходные метки.
SUBJECTS = None


# Личные настройки, которых нет в Git: settings_local.py рядом с этим файлом
# переопределяет любые значения выше (пример — settings_local.example.py).
_LOCAL = __import__("pathlib").Path(__file__).with_name("settings_local.py")
if _LOCAL.is_file():
    exec(compile(_LOCAL.read_text(encoding="utf-8"), str(_LOCAL), "exec"))
    print(f"Локальные настройки: {_LOCAL}", flush=True)
