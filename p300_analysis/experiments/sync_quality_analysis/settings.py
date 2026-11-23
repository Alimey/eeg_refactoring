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
