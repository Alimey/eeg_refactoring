"""Скопируйте этот файл в settings.py и выберите центр."""

CENTER = 0
# Укажите одинаковый идентификатор для всех записей одного человека.
PARTICIPANT_IDS = {}

# "to_test", "to_reference" или "both".
EPOCH_TRANSITION = "to_test"
ROI_CHANNELS = ("O1", "Oz", "O2")
SIGNAL_WINDOW_S = (0.060, 0.210)
N145_WINDOW_S = (0.120, 0.210)
SEED = 20261026
