"""Скопируйте этот файл в settings.py и выберите центр и записи."""

CENTER = 0
# None — все записи центра из DATA_FOLDERS_DICT и групповые графики.
RECORDING = None
# Укажите одинаковый идентификатор для всех записей одного человека.
PARTICIPANT_IDS = {}

# "to_test", "to_reference" или "both".
EPOCH_TRANSITION = "to_test"
ROI_CHANNELS = ("O1", "Oz", "O2")
SIGNAL_WINDOW_S = (0.060, 0.210)
ALPHA = 0.05
N_EPOCHS_PER_BLOCK = 10
SEED = 20261026
