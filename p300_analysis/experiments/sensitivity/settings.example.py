"""Скопируйте этот файл в settings.py и выберите одну запись."""

CENTER = 0
RECORDING = "2026_10_26"

# "to_test", "to_reference" или "both".
EPOCH_TRANSITION = "to_test"
ROI_CHANNELS = ("O1", "Oz", "O2")
SIGNAL_WINDOW_S = (0.060, 0.210)
ALPHA = 0.05
N_EPOCHS_PER_BLOCK = 10
SEED = 20261026
