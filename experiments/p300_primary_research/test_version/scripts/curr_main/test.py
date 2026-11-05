from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr

from utils.trca import *

eeg_path = Path('data/center_0/2026_07_31_1/rec.bdf')

raw = mne.io.read_raw_bdf(eeg_path, preload=True)

print(len(raw.ch_names), raw.ch_names)