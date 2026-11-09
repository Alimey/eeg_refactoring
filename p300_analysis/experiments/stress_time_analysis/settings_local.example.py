from epoch_count_analysis.settings import Settings

SUBJECTS = [(0, 0), (0, 1), (0, 2)]
EPOCH_TRANSITION = "to_test"
FIELD = "neg_amp"
SETTINGS = Settings(n_values=tuple(range(20, 201, 20)), repeats=100, seed=20261109)
