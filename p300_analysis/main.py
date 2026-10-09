"""Существующий групповой анализ xDAWN / ранних VEP."""

from config import AMP_NORM
from group_analysis import collect_subject_results, normalize_amplitudes
from plotting import plot_results


def main():
    results, diagnostics, topographies = collect_subject_results()
    normalize_amplitudes(results, AMP_NORM)
    plot_results(results, diagnostics, topographies)


if __name__ == "__main__":
    main()
