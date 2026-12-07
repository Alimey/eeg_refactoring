"""
Стимулы для 5 цветовых центров CIE в CAM16-UCS (как python_centers/col.py),
но dE = 3, 6, 9, 12, 15 — со степенной поправкой Huang et al. (2015):
dE' = 1.41·dE^0.63, поэтому точка ставится на евклидовом расстоянии
(dE' / 1.41)^(1/0.63) ≈ 3.3, 10.0, 19.0, 29.9, 42.7 вдоль ±a' и ±b' при J' = const.
Для сравнения — те же точки без поправки (на расстоянии dE, как в col.py).

Условия CAM16 — как в col.py: белый D50 10°, L_A = 20, Y_b = 100, Average.
Попадание в охват — линейные RGB монитора CG245W в [0, 1]
(check_gamut_CG245W.py): RGB < 0 — вне треугольника первичных,
RGB > 1 — в треугольнике, но ярче, чем может монитор.
Отдельно — лежит ли цветность внутри спектрального локуса (реальный цвет).

Выход (в папку OUT_DIR):
  all_centers_CAM16UCS_Huang2015.csv — координаты всех 105 цветов
  all_centers_xy_Huang2015.svg       — где стимулы на диаграмме цветности xy (10°)

Требуется: pip install colour-science matplotlib numpy
"""
import csv
import os

import colour
import matplotlib
import numpy as np

from check_gamut_Huang2015 import (CENTERS, CONDITIONS, DELTAS, DIRECTIONS, M,
                                   corrected_to_raw, in_gamut, status, ucs_to_xyz,
                                   xyz_to_rgb, xyz_to_ucs)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path

VC = CONDITIONS["VC"]
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cam16_stimuli_Huang2015")
STATUS_COLORS = {"в охвате": "#334155", "выше макс. яркости": "#eda100",
                 "вне треугольника": "#e11d48"}


def build_center(x, y, Y):
    """Точки центра: (направление, dE', расстояние, XYZ, J'a'b', RGB, XYZ без поправки)."""
    XYZ_c = colour.xyY_to_XYZ(np.array([x, y, Y]))
    ucs_c = xyz_to_ucs(XYZ_c, VC)
    points = [("center", 0, 0.0, XYZ_c, ucs_c, xyz_to_rgb(XYZ_c), XYZ_c)]
    for name, (da, db) in DIRECTIONS.items():
        step = np.array([0.0, da, db])
        for dE, dist in zip(DELTAS, corrected_to_raw(DELTAS)):
            Jab = ucs_c + step * dist
            XYZ = ucs_to_xyz(Jab, VC)
            err = abs(np.linalg.norm(xyz_to_ucs(XYZ, VC) - ucs_c) - dist)
            assert err < 1e-3, f"обратная проверка не прошла: {err}"
            XYZ_nom = ucs_to_xyz(ucs_c + step * dE, VC)
            points.append((name, dE, float(dist), XYZ, Jab, xyz_to_rgb(XYZ), XYZ_nom))
    return points


def spectral_locus():
    cmfs = colour.MSDS_CMFS["CIE 1964 10 Degree Standard Observer"].copy().align(
        colour.SpectralShape(380, 700, 1))
    xy = colour.XYZ_to_xy(cmfs.values)
    return np.vstack([xy, xy[:1]])


def in_locus(XYZ):
    return bool(Path(spectral_locus()).contains_point(colour.XYZ_to_xy(XYZ)))


def plot_xy(all_points, path):
    locus = spectral_locus()
    primaries = colour.XYZ_to_xy(M)
    triangle = np.vstack([primaries, primaries[:1]])

    fig, axes = plt.subplots(2, 3, figsize=(18, 12), dpi=150)
    ax = axes.flat[0]
    ax.plot(*locus.T, color="#94a3b8", lw=1)
    ax.plot(*triangle.T, color="#2a78d6", lw=1.5)
    for idx, name, *_, pts in all_points:
        xy = np.array([colour.XYZ_to_xy(p[3]) for p in pts[1:]])
        ax.scatter(*xy.T, s=6, c=[STATUS_COLORS[status(p[5])] for p in pts[1:]], zorder=3)
        ax.plot(*colour.XYZ_to_xy(pts[0][3]), "*", ms=10, color="#0f172a", zorder=4)
        ax.annotate(f"{idx} {name}", colour.XYZ_to_xy(pts[0][3]), xytext=(6, 6),
                    textcoords="offset points", fontsize=9)
    ax.set_xlim(0, 0.8)
    ax.set_ylim(0, 0.9)
    ax.set_title("CIE 1964 xy: охват CG245W и все стимулы", fontsize=12)

    for ax, (idx, name, *_, pts) in zip(axes.flat[1:], all_points):
        xy_c = colour.XYZ_to_xy(pts[0][3])
        ax.plot(*triangle.T, color="#2a78d6", lw=1.5, zorder=1)
        for d, (da, db) in DIRECTIONS.items():
            ray = [p for p in pts[1:] if p[0] == d]
            xy = np.array([xy_c] + [colour.XYZ_to_xy(p[3]) for p in ray])
            xy_nom = np.array([colour.XYZ_to_xy(p[6]) for p in ray])
            ax.plot(*xy.T, color="#cbd5e1", lw=1, zorder=2)
            ax.scatter(*xy_nom.T, s=22, facecolors="none", edgecolors="#94a3b8", zorder=3)
            ax.scatter(*xy[1:].T, s=34, c=[STATUS_COLORS[status(p[5])] for p in ray], zorder=4)
            ax.annotate(f"{d}′", xy[-1], xytext=(4, 4), textcoords="offset points", fontsize=9)
        ax.plot(*xy_c, "*", ms=12, color="#0f172a", zorder=5)
        allxy = np.array([colour.XYZ_to_xy(p[3]) for p in pts])
        lo, hi = allxy.min(axis=0), allxy.max(axis=0)
        pad = 0.15 * (hi - lo).max()
        ax.set_xlim(lo[0] - pad, hi[0] + pad)
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        n_out = sum(not in_gamut(p[5]) for p in pts[1:])
        ax.set_title(f"Центр {idx} ({name}): вне охвата {n_out}/20", fontsize=12)

    for ax in axes.flat:
        ax.set_aspect("equal")
        ax.set_xlabel("x₁₀")
        ax.set_ylabel("y₁₀")
        ax.grid(color="#e2e8f0", lw=0.6)
    handles = [
        Line2D([], [], ls="none", marker="o", mfc="none", mec="#94a3b8",
               label="dE = 3…15 без поправки (как в программе)"),
        *[Line2D([], [], ls="none", marker="o", color=c, label=f"dE' = 3…15 (Huang 2015): {s}")
          for s, c in STATUS_COLORS.items()],
        Line2D([], [], color="#2a78d6", label="треугольник первичных CG245W"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def old_simulation():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    all_points = []
    for idx, name, x, y, Y in CENTERS:
        pts = build_center(x, y, Y)
        all_points.append((idx, name, x, y, Y, pts))
        for d, dE, dist, XYZ, Jab, rgb, XYZ_nom in pts:
            xyY = colour.XYZ_to_xyY(XYZ)
            xyY_nom = colour.XYZ_to_xyY(XYZ_nom)
            rows.append([idx, name, d, dE, round(dist, 3), *np.round(xyY, 4), *np.round(Jab, 3),
                         *np.round(rgb, 4), bool(in_gamut(rgb)), status(rgb), in_locus(XYZ),
                         *np.round(xyY_nom, 4)])
        out = [f"{d} {dE}" for d, dE, *_, rgb, _ in pts if not in_gamut(rgb)]
        unreal = [f"{d} {dE}" for d, dE, _, XYZ, *_ in pts if not in_locus(XYZ)]
        print(f"центр {idx} ({name}): J'a'b' = {np.round(pts[0][4], 2)}; "
              f"вне охвата CG245W: {', '.join(out) if out else 'нет'}; "
              f"вне спектрального локуса: {', '.join(unreal) if unreal else 'нет'}")

    with open(os.path.join(OUT_DIR, "all_centers_CAM16UCS_Huang2015.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["center", "name", "direction", "dE_corrected", "dE_raw", "x", "y", "Y_cd_m2",
                    "J'", "a'", "b'", "R_lin", "G_lin", "B_lin", "in_gamut_CG245W", "status", "in_spectral_locus",
                    "x_nominal", "y_nominal", "Y_nominal_cd_m2"])
        w.writerows(rows)
    plot_xy(all_points, os.path.join(OUT_DIR, "all_centers_xy_Huang2015.svg"))


def main():
    from plot_measured_gamut import plot_gamut, read_stimuli

    plot_gamut(read_stimuli())


if __name__ == "__main__":
    main()
