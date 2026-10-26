"""Охват CG245W и измеренные стимулы из актуальной таблицы контрастов."""

import csv
from collections import defaultdict
from pathlib import Path

import colour
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as PlotPath

from check_gamut_Huang2015 import M, in_gamut, status, xyz_to_rgb

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / "tables" / "contrasts_cam16_huang2015.csv"
OUTPUT = HERE / "monitor_gamut_measured.svg"
CENTER_COLORS = {0: "#7a7a7a", 1: "#c93f3f"}


def chromaticity_background(axis, locus):
    """Приблизительная экранная раскраска CIE xy внутри спектрального локуса."""
    x, y = np.meshgrid(np.linspace(0, 0.8, 300), np.linspace(0, 0.9, 338))
    xy = np.column_stack([x.ravel(), y.ravel()])
    inside = PlotPath(locus).contains_points(xy) & (xy[:, 1] > 0)
    rgba = np.zeros((len(xy), 4))
    if inside.any():
        xyz = colour.xyY_to_XYZ(np.column_stack([xy[inside], np.ones(inside.sum())]))
        rgb = np.clip(colour.XYZ_to_sRGB(xyz), 0, 1)
        rgba[inside, :3] = 0.7 * rgb + 0.3
        rgba[inside, 3] = 0.7
    axis.imshow(rgba.reshape(x.shape + (4,)), origin="lower", extent=(0, 0.8, 0, 0.9),
                interpolation="bilinear", zorder=0)


def read_stimuli(path=TABLE):
    centers = defaultdict(dict)
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            center = int(row["center_idx"])
            key = row["direction"], float(row["dE_nominal"])
            reference = np.array([float(row[f"center_{axis}"]) for axis in "XYZ"])
            test = np.array([float(row[f"test_{axis}"]) for axis in "XYZ"])
            corrected = float(row["dE_CAM16_UCS_Huang2015"])
            old = centers[center].get(key)
            if old is not None and (not np.allclose(old[0], reference, atol=1e-3, rtol=0)
                                    or not np.allclose(old[1], test, atol=1e-3, rtol=0)
                                    or not np.isclose(old[2], corrected, atol=1e-3, rtol=0)):
                raise ValueError(f"У записей центра {center} различаются цвета {key}")
            centers[center][key] = reference, test, corrected
    if not centers:
        raise ValueError(f"Нет стимулов в {path}")
    return dict(centers)


def plot_gamut(centers, path=OUTPUT):
    cmfs = colour.MSDS_CMFS["CIE 1964 10 Degree Standard Observer"].copy().align(
        colour.SpectralShape(380, 700, 1))
    locus = colour.XYZ_to_xy(cmfs.values)
    locus = np.vstack([locus, locus[0]])
    primaries = colour.XYZ_to_xy(M)
    triangle = np.vstack([primaries, primaries[0]])
    fig, axes = plt.subplots(1, len(centers) + 1, figsize=(6 + 5 * len(centers), 5.5))
    overview = axes[0]
    chromaticity_background(overview, locus)
    overview.plot(*locus.T, color="#94a3b8", lw=1)
    overview.plot(*triangle.T, color="#2a78d6", lw=1.5)
    for axis, (center, cells) in zip(axes[1:], sorted(centers.items())):
        center_color = CENTER_COLORS.get(center, "#111827")
        if len(cells) != 20:
            raise ValueError(f"Для центра {center} найдено {len(cells)} условий вместо 20")
        reference = next(iter(cells.values()))[0]
        if any(not np.allclose(value[0], reference, atol=1e-3, rtol=0)
               for value in cells.values()):
            raise ValueError(f"У центра {center} различаются координаты фона")
        center_xy = colour.XYZ_to_xy(reference)
        axis.plot(*triangle.T, color="#2a78d6", lw=1.2)
        outside = 0
        for direction in ("+a", "-a", "+b", "-b"):
            ray = sorted(((nominal, *value) for (d, nominal), value in cells.items()
                          if d == direction), key=lambda item: item[0])
            if len(ray) != 5:
                raise ValueError(f"У центра {center} нет пяти уровней {direction}")
            xy = np.array([center_xy] + [colour.XYZ_to_xy(item[2]) for item in ray])
            axis.plot(*xy.T, color=center_color, lw=1, alpha=0.65)
            overview.plot(*xy.T, color=center_color, lw=0.8, alpha=0.65)
            for nominal, _, xyz, corrected in ray:
                point = colour.XYZ_to_xy(xyz)
                state = status(xyz_to_rgb(xyz))
                outside += not bool(in_gamut(xyz_to_rgb(xyz)))
                axis.scatter(*point, s=30, color=center_color, zorder=3)
                overview.scatter(*point, s=18, color=center_color, zorder=3)
                axis.annotate(f"{corrected:.1f}", point, xytext=(4, 3),
                              textcoords="offset points", fontsize=8)
            axis.annotate(direction, xy[-1], xytext=(5, -10),
                          textcoords="offset points", fontsize=9)
        axis.plot(*center_xy, marker="*", ms=13, color=center_color,
                  markeredgecolor="#222222", markeredgewidth=0.5)
        overview.plot(*center_xy, marker="*", ms=12, color=center_color,
                      markeredgecolor="#222222", markeredgewidth=0.5)
        label_positions = {0: (0.18, 0.50), 1: (0.72, 0.52)}
        overview.annotate(
            f"центр {center}", center_xy,
            xytext=label_positions.get(center, (0.55, 0.75)),
            textcoords="axes fraction", ha="center", va="center", fontsize=9,
            color=center_color,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "alpha": 0.8,
                  "edgecolor": "none"},
            arrowprops={"arrowstyle": "-", "color": center_color, "lw": 0.8},
        )
        axis.set_title(f"Центр {center}: вне охвата {outside}/20")
        pts = np.array([center_xy] + [colour.XYZ_to_xy(value[1]) for value in cells.values()])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        pad = max(np.ptp(pts, axis=0)) * 0.25
        axis.set_xlim(lo[0] - pad, hi[0] + pad)
        axis.set_ylim(lo[1] - pad, hi[1] + pad)
    overview.set_title("CIE 1964 (10°): измеренные стимулы")
    overview.set_xlim(0, 0.8)
    overview.set_ylim(0, 0.9)
    for axis in axes:
        axis.set_aspect("equal")
        axis.set_xlabel("x₁₀")
        axis.set_ylabel("y₁₀")
        axis.grid(color="#e2e8f0", lw=0.6)
    handles = [Line2D([], [], color="#2a78d6", label="охват CG245W")]
    handles += [Line2D([], [], marker="*", color=color, ls="none",
                       label=f"центр {center}")
                for center, color in sorted(CENTER_COLORS.items()) if center in centers]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9)
    fig.suptitle("Измеренные цветовые стимулы и монитор CG245W\nЧисла у точек — пересчитанные dE", fontsize=13)
    fig.tight_layout(rect=(0, 0.09, 1, 0.89))
    path = Path(path)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    png_path = path.with_suffix(".png")
    fig.savefig(png_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Сохранено: {path}, {png_path}")


if __name__ == "__main__":
    plot_gamut(read_stimuli())
