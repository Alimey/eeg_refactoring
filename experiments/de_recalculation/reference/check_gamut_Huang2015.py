"""
Выйдут ли стимулы SSVEP за охват монитора Eizo ColorEdge CG245W, если dE
считать со степенной поправкой Huang et al. (2015).

Программа стимуляции ставит тестовый цвет на евклидовом расстоянии dE = 3…15
от центра в CAM16-UCS, без поправки. По Huang et al. (2015) для CAM16-UCS
воспринимаемая разница dE' = a·dE^b, a = 1.41, b = 0.63
(colour.difference.power_function_Huang2015). Если 3…15 — это dE', то нужное
евклидово расстояние dE = (dE' / a)^(1/b) ≈ 3.3, 10.0, 19.0, 29.9, 42.7.

Для каждого центра (как в python_centers/col.py), направления ±a', ±b'
(J' = const) и dE':
  1. точка на расстоянии dE от центра, её линейные RGB монитора
     (rgb = XYZ·M⁻¹, как в python_centers/check_gamut_CG245W.py)
     и попадание в [0, 1];
  2. граница охвата на луче: наибольшее dE и соответствующее dE'.
Считается при двух условиях CAM16 (белый D50 10°, Average):
  VC         — L_A = 20, Y_b = 100 (фон = белый, как во всём анализе);
  VC_PROGRAM — L_A = 20, Y_b = 20 (как строила программа стимуляции).

Выход (OUT_DIR): stimuli_Huang2015.csv  — по стимулам,
                 boundary_Huang2015.csv — граница по направлениям,
                 gamut_Huang2015.svg    — сечения охвата в плоскости a'b'.
Запуск: python check_gamut_Huang2015.py
"""
import csv
import os

import colour
import matplotlib
import numpy as np
from colour.difference.huang2015 import COEFFICIENTS_HUANG2015

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gamut_Huang2015")

CENTERS = [  # (номер, имя, x, y, Y кд/м2) — REFERENCE_CENTERS программы
    (0, "gray",   0.314, 0.331, 30.0),
    (1, "red",    0.484, 0.342, 14.1),
    (2, "yellow", 0.388, 0.428, 69.3),
    (3, "green",  0.248, 0.362, 24.0),
    (4, "blue",   0.219, 0.216,  8.8),
]
DELTAS = (3, 6, 9, 12, 15)
DIRECTIONS = {"+a": (1, 0), "-a": (-1, 0), "+b": (0, 1), "-b": (0, -1)}
A, B = COEFFICIENTS_HUANG2015["CAM16-UCS"]

# XYZ первичных при полной подаче (строки: r, g, b), наблюдатель 10°
# (utils/rgb_matrix.py: rgb_1964_matrix)
M = np.array([
    [121.431, 57.788, 2.333],    # r
    [50.969, 140.815, 15.811],   # g
    [27.783, 15.930, 158.955],   # b
])
M_INV = np.linalg.inv(M)
EPS = 1e-9

# Условия CAM16: (L_A кд/м2, Y_b)
CONDITIONS = {"VC": (20.0, 100.0), "VC_PROGRAM": (20.0, 20.0)}
XYZ_W = colour.xy_to_XYZ(
    colour.CCS_ILLUMINANTS["CIE 1964 10 Degree Standard Observer"]["D50"]) * 100.0
SURROUND = colour.VIEWING_CONDITIONS_CAM16["Average"]

# Сечение охвата для рисунка: лучи через 1°, до TOP по dE
N_ANGLES = 360
TOP = 80.0


def corrected_to_raw(dE_corr):
    """dE' (Huang 2015) -> евклидово расстояние в CAM16-UCS."""
    return (np.asarray(dE_corr, dtype=float) / A) ** (1 / B)


def raw_to_corrected(dE):
    return colour.difference.power_function_Huang2015(dE, "CAM16-UCS")


def xyz_to_ucs(XYZ, vc):
    s = colour.XYZ_to_CAM16(XYZ, XYZ_W, vc[0], vc[1], SURROUND)
    return colour.JMh_CAM16_to_CAM16UCS(colour.utilities.tstack([s.J, s.M, s.h]))


def ucs_to_xyz(Jab, vc):
    J, M_, h = colour.utilities.tsplit(colour.CAM16UCS_to_JMh_CAM16(Jab))
    spec = colour.CAM_Specification_CAM16(J=J, M=M_, h=h)
    return colour.CAM16_to_XYZ(spec, XYZ_W, vc[0], vc[1], SURROUND)


def xyz_to_rgb(XYZ):
    return np.asarray(XYZ) @ M_INV


def in_gamut(rgb):
    return (np.min(rgb, axis=-1) >= -EPS) & (np.max(rgb, axis=-1) <= 1 + EPS)


def status(rgb):
    if np.min(rgb) < -EPS:
        return "вне треугольника"
    if np.max(rgb) > 1 + EPS:
        return "выше макс. яркости"
    return "в охвате"


def ray_limit(ucs_c, dirs, vc, top=60.0, step=0.25):
    """Наибольший dE вдоль каждого направления dirs (N×2, единичные в a'b'),
    при котором точка ещё в охвате (первый выход за границу; inf — в охвате
    на всём отрезке до top). J' = J' центра."""
    dirs = np.atleast_2d(np.asarray(dirs, dtype=float))

    def ok(t):  # t: (..., N)
        ab = dirs * t[..., None]
        Jab = np.concatenate([np.full(t.shape + (1,), ucs_c[0]),
                              ucs_c[1:] + ab], axis=-1)
        return in_gamut(xyz_to_rgb(ucs_to_xyz(Jab, vc)))

    grid = np.arange(step, top + step / 2, step)
    good = ok(np.broadcast_to(grid[:, None], (len(grid), len(dirs))).copy())
    first_bad = np.where(good.all(axis=0), len(grid), np.argmin(good, axis=0))
    lo = np.where(first_bad == 0, 0.0, grid[np.maximum(first_bad - 1, 0)])
    hi = lo + step
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        g = ok(mid)
        lo, hi = np.where(g, mid, lo), np.where(g, hi, mid)
    return np.where(first_bad == len(grid), np.inf, lo)


def analyse():
    raw = corrected_to_raw(DELTAS)
    assert np.allclose(raw_to_corrected(raw), DELTAS)
    rows, limits, sections = [], [], {}
    angles = np.linspace(0, 2 * np.pi, N_ANGLES, endpoint=False)
    for vc_name, vc in CONDITIONS.items():
        for idx, name, x, y, Y in CENTERS:
            ucs_c = xyz_to_ucs(colour.xyY_to_XYZ([x, y, Y]), vc)
            assert in_gamut(xyz_to_rgb(ucs_to_xyz(ucs_c, vc))), f"центр {idx} вне охвата"
            dirs = np.array(list(DIRECTIONS.values()), dtype=float)
            t_max = ray_limit(ucs_c, dirs, vc)
            sections[vc_name, idx] = ray_limit(
                ucs_c, np.stack([np.cos(angles), np.sin(angles)], axis=1), vc,
                top=TOP, step=0.5)
            for (d, (da, db)), t in zip(DIRECTIONS.items(), t_max):
                limits.append({
                    "condition": vc_name, "center": idx, "name": name, "direction": d,
                    "Jp": ucs_c[0], "max_dE": t, "max_dE_corrected": float(raw_to_corrected(t)),
                })
                step = np.array([0.0, da, db])
                for dE_corr, dE in zip(DELTAS, raw):
                    rgb_nom = xyz_to_rgb(ucs_to_xyz(ucs_c + step * dE_corr, vc))
                    XYZ = ucs_to_xyz(ucs_c + step * dE, vc)
                    rgb = xyz_to_rgb(XYZ)
                    xyY = colour.XYZ_to_xyY(XYZ)
                    rows.append({
                        "condition": vc_name, "center": idx, "name": name, "direction": d,
                        "dE_corrected": dE_corr, "dE_raw": float(dE),
                        "in_gamut_nominal": bool(in_gamut(rgb_nom)),
                        "x": xyY[0], "y": xyY[1], "Y": xyY[2],
                        "R_lin": rgb[0], "G_lin": rgb[1], "B_lin": rgb[2],
                        "in_gamut": bool(in_gamut(rgb)), "status": status(rgb),
                        "max_dE": t, "max_dE_corrected": float(raw_to_corrected(t)),
                    })
    return rows, limits, sections, angles


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})


def plot(rows, sections, angles, path):
    lim = 50
    fig, axes = plt.subplots(len(CONDITIONS), len(CENTERS),
                             figsize=(4 * len(CENTERS), 4.3 * len(CONDITIONS)), dpi=150)
    for i, (vc_name, vc) in enumerate(CONDITIONS.items()):
        for j, (idx, name, *_) in enumerate(CENTERS):
            ax = axes[i, j]
            t = np.minimum(sections[vc_name, idx], TOP)
            ax.fill(t * np.cos(angles), t * np.sin(angles), fc="#e2e8f0", ec="#64748b", lw=1)
            sub = [r for r in rows if r["condition"] == vc_name and r["center"] == idx]
            for r in sub:
                da, db = DIRECTIONS[r["direction"]]
                ax.plot(da * r["dE_corrected"], db * r["dE_corrected"], "o", ms=4,
                        mfc="none", mec="#94a3b8")
                ax.plot(da * r["dE_raw"], db * r["dE_raw"], "o", ms=6,
                        color="#334155" if r["in_gamut"] else "#e11d48")
            n_out = sum(not r["in_gamut"] for r in sub)
            ax.plot(0, 0, "*", ms=11, color="#0f172a")
            ax.set_title(f"{idx} ({name}), {vc_name}: вне охвата {n_out}/{len(sub)}", fontsize=10)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.axhline(0, color="#cbd5e1", lw=0.8, zorder=0)
            ax.axvline(0, color="#cbd5e1", lw=0.8, zorder=0)
            ax.set_xlabel("Δa'")
            ax.set_ylabel("Δb'")
    handles = [
        plt.Line2D([], [], ls="none", marker="o", mfc="none", mec="#94a3b8",
                   label="dE = 3…15 без поправки (как в программе)"),
        plt.Line2D([], [], ls="none", marker="o", color="#334155", label="dE' = 3…15 (Huang 2015), в охвате"),
        plt.Line2D([], [], ls="none", marker="o", color="#e11d48", label="dE' = 3…15 (Huang 2015), вне охвата"),
        plt.Rectangle((0, 0), 1, 1, fc="#e2e8f0", ec="#64748b", label="охват CG245W при J' центра"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    rows, limits, sections, angles = analyse()
    os.makedirs(OUT_DIR, exist_ok=True)
    write_csv(os.path.join(OUT_DIR, "stimuli_Huang2015.csv"), rows)
    write_csv(os.path.join(OUT_DIR, "boundary_Huang2015.csv"), limits)
    plot(rows, sections, angles, os.path.join(OUT_DIR, "gamut_Huang2015.svg"))

    raw = corrected_to_raw(DELTAS)
    print(f"Huang 2015, CAM16-UCS: dE' = {A:g}·dE^{B:g}")
    print("dE' -> нужное евклидово dE: "
          + ", ".join(f"{c} -> {r:.2f}" for c, r in zip(DELTAS, raw)))
    for vc_name, vc in CONDITIONS.items():
        sub = [r for r in rows if r["condition"] == vc_name]
        n_nom = sum(not r["in_gamut_nominal"] for r in sub)
        n_out = sum(not r["in_gamut"] for r in sub)
        print(f"\n{vc_name} (L_A = {vc[0]:g}, Y_b = {vc[1]:g}): вне охвата "
              f"без поправки {n_nom}/{len(sub)}, с поправкой {n_out}/{len(sub)}")
        for idx, name, *_ in CENTERS:
            for d in DIRECTIONS:
                ray = [r for r in sub if r["center"] == idx and r["direction"] == d]
                out = [r["dE_corrected"] for r in ray if not r["in_gamut"]]
                lim = ray[0]
                print(f"  центр {idx} ({name:6s}) {d}': граница dE {lim['max_dE']:6.2f} "
                      f"(dE' {lim['max_dE_corrected']:5.2f}); вне охвата при dE' = "
                      f"{', '.join(map(str, out)) if out else '—'}")
    print()
    for name in ("stimuli_Huang2015.csv", "boundary_Huang2015.csv", "gamut_Huang2015.svg"):
        print(os.path.join(OUT_DIR, name))


if __name__ == "__main__":
    main()
