"""CAM16-UCS и прямая степенная поправка Huang et al. (2015)."""

from dataclasses import dataclass

import colour
import numpy as np
from colour.difference.huang2015 import COEFFICIENTS_HUANG2015


@dataclass(frozen=True)
class ViewingConditions:
    L_A: float = 20.0
    Y_b: float = 20.0


CONDITIONS = ViewingConditions()
OBSERVER = "CIE 1964 10 Degree Standard Observer"
ILLUMINANT = "D50"
SURROUND = "Average"
WHITE_Y = 100.0


def white_xyz():
    return colour.xy_to_XYZ(colour.CCS_ILLUMINANTS[OBSERVER][ILLUMINANT]) * WHITE_Y


def xyz_to_cam16_ucs(xyz, conditions=CONDITIONS):
    """XYZ при белом Y=100 -> J'a'b' через явный вызов CAM16."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim == 0 or xyz.shape[-1] != 3:
        raise ValueError("XYZ должен иметь последнюю размерность 3")
    if not np.all(np.isfinite(xyz)) or np.any(xyz < 0):
        raise ValueError("XYZ должен содержать конечные неотрицательные значения")
    if conditions.L_A <= 0 or conditions.Y_b <= 0:
        raise ValueError("L_A и Y_b должны быть положительными")
    with colour.utilities.domain_range_scale("reference"):
        specification = colour.XYZ_to_CAM16(
            xyz, white_xyz(), conditions.L_A, conditions.Y_b,
            colour.VIEWING_CONDITIONS_CAM16[SURROUND],
            discount_illuminant=False,
        )
        return colour.JMh_CAM16_to_CAM16UCS(
            colour.utilities.tstack(
                [specification.J, specification.M, specification.h]
            )
        )


def distances(center_jab, test_jab):
    """Возвращает евклидово dE CAM16-UCS и его прямую поправку Huang."""
    with colour.utilities.domain_range_scale("reference"):
        raw = colour.difference.delta_E_CAM16UCS(center_jab, test_jab)
        corrected = colour.difference.power_function_Huang2015(raw, "CAM16-UCS")
    return raw, corrected


def xyz_to_cam02_ucs_for_comparison(xyz, conditions=CONDITIONS):
    """Только диагностическое сравнение; не используется для нового dE."""
    with colour.utilities.domain_range_scale("reference"):
        specification = colour.XYZ_to_CIECAM02(
            xyz, white_xyz(), conditions.L_A, conditions.Y_b,
            colour.VIEWING_CONDITIONS_CIECAM02[SURROUND],
            discount_illuminant=False,
        )
        return colour.JMh_CIECAM02_to_CAM02UCS(
            colour.utilities.tstack(
                [specification.J, specification.M, specification.h]
            )
        )


def parameters():
    a, b = COEFFICIENTS_HUANG2015["CAM16-UCS"]
    return {
        "model": "CAM16-UCS",
        "observer": OBSERVER,
        "illuminant": ILLUMINANT,
        "surround": SURROUND,
        "L_A_cd_m2": CONDITIONS.L_A,
        "Y_b_relative_to_white_100": CONDITIONS.Y_b,
        "white_Y_cd_m2": WHITE_Y,
        "white_XYZ": white_xyz().tolist(),
        "discount_illuminant": False,
        "domain_range_scale": "reference",
        "power_correction": {
            "name": "Huang et al. (2015)",
            "coefficients": "CAM16-UCS",
            "a": float(a),
            "b": float(b),
            "formula": "dE_corrected = a * dE_CAM16_UCS ** b",
        },
    }
