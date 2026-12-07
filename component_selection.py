"""Выбор xDAWN по раннему ответу и фону, без использования цветовых меток."""

from pathlib import Path
import numpy as np
import pandas as pd

from config import P100_TEMPLATE_WINDOW, NEG_TEMPLATE_END
from peaks import detect_subject_peak_pair


SELECTION_METHOD = "early_response_baseline_v1"


def select_component(epochs, weights, override=None, *, allow_missing_pair=False):
    """Возвращает номер с 1, оценки всех компонент и их средние ERP в мкВ."""
    data = epochs.get_data(copy=False)
    times = epochs.times * 1000
    baseline = (times >= -200) & (times < 0)
    response = (times >= P100_TEMPLATE_WINDOW[0]) & (times <= NEG_TEMPLATE_END)
    if len(data) < 2 or not baseline.any() or not response.any():
        raise ValueError("Для выбора xDAWN нужны минимум две эпохи с фоном и ранним ответом")
    if weights.ndim != 2 or weights.shape[1] != data.shape[1] or not np.isfinite(weights).all():
        raise ValueError("Некорректные веса xDAWN или несовпадение каналов")
    if override is not None and not 1 <= override <= len(weights):
        raise ValueError(f"Недоступная компонента xDAWN: {override}")
    means = weights @ data.mean(axis=0) * 1e6
    background = np.einsum("kc,nct->nkt", weights, data[:, :, baseline]) * 1e6
    noise_of_mean = background.var(axis=0, ddof=1).mean(axis=1) / len(data)
    rows = []
    for i, erp in enumerate(means):
        signal_power = float(np.mean(erp[response] ** 2))
        baseline_power = float(np.mean(erp[baseline] ** 2))
        denominator = max(baseline_power, float(noise_of_mean[i]))
        row = dict(component=i + 1, selection_method=SELECTION_METHOD,
                   response_power_uv2=signal_power, baseline_power_uv2=baseline_power,
                   baseline_noise_of_mean_uv2=float(noise_of_mean[i]), score=np.nan,
                   sign=np.nan, p100_time_ms=np.nan, n145_time_ms=np.nan,
                   eligible=False, selected=False, selection_mode="manual" if override is not None else "auto",
                   reason="")
        try:
            sign, p_time, n_time = detect_subject_peak_pair(erp, times)
            p_i, n_i = [int(np.argmin(abs(times - value))) for value in (p_time, n_time)]
            row.update(sign=sign, p100_time_ms=p_time, n145_time_ms=n_time)
            if not erp[p_i] * sign > 0 > erp[n_i] * sign:
                row["reason"] = "Нет положительного P100 и отрицательного N145 относительно базовой линии"
            elif not np.isfinite(denominator) or denominator <= 0:
                row["reason"] = "Не определён ненулевой фон"
            else:
                row.update(eligible=True, score=signal_power / denominator)
        except RuntimeError as error:
            row["reason"] = str(error)
        rows.append(row)
    table = pd.DataFrame(rows)
    eligible = table[table.eligible]
    if override is None:
        if eligible.empty and not allow_missing_pair:
            raise ValueError("Автоподбор xDAWN: ни в одной компоненте нет подходящей пары P100–N145 "
                             "и ненулевого фона. Проверьте запись и окна поиска пиков.")
        component = 1 if eligible.empty else int(eligible.loc[eligible.score.idxmax(), "component"])
    else:
        component = int(override)
        if not np.isfinite(table.iloc[component - 1].p100_time_ms):
            raise ValueError(f"В выбранной вручную компоненте {component} не найдена пара пиков")
    table.loc[table.component == component, "selected"] = True
    return component, table, means


def remove_latency_figures(folder):
    """Удаляет только прежние графики латентности в данной папке результатов."""
    folder = Path(folder)
    for pattern in ("*latency*.png", "correlation_lat_by_epochs.png", "correlation_neg_lat_by_epochs.png",
                    "correlation_loss_lat_by_epochs.png", "correlation_loss_neg_lat_by_epochs.png"):
        for path in folder.glob(pattern):
            path.unlink()
