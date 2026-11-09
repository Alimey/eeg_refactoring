"""Точное совпадение и величина ошибки в каждом сохранённом ответе."""

import json
import math
from numbers import Real

import numpy as np
import pandas as pd

COLUMNS = ["answer_number", "time_s", "participant_answer", "correct_answer", "status",
           "is_correct", "count_score", "error", "absolute_error", "relative_error_pct",
           "absolute_relative_error_pct"]


def valid_count(value):
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0 and float(value).is_integer())


def analyze_answers(records):
    if not isinstance(records, list):
        raise ValueError("answers.json должен содержать список ответов")
    rows = []
    for i, record in enumerate(records, 1):
        if not isinstance(record, dict):
            raise ValueError(f"Ответ {i}: ожидался объект JSON")
        answer, correct = record.get("participant_answer"), record.get("correct_answer")
        row = dict(answer_number=i, time_s=record.get("time"), participant_answer=answer,
                   correct_answer=correct, status="ok", is_correct=np.nan, count_score=np.nan, error=np.nan,
                   absolute_error=np.nan, relative_error_pct=np.nan, absolute_relative_error_pct=np.nan)
        if not valid_count(correct):
            row["status"] = "invalid_correct_answer"
        elif not valid_count(answer):
            row.update(status="invalid_participant_answer", is_correct=0, count_score=0.)
        else:
            error = answer - correct
            row.update(is_correct=int(answer == correct), error=error, absolute_error=abs(error))
            if correct > 0:
                row["relative_error_pct"] = 100 * error / correct
                row["absolute_relative_error_pct"] = 100 * abs(error) / correct
                row["count_score"] = max(0., 1 - abs(error) / correct)
            else:
                row["count_score"] = float(answer == 0)
        rows.append(row)
    table = pd.DataFrame(rows, columns=COLUMNS)
    eligible = table.is_correct.notna()
    valid = table.status == "ok"
    n_scored = int(eligible.sum())
    n_correct = int(table.is_correct.sum())
    relative = table.relative_error_pct.dropna()
    summary = dict(
        status="ok" if len(table) and valid.all() else ("partial" if n_scored else "no_scored_answers"),
        n_answers=len(table), n_scored=n_scored, n_valid_pairs=int(valid.sum()),
        n_correct=n_correct, n_incorrect=int((valid & (table.is_correct == 0)).sum()),
        n_invalid_participant=int((table.status == "invalid_participant_answer").sum()),
        n_invalid_correct=int((table.status == "invalid_correct_answer").sum()),
        trust_coefficient=table.count_score.mean(),
        trust_definition="mean_clipped_relative_accuracy_v1",
        exact_accuracy=n_correct / n_scored if n_scored else np.nan,
        mean_absolute_error=table.absolute_error.mean(), mean_signed_error=table.error.mean(),
        mean_absolute_relative_error_pct=table.absolute_relative_error_pct.mean(),
        mean_relative_error_pct=relative.mean() if len(relative) else np.nan,
        median_relative_error_pct=relative.median() if len(relative) else np.nan,
        p05_relative_error_pct=relative.quantile(.05) if len(relative) else np.nan,
        p95_relative_error_pct=relative.quantile(.95) if len(relative) else np.nan,
        n_relative_errors=int(table.absolute_relative_error_pct.notna().sum()),
    )
    return table, summary


def load_answers(path):
    with path.open(encoding="utf-8-sig") as stream:
        return analyze_answers(json.load(stream))
