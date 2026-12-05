"""Observation-only predictions followed by ID-aligned waveform scoring."""

import csv
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import torch

from .data import Observations, Truth, unique_ids
from .model import ConvCP1D, sure_per_record


MECHANICAL_PREFIX = 38
Estimator = Callable[[np.ndarray, float], tuple[np.ndarray, dict]]


@dataclass(frozen=True)
class Predictions:
    ids: np.ndarray
    sigma: np.ndarray
    values: np.ndarray
    diagnostics: list[dict]

    def save(self, path: Path) -> None:
        np.savez_compressed(path, id=self.ids, sigma=self.sigma, prediction_normalized=self.values)


def identity(y: np.ndarray, sigma: float) -> tuple[np.ndarray, dict]:
    return y.copy(), {}


def frozen_estimator(model: ConvCP1D) -> Estimator:
    @torch.inference_mode()
    def estimate(y: np.ndarray, sigma: float) -> tuple[np.ndarray, dict]:
        signal = torch.tensor(y, device=model.raw_a0.device, dtype=model.raw_a0.dtype)
        prediction, div = model.forward_with_divergence(signal, sigma)
        sure = sure_per_record(prediction, signal, div, sigma).item()
        if not math.isfinite(sure):
            raise FloatingPointError("nonfinite fixed-model SURE")
        return prediction.cpu().numpy(), {
            "sure_total": sure, "sure_per_point": sure / len(y), "div_frozen": div.item(),
        }

    return estimate


def predict_records(observations: Observations, estimator: Estimator) -> Predictions:
    valid_indices = []
    values = []
    rows = []
    for index, (record_id, y, sigma) in enumerate(
        zip(observations.ids, observations.raw, observations.sigma, strict=True)
    ):
        started = perf_counter()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                prediction, info = estimator(y.copy(), float(sigma))
                prediction = np.asarray(prediction)
                if prediction.shape != y.shape or prediction.dtype.kind not in "fiu" or not np.isfinite(prediction).all():
                    raise FloatingPointError(f"invalid prediction shape, dtype or values: {prediction.shape}/{prediction.dtype}")
            valid_indices.append(index)
            values.append(prediction)
            row = {"status": "ok", **info}
        except (ValueError, RuntimeError, ArithmeticError) as error:
            row = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
        rows.append({**row, "id": str(record_id), "seconds": perf_counter() - started})
    n = observations.raw.shape[1]
    return Predictions(
        observations.ids[valid_indices], observations.sigma[valid_indices],
        np.asarray(values, dtype=np.float64).reshape(-1, n), rows,
    )


def mechanical_truth(truth: Truth, route3_root: Path) -> Truth:
    recipe = route3_root / "recipes/frozen_inputs.json"
    if not recipe.is_file():
        return truth
    records = json.loads(recipe.read_text(encoding="utf-8-sig"))["records"]["q1"]
    index = {row["id"]: row for row in records}
    if len(index) != len(records):
        raise ValueError(f"duplicate Q1 metadata IDs in {recipe}")
    try:
        selected = [index[record_id] for record_id in truth.ids]
    except KeyError as error:
        raise ValueError(f"Q1 ID {error.args[0]!r} is absent from {recipe}") from error
    return replace(
        truth, parent=np.array([row["parent"] for row in selected]),
        group=np.array([row["group"] for row in selected]), snr=np.array([row["snr"] for row in selected]),
    )


def _snr(energy: float, squared_error: float) -> tuple[float | None, str]:
    if energy == 0:
        return None, "zero_signal_and_error" if squared_error == 0 else "zero_signal"
    if squared_error == 0:
        return None, "zero_error"
    return 10 * (math.log10(energy) - math.log10(squared_error)), "finite"


def _align_predictions(obs: Observations, result: Predictions):
    ids = unique_ids(result.ids, "prediction id")
    n = obs.raw.shape[1]
    if result.values.shape != (len(ids), n) or result.sigma.shape != ids.shape or not np.isfinite(result.values).all():
        raise ValueError(f"predictions must be finite with shape {(len(ids), n)} and one sigma per ID")
    by_id = {record_id: i for i, record_id in enumerate(ids)}
    diagnostics = {row["id"]: row for row in result.diagnostics}
    if len(diagnostics) != len(result.diagnostics) or set(diagnostics) != set(obs.ids):
        raise ValueError("prediction diagnostics must contain exactly one row per observation")
    expected = {record_id for record_id, row in diagnostics.items() if row["status"] != "failed"}
    if set(by_id) != expected:
        raise ValueError("prediction IDs and successful diagnostics differ")
    for record_id, sigma in zip(obs.ids, obs.sigma, strict=True):
        if record_id in by_id and sigma != result.sigma[by_id[record_id]]:
            raise ValueError(f"prediction sigma does not match observation for ID {record_id!r}")
    return by_id, diagnostics


def score_predictions(
    observations: Observations, truth: Truth, methods: dict[str, Predictions], *, mechanical: bool = False,
) -> list[dict]:
    if not np.array_equal(observations.ids, truth.ids) or observations.raw.shape != truth.clean.shape:
        raise ValueError("truth must be aligned with the observation IDs and waveform dimensions")
    n = observations.raw.shape[1]
    if mechanical and n <= MECHANICAL_PREFIX:
        raise ValueError(f"mechanical waveform length {n} must exceed {MECHANICAL_PREFIX}")
    clean_energy = np.sum(truth.clean**2, axis=1)
    raw_error = np.sum((observations.raw - truth.clean)**2, axis=1)
    records = []
    for method, result in methods.items():
        by_id, diagnostics = _align_predictions(observations, result)
        for i, record_id in enumerate(observations.ids):
            input_snr, input_status = _snr(clean_energy[i], raw_error[i])
            row = {
                "id": str(record_id), "method": method, "sigma": float(observations.sigma[i]),
                "mse": None, "delta_mse": None, "snr_input_db": input_snr, "snr_input_status": input_status,
                "snr_output_db": None, "snr_output_status": None,
            }
            row.update(diagnostics[record_id])
            for name in ("parent", "group", "snr"):
                field = getattr(truth, name)
                if field is not None:
                    row["nominal_snr_db" if name == "snr" else name] = field[i].item()
            if mechanical:
                row.update(mse_prefix=None, mse_suffix=None)
            if record_id in by_id:
                squared_error = (result.values[by_id[record_id]] - truth.clean[i])**2
                error = float(squared_error.sum())
                output_snr, output_status = _snr(clean_energy[i], error)
                row.update(
                    mse=error / n, delta_mse=(error - raw_error[i]) / n,
                    snr_output_db=output_snr, snr_output_status=output_status,
                )
                if mechanical:
                    row.update(
                        mse_prefix=float(squared_error[:MECHANICAL_PREFIX].mean()),
                        mse_suffix=float(squared_error[MECHANICAL_PREFIX:].mean()),
                    )
            records.append(row)
    return records


def summarize(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list] = {}
    for row in records:
        group, snr = row.get("group"), row.get("nominal_snr_db")
        method = row["method"]
        for key in dict.fromkeys(((method, None, None), (method, group, None), (method, group, snr))):
            groups.setdefault(key, []).append(row)
    summary = []
    for (method, group, snr), rows in groups.items():
        scored = [row for row in rows if row["mse"] is not None]
        result = {
            "method": method, "group": group, "nominal_snr_db": snr,
            "attempted": len(rows), "scored": len(scored), "failed": len(rows) - len(scored),
            "fallback": sum(row["status"] != "ok" for row in scored),
            "improved": sum(row["delta_mse"] < 0 for row in scored),
        }
        for metric in ("mse", "delta_mse", "mse_prefix", "mse_suffix"):
            if metric in rows[0]:
                result[metric] = math.fsum(float(row[metric]) for row in scored) / len(scored) if scored else None
        summary.append(result)
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
