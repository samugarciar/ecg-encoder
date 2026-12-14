"""Diagnósticos de sobreajuste y de generalización de un run, a partir de C2 y sus checkpoints.

Complementan las métricas de C3 (metrics.py). Solo usan train y val (regla 4) y describen lo
que pasó al entrenar; no eligen épocas ni modelos: el modelo de un run sigue siendo el de su
mejor época de val (D-021).

- `normal_error_ratio`: cuánto peor reconstruye los latidos normales de pacientes nuevos (val)
  que los de los pacientes con los que aprendió (train). Cerca de 1, generaliza; muy por encima,
  memorizó la forma de sus pacientes.
- `separation_ratio`: cuántas veces más error tienen los anómalos que los normales limpios.
- `per_record_auc`: AUC-ROC de cada registro, para ver si el promedio esconde pacientes difíciles.
- `checkpoint_curve`: AUC y sensibilidad de cada checkpoint guardado con `checkpoint_every`,
  para ver si entrenar más mejora o empeora la detección.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from ecg.evaluate.metrics import DEFAULT_PERCENTILE, detection_metrics
from ecg.io import load_beats
from ecg.models.preprocessing import prepare_inputs
from ecg.score import load_run, reconstruction_error

_CHECKPOINT_NAME = re.compile(r"^epoch_(\d+)\.pt$")


def clean_normal_mask(scores: Mapping[str, np.ndarray]) -> np.ndarray:
    """Latidos normales (label = 0) sin ruido en MLII: los mismos con que se entrena (D-020)."""
    return (np.asarray(scores["label"]) == 0) & ~np.asarray(scores["mlii_noisy"]).astype(bool)


def separation_ratio(scores: Mapping[str, np.ndarray]) -> float | None:
    """Mediana del error de los anómalos dividida por la de los normales limpios."""
    error = np.asarray(scores["error"])
    anomalous = error[np.asarray(scores["label"]) == 1]
    normal = error[clean_normal_mask(scores)]
    if len(anomalous) == 0 or len(normal) == 0:
        return None
    return float(np.median(anomalous) / np.median(normal))


def normal_error_ratio(
    train_scores: Mapping[str, np.ndarray], val_scores: Mapping[str, np.ndarray]
) -> float:
    """Mediana del error de los normales limpios de val dividida por la de train."""
    train = np.asarray(train_scores["error"])[clean_normal_mask(train_scores)]
    val = np.asarray(val_scores["error"])[clean_normal_mask(val_scores)]
    return float(np.median(val) / np.median(train))


def per_record_auc(scores: Mapping[str, np.ndarray]) -> dict[int, dict[str, Any]]:
    """AUC-ROC por registro, con cuántos normales y anómalos tiene; None si falta una clase."""
    record = np.asarray(scores["record"]).astype(int)
    label = np.asarray(scores["label"]).astype(int)
    error = np.asarray(scores["error"])
    out: dict[int, dict[str, Any]] = {}
    for rec in sorted(set(record.tolist())):
        mask = record == rec
        y = label[mask]
        auc = float(roc_auc_score(y, error[mask])) if len(np.unique(y)) == 2 else None
        out[rec] = {"auc_roc": auc, "normal": int(np.sum(y == 0)), "anomalous": int(np.sum(y == 1))}
    return out


def list_checkpoints(run_dir: Path | str) -> list[tuple[int, Path]]:
    """(época, ruta) de los pesos guardados en runs/<run_id>/checkpoints, en orden."""
    folder = Path(run_dir) / "checkpoints"
    if not folder.exists():
        return []
    found = []
    for path in folder.glob("epoch_*.pt"):
        match = _CHECKPOINT_NAME.match(path.name)
        if match:
            found.append((int(match.group(1)), path))
    return sorted(found)


def _split_summary(
    label: np.ndarray, error: np.ndarray, noisy: np.ndarray, threshold: float
) -> dict[str, float | None]:
    scores = {"label": label, "error": error, "mlii_noisy": noisy}
    metrics = detection_metrics(label, error, threshold)
    return {
        "auc_roc": metrics["auc_roc"],
        "auc_pr": metrics["auc_pr"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "normal_median": float(np.median(error[clean_normal_mask(scores)])),
        "separation": separation_ratio(scores),
    }


def _errors(model: torch.nn.Module, X: np.ndarray, normalization: str, device: str) -> np.ndarray:
    """Error por latido; en CPU es exactamente `ecg.score.reconstruction_error` (C2)."""
    if device == "cpu":
        return reconstruction_error(model, X, normalization)
    # En GPU (mps, cuda) es mucho más rápido; difiere de CPU solo en redondeo de punto flotante
    inputs = prepare_inputs(X, normalization)
    error = np.empty(len(inputs), dtype=np.float32)
    model.to(device).eval()
    with torch.no_grad():
        for start in range(0, len(inputs), 2048):
            xb = torch.from_numpy(inputs[start:start + 2048]).unsqueeze(1).to(device)
            error[start:start + 2048] = ((model(xb) - xb) ** 2).mean(dim=(1, 2)).cpu().numpy()
    model.to("cpu")
    return error


def checkpoint_curve(
    run_dir: Path | str,
    beats_path: Path | str | None = None,
    splits: Sequence[str] = ("train", "val"),
    percentile: float = DEFAULT_PERCENTILE,
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Métricas de detección de cada checkpoint y de la mejor época, en train y val.

    Para cada juego de pesos el umbral se vuelve a ajustar con el percentil de los normales de
    val de esos mismos pesos (D-010), igual que en C3. Las AUC no dependen del umbral.
    Devuelve una fila por (época, split) con `is_best` marcando el modelo final del run.
    En CPU tarda minutos por run; `device="mps"` (o "cuda") lo baja a segundos.
    """
    if "test" in splits:
        raise PermissionError("Los diagnósticos solo usan train y val (regla 4)")
    run_dir = Path(run_dir)
    model, config = load_run(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    best_epoch = int(meta["best_epoch"])
    normalization = config["data"]["normalization"]

    beats = load_beats(beats_path, splits=tuple(splits))
    split_of = np.asarray(beats["split"]).astype(str)

    weights = [(epoch, path) for epoch, path in list_checkpoints(run_dir) if epoch != best_epoch]
    weights.append((best_epoch, run_dir / "model.pt"))

    rows: list[dict[str, Any]] = []
    for epoch, path in sorted(weights):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        model.eval()
        error = _errors(model, beats["X"], normalization, device)
        val = split_of == "val"
        val_normal = error[val & (np.asarray(beats["label"]) == 0)]
        threshold = float(np.percentile(val_normal, percentile))
        for split in splits:
            mask = split_of == split
            summary = _split_summary(
                np.asarray(beats["label"])[mask].astype(int),
                error[mask],
                np.asarray(beats["mlii_noisy"])[mask].astype(bool),
                threshold,
            )
            rows.append({"epoch": epoch, "is_best": epoch == best_epoch, "split": split,
                         "device": device, "threshold": threshold, **summary})
    return rows


def cached_checkpoint_curve(
    run_dir: Path | str, beats_path: Path | str | None = None, device: str = "cpu"
) -> list[dict[str, Any]]:
    """`checkpoint_curve` de train y val, guardada en runs/<run_id>/checkpoint_curve.json.

    Calcularla tarda minutos por run (puntúa todos los latidos con cada juego de pesos), así que
    la primera vez se guarda y las siguientes se lee. Si se borra el archivo, se recalcula.
    """
    path = Path(run_dir) / "checkpoint_curve.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rows = checkpoint_curve(run_dir, beats_path, device=device)
    path.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows
