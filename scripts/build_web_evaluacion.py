"""Genera web/content/evaluacion.json para la página de evaluación (web/evaluacion.html).

Uso: python -m scripts.build_web_evaluacion
Lee, de los cuatro runs que comparan el tamaño del cuello
(configs/train/cuello{32,16,8,4}_mps.yaml), sus métricas C3 (results/), su C2 de train y val,
history.json y checkpoint_curve.json (ecg.evaluate.diagnostics; se calcula si falta).
Solo usa train y val: test no se lee (regla 4). El modelo final es el de D-024 (cuello 8).
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

from ecg.evaluate.diagnostics import (
    cached_checkpoint_curve,
    clean_normal_mask,
    normal_error_ratio,
    per_record_auc,
    separation_ratio,
)
from ecg.paths import REPO_ROOT, RESULTS_DIR, RUNS_DIR
from scripts.build_web_content import SYMBOLS

LATENTS: tuple[int, ...] = (32, 16, 8, 4)
FINAL: int = 8  # D-024
OUT_PATH: Path = REPO_ROOT / "web" / "content" / "evaluacion.json"
ROC_GRID = np.unique(np.concatenate([np.linspace(0, 0.1, 81), np.linspace(0.1, 1, 91)]))
PR_GRID = np.linspace(0, 1, 101)


def latest_run(latent: int) -> str:
    found = sorted(
        p.name for p in RUNS_DIR.glob(f"*_cuello{latent}_mps") if (p / "model.pt").exists()
    )
    if not found:
        raise FileNotFoundError(f"No hay runs de cuello{latent}_mps")
    return found[-1]


def r(values: Any, digits: int = 4) -> Any:
    """Redondea números o listas para que el JSON pese poco."""
    if values is None:
        return None
    if np.isscalar(values):
        return round(float(values), digits)
    return [round(float(v), digits) for v in values]


def _scores(run_id: str, split: str) -> dict[str, np.ndarray]:
    with np.load(RUNS_DIR / run_id / f"scores_{split}.npz", allow_pickle=False) as data:
        return {k: np.asarray(data[k]) for k in data.files}


def _curves(scores: dict[str, np.ndarray]) -> dict[str, Any]:
    y, err = scores["label"] == 1, scores["error"]
    fpr, tpr, _ = roc_curve(y, err)
    precision, recall, _ = precision_recall_curve(y, err)
    # recall viene de 1 a 0: se invierte para interpolar sobre una grilla creciente
    pr = np.interp(PR_GRID, recall[::-1], precision[::-1])
    return {"roc": {"fpr": r(ROC_GRID), "tpr": r(np.interp(ROC_GRID, fpr, tpr))},
            "pr": {"recall": r(PR_GRID), "precision": r(pr)}}


def model_entry(latent: int) -> dict[str, Any]:
    run_id = latest_run(latent)
    run_dir = RUNS_DIR / run_id
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    c3 = {s: json.loads((RESULTS_DIR / f"{run_id}__{s}.json").read_text(encoding="utf-8"))
          for s in ("train", "val")}
    scores = {s: _scores(run_id, s) for s in ("train", "val")}
    curve = cached_checkpoint_curve(run_dir)
    g = c3["val"]["global"]
    return {
        "latent": latent,
        "run_id": run_id,
        "parameters": meta["parameters"],
        "epochs_run": meta["epochs_run"],
        "best_epoch": meta["best_epoch"],
        "seconds": round(meta["seconds"]),
        "threshold": r(c3["val"]["threshold"]["value"], 5),
        "val": {k: r(g[k]) for k in ("auc_roc", "auc_pr", "sensitivity", "specificity",
                                     "precision", "f1")},
        "train_auc_roc": r(c3["train"]["global"]["auc_roc"]),
        "per_aami": {k: r(v) for k, v in c3["val"]["per_aami_sensitivity"].items()
                     if v is not None},
        "gaps": {
            "normal_ratio": r(normal_error_ratio(scores["train"], scores["val"]), 3),
            "separation_train": r(separation_ratio(scores["train"]), 2),
            "separation_val": r(separation_ratio(scores["val"]), 2),
        },
        "per_record": {str(rec): r(v["auc_roc"], 3)
                       for rec, v in per_record_auc(scores["val"]).items()},
        "history": {"epoch": [h["epoch"] for h in history],
                    "train": r([h["train_loss"] for h in history], 5),
                    "val": r([h["val_loss"] for h in history], 5)},
        "by_epoch": [
            {"epoch": row["epoch"], "is_best": row["is_best"], "split": row["split"],
             "auc_roc": r(row["auc_roc"]), "sensitivity": r(row["sensitivity"]),
             "separation": r(row["separation"], 2)}
            for row in curve
        ],
        **_curves(scores["val"]),
    }


def final_detail(latent: int) -> dict[str, Any]:
    """Lo que la página explica con el modelo final: confusión, tipos y el explorador de umbral."""
    run_id = latest_run(latent)
    c3 = json.loads((RESULTS_DIR / f"{run_id}__val.json").read_text(encoding="utf-8"))
    val = _scores(run_id, "val")
    error, symbol = val["error"], val["symbol"].astype(str)
    label, aami = val["label"], val["aami"].astype(str)
    threshold = c3["threshold"]["value"]

    per_symbol = []
    for sym in sorted(set(symbol), key=lambda s: -int(np.sum(symbol == s))):
        mask = symbol == sym
        per_symbol.append({
            "symbol": sym, "name": SYMBOLS[sym][0], "aami": str(aami[mask][0]),
            "n": int(mask.sum()), "flagged": int(np.sum(error[mask] > threshold)),
            "normal": bool(sym == "N"),
        })

    # Histograma en escala log para mover el umbral en el navegador: con los conteos por
    # intervalo se recalculan sensibilidad y especificidad sin publicar el error de cada latido
    # El umbral del proyecto es uno de los bordes: en él, el histograma da exactamente C3
    edges = np.logspace(np.log10(error.min()), np.log10(error.max() * 1.0001), 121)
    edges = np.unique(np.append(edges, threshold))
    groups = {"N": label == 0, "S": aami == "S", "V": aami == "V",
              "otros": (label == 1) & ~np.isin(aami, ["S", "V"])}
    hist = {k: np.histogram(error[m], bins=edges)[0].tolist() for k, m in groups.items()}
    return {
        "run_id": run_id,
        "threshold": r(threshold, 5),
        "n": c3["n"],
        "confusion": c3["confusion"],
        "global": {k: r(v) for k, v in c3["global"].items()},
        "clean_normal_median": r(float(np.median(error[clean_normal_mask(val)])), 5),
        "per_symbol": per_symbol,
        "hist": {"edges": r(edges, 7), "threshold_index": int(np.searchsorted(edges, threshold)),
                 **hist},
    }


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


def main() -> None:
    content = {
        "generated": {"git_commit": _git_commit()},
        "final": FINAL,
        "models": [model_entry(latent) for latent in LATENTS],
        "final_detail": final_detail(FINAL),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(content, ensure_ascii=False, separators=(",", ":")),
                        encoding="utf-8")
    print(f"{OUT_PATH}: {OUT_PATH.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
