"""Genera el contenido de la página de arquitecturas de la web (web/content/arquitectura.json).

Uso: python scripts/build_web_arquitectura.py
Sale de la arquitectura (ecg.models.autoencoder), de los runs que comparan el tamaño del cuello
(runs/<run_id>/: config.yaml, meta.json, history.json, model.pt, scores_*.npz y
checkpoint_curve.json, solo lectura) y de sus métricas en results/. Los latidos de ejemplo son
de val (DS1): ningún registro de test se lee ni se grafica (regla 4). Las formas de los tensores
y los campos receptivos se miden sobre el modelo instanciado; si no coinciden con la cuenta
esperada, el script se detiene (regla 11).
"""

from __future__ import annotations

import copy
import json
import subprocess
from typing import Any

import numpy as np
import torch
from torch import nn

from ecg import config
from ecg.evaluate.diagnostics import normal_error_ratio, per_record_auc
from ecg.io import load_beats
from ecg.models.autoencoder import ConvAutoencoder, count_parameters
from ecg.models.preprocessing import prepare_inputs
from ecg.paths import CONFIGS_DIR, PROCESSED_DIR, REPO_ROOT, RESULTS_DIR, RUNS_DIR
from ecg.score import load_run
from ecg.train import load_config

OUT_DIR = REPO_ROOT / "web" / "content"

# Los runs del 13 de diciembre: mismo equipo, semilla y datos; solo cambia latent_dim
RUN_IDS = (
    "20261213-1905_samugarciar_cuello32_mps",
    "20261213-1915_samugarciar_cuello16_mps",
    "20261213-1923_samugarciar_cuello8_mps",
    "20261213-1952_samugarciar_cuello4_mps",
)
# Runs anteriores del equipo con los mismos cuellos (solo quedan sus métricas en results/)
EARLIER_RUN_IDS = ("20261112-1204_jose_latente16_mps", "20261112-1216_jose_latente8_mps")
# D-024: el cuello del modelo final (None mientras no esté decidido)
CHOSEN_LATENT: int | None = 8

SPLIT_OF = ({r: "train" for r in config.DS1_TRAIN} | {r: "val" for r in config.DS1_VAL}
            | {r: "test" for r in config.DS2_TEST})


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"
    return out.stdout.strip()


def _dev_record(record: int) -> int:
    """Solo registros de DS1 (train y val): test no se mira (regla 4)."""
    if SPLIT_OF.get(record) not in {"train", "val"}:
        raise PermissionError(f"El registro {record} no es de DS1: la web solo muestra train y val")
    return record


def r3(values) -> list[float]:
    return [round(float(v), 3) for v in values]


def r2(values) -> list[float]:
    """Valores en unidades de z-score: dos decimales sobran para dibujarlos."""
    return [round(float(v), 2) for v in values]


def sig(value: float, digits: int = 4) -> float:
    """Redondea a `digits` cifras significativas (para errores pequeños como 0,0035)."""
    return float(f"{float(value):.{digits}g}")


def _ms(samples: float) -> float:
    return round(samples * 1000 / config.FS, 1)


def _n_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def _shapes(model: ConvAutoencoder) -> dict[str, tuple[int, ...]]:
    """Forma de salida (sin el lote) de cada bloque, medida con un latido de ceros."""
    out: dict[str, tuple[int, ...]] = {}
    blocks = {f"enc{i + 1}": b for i, b in enumerate(model.encoder)}
    blocks |= {"to_latent": model.to_latent, "from_latent": model.from_latent}
    blocks |= {f"dec{i + 1}": b for i, b in enumerate(model.decoder)}
    hooks = [m.register_forward_hook(lambda _m, _i, o, k=k: out.__setitem__(k, tuple(o.shape[1:])))
             for k, m in blocks.items()]
    with torch.no_grad():
        model(torch.zeros(1, 1, model.input_length))
    for h in hooks:
        h.remove()
    return out


def layer_table(model: ConvAutoencoder) -> list[dict[str, Any]]:
    """Las etapas del reloj de arena con su forma (canales, largo) y sus parámetros.

    El decoder de ConvAutoencoder tiene tres bloques de subida y, al final, una interpolación y
    una convolución sueltas; aquí esas dos últimas forman la etapa `dec4`.
    """
    s = _shapes(model)
    k = model.decoder
    n = len(model.channels)
    expected = [(c, model.input_length // 2 ** (i + 1)) for i, c in enumerate(model.channels)]
    measured = [s[f"enc{i + 1}"] for i in range(n)]
    if measured != expected:
        raise ValueError(f"Formas del encoder inesperadas: {measured} (se esperaba {expected})")
    flat = model.channels[-1] * model.bottleneck_length
    stages = [{"id": "input", "kind": "input", "out": [1, model.input_length], "params": 0}]
    prev = [1, model.input_length]
    for i in range(n):
        stages.append({"id": f"enc{i + 1}", "kind": "down", "level": i + 1, "in": prev,
                       "out": list(s[f"enc{i + 1}"]), "params": _n_params(model.encoder[i])})
        prev = list(s[f"enc{i + 1}"])
    stages.append({"id": "to_latent", "kind": "dense_in", "in": [flat],
                   "out": list(s["to_latent"]), "params": _n_params(model.to_latent)})
    stages.append({"id": "from_latent", "kind": "dense_out", "in": list(s["to_latent"]),
                   "out": [model.channels[-1], model.bottleneck_length],
                   "params": _n_params(model.from_latent)})
    prev = [model.channels[-1], model.bottleneck_length]
    for i in range(n - 1):
        out = list(s[f"dec{i + 1}"])
        stages.append({"id": f"dec{i + 1}", "kind": "up", "in": prev, "up": [prev[0], prev[1] * 2],
                       "out": out, "params": _n_params(k[i])})
        prev = out
    last_out = list(s[f"dec{n + 1}"])
    stages.append({"id": f"dec{n}", "kind": "up_last", "in": prev, "up": [prev[0], prev[1] * 2],
                   "out": last_out, "params": _n_params(k[n - 1]) + _n_params(k[n])})
    if last_out != [1, model.input_length]:
        raise ValueError(f"La salida mide {last_out}, no [1, {model.input_length}]")
    total = sum(st["params"] for st in stages)
    if total != count_parameters(model):
        raise ValueError(f"Las etapas suman {total} parámetros y el modelo tiene "
                         f"{count_parameters(model)}")
    return stages


def receptive_fields(model: ConvAutoencoder, kernel_size: int) -> list[dict[str, Any]]:
    """Muestras de la entrada que ve una posición de cada nivel del encoder, y el cuello.

    Cuenta: rf_l = rf_(l-1) + (kernel - 1) · salto_(l-1), con salto_l = 2^l (paso 2 por nivel).
    Medida: soporte del gradiente de una posición central respecto de la entrada, en una copia
    lineal del encoder (sin ReLU, que puede anular caminos). Si difieren, se detiene.
    """
    linear = copy.deepcopy(model.encoder).eval()
    for block in linear:
        block[2] = nn.Identity()
    out = []
    rf, jump = 1, 1
    for level in range(1, len(model.channels) + 1):
        rf, jump = rf + (kernel_size - 1) * jump, jump * 2
        x = torch.zeros(1, 1, model.input_length, requires_grad=True)
        y = linear[:level](x)
        y[0, :, y.shape[-1] // 2].sum().backward()
        support = np.flatnonzero(x.grad[0, 0].abs().numpy() > 0)
        measured = int(support[-1] - support[0] + 1)
        if measured != rf:
            raise ValueError(f"Campo receptivo del nivel {level}: medido {measured}, contado {rf}")
        out.append({"level": level, "samples": rf, "ms": _ms(rf), "stride": jump,
                    "positions": int(y.shape[-1])})
    # El cuello denso: cada valor latente depende de las 256 muestras
    x = torch.zeros(1, 1, model.input_length, requires_grad=True)
    model.to_latent(linear(x).flatten(1))[0, 0].backward()
    dense = int(np.count_nonzero(x.grad[0, 0].abs().numpy() > 0))
    if dense != model.input_length:
        raise ValueError(f"El primer valor del cuello ve {dense} muestras, no {model.input_length}")
    out.append({"level": "dense", "samples": dense, "ms": _ms(dense)})
    return out


def _closest_to_median(Z: np.ndarray) -> int:
    """Índice del latido más parecido (menor MSE) a la mediana punto a punto del grupo."""
    med = np.median(Z, axis=0)
    return int(np.argmin(np.mean((Z - med) ** 2, axis=1)))


def _example(models: dict[int, tuple[ConvAutoencoder, dict]], beats: dict, mask: np.ndarray,
             keep_mv: bool) -> dict:
    """El latido más típico del grupo `mask` y lo que hace con él cada run (cuello y salida)."""
    idx = np.flatnonzero(mask)
    i = int(idx[_closest_to_median(prepare_inputs(beats["X"][idx], "zscore"))])
    record = _dev_record(int(beats["record"][i]))
    z = prepare_inputs(beats["X"][i][None, :], "zscore")
    per_run = {}
    for latent, (model, cfg) in models.items():
        if cfg["data"]["normalization"] != "zscore":
            raise ValueError("Los runs de la comparación deberían normalizar con z-score")
        with torch.no_grad():
            code = model.encode(torch.from_numpy(z).unsqueeze(1))
            recon = model.decode(code)[0, 0].numpy()
        per_run[str(latent)] = {"recon": r2(recon), "latent": r2(code[0].numpy()),
                                "error": sig(np.mean((z[0] - recon) ** 2))}
    out = {"record": record, "symbol": str(beats["symbol"][i]), "group_size": int(len(idx)),
           "z": r2(z[0]), "runs": per_run}
    if keep_mv:
        out["mv"] = r3(beats["X"][i])
    return out


def example_beats(models: dict[int, tuple[ConvAutoencoder, dict]], beats: dict) -> list[dict]:
    """Latidos limpios de val, el más parecido a la mediana de su grupo (no se eligen por error).

    Un N, el típico de todos los N de val, y un V típico de cada uno de los dos registros de val
    con más V. Se guarda en mV solo el N, que es el que se dibuja sobre papel de ECG.
    """
    clean_val = (beats["split"] == "val") & ~beats["mlii_noisy"]
    out = [_example(models, beats, clean_val & (beats["symbol"] == "N"), keep_mv=True)]
    is_v = clean_val & (beats["symbol"] == "V")
    records, counts = np.unique(beats["record"][is_v], return_counts=True)
    for rec in sorted(int(r) for r in records[np.argsort(counts)[::-1][:2]]):
        out.append(_example(models, beats, is_v & (beats["record"] == rec), keep_mv=False))
    return out


def v_by_record(run_id: str) -> dict[str, dict]:
    """Sensibilidad para los V de cada registro de val, con el error de C2 y el umbral del run."""
    scores = np.load(RUNS_DIR / run_id / "scores_val.npz")
    val = json.loads((RESULTS_DIR / f"{run_id}__val.json").read_text(encoding="utf-8"))
    flagged = scores["error"] > val["threshold"]["value"]
    out = {}
    for rec in config.DS1_VAL:
        v = (scores["record"] == _dev_record(rec)) & (scores["symbol"] == "V")
        if v.sum():
            out[str(rec)] = {"n": int(v.sum()), "detected": int(flagged[v].sum())}
    return out


def kernel_demo(model: ConvAutoencoder, z: list[float]) -> dict:
    """Un filtro real del primer nivel del modelo final recorriendo el latido N de ejemplo."""
    first = model.encoder[0]
    with torch.no_grad():
        act = first(torch.tensor(z, dtype=torch.float32)[None, None, :])[0].numpy()
    ch = int(np.argmax(act.std(axis=1)))  # el canal que más cambia a lo largo del latido
    conv = first[0]
    return {"latent_dim": model.latent_dim, "channel": ch, "n_filters": int(conv.out_channels),
            "weights": r3(conv.weight[ch, 0].detach().numpy()),
            "stride": int(conv.stride[0]), "padding": int(conv.padding[0]),
            "out": r3(act[ch])}


def _comparable(cfg: dict) -> dict:
    """El config sin lo que puede cambiar entre runs comparables: el nombre, el cuello y
    `checkpoint_every` (solo guarda copias de los pesos, no cambia el entrenamiento)."""
    out = copy.deepcopy(cfg)
    out.pop("name", None)
    out["model"].pop("latent_dim")
    out["training"].pop("checkpoint_every", None)
    return out


def diagnostics(run_id: str) -> dict:
    """Lo que explica las diferencias entre cuellos, con las funciones de ecg.evaluate.diagnostics.

    - normal_error_ratio: error típico de los N limpios de val sobre el de train (pacientes nuevos).
    - auc_by_record: AUC-ROC de cada paciente de val.
    - checkpoints: detección en val de los pesos guardados cada 10 épocas y de la mejor época
      (checkpoint_curve.json; solo diagnóstico, no elige el modelo).
    """
    run_dir = RUNS_DIR / run_id
    train = dict(np.load(run_dir / "scores_train.npz"))
    val = dict(np.load(run_dir / "scores_val.npz"))
    for rec in set(val["record"].tolist()):
        _dev_record(int(rec))
    curve = json.loads((run_dir / "checkpoint_curve.json").read_text(encoding="utf-8"))
    return {
        "normal_error_ratio": round(normal_error_ratio(train, val), 4),
        "auc_by_record": {str(rec): None if r["auc_roc"] is None else round(r["auc_roc"], 3)
                          for rec, r in per_record_auc(val).items()},
        "checkpoints": [{"epoch": c["epoch"], "is_best": c["is_best"],
                         "auc_roc": round(c["auc_roc"], 3),
                         "sensitivity": round(c["sensitivity"], 3)}
                        for c in curve if c["split"] == "val"],
    }


def runs_summary(loaded: dict[str, tuple[ConvAutoencoder, dict]]) -> list[dict]:
    """Lo que muestra la comparación: parámetros, épocas, tiempo, curvas y métricas de val."""
    out, base_cfg = [], None
    for run_id, (model, cfg) in loaded.items():
        run_dir = RUNS_DIR / run_id
        meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
        history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
        val = json.loads((RESULTS_DIR / f"{run_id}__val.json").read_text(encoding="utf-8"))
        latent = int(cfg["model"]["latent_dim"])
        if count_parameters(model) != meta["parameters"]:
            raise ValueError(f"{run_id}: el modelo tiene {count_parameters(model)} parámetros y "
                             f"meta.json dice {meta['parameters']}")
        if len(history) != meta["epochs_run"]:
            raise ValueError(f"{run_id}: history tiene {len(history)} épocas y meta.json "
                             f"{meta['epochs_run']}")
        # Lo único que debe cambiar entre los tres configs es latent_dim (y el nombre)
        if base_cfg is None:
            base_cfg = _comparable(cfg)
        elif _comparable(cfg) != base_cfg:
            raise ValueError(f"{run_id}: su config difiere en algo más que latent_dim")
        g = val["global"]
        out.append({
            "run_id": run_id, "latent_dim": latent, "parameters": meta["parameters"],
            "epochs_run": meta["epochs_run"], "best_epoch": meta["best_epoch"],
            "stopped_early": meta["stopped_early"], "seconds": round(meta["seconds"]),
            "device": meta["device"], "best_val_loss": sig(meta["best_val_loss"]),
            "history": {"train": [sig(e["train_loss"]) for e in history],
                        "val": [sig(e["val_loss"]) for e in history]},
            "val": {"auc_roc": round(g["auc_roc"], 3), "auc_pr": round(g["auc_pr"], 3),
                    "sensitivity": round(g["sensitivity"], 3),
                    "specificity": round(g["specificity"], 3),
                    "sens_S": round(val["per_aami_sensitivity"]["S"], 3),
                    "sens_V": round(val["per_aami_sensitivity"]["V"], 3),
                    "threshold": sig(val["threshold"]["value"]),
                    "n_normal": val["n"]["normal"], "n_anomalous": val["n"]["anomalous"],
                    "v_by_record": v_by_record(run_id)},
            "diagnostics": diagnostics(run_id),
        })
    return out


def earlier_runs(reference: dict) -> list[dict]:
    """Métricas de val de runs anteriores con el mismo cuello, y si su config era la misma
    que la de los runs nuevos (`reference`, el config de uno de ellos)."""
    out = []
    for run_id in EARLIER_RUN_IDS:
        path = RESULTS_DIR / f"{run_id}__val.json"
        if not path.exists():
            continue
        val = json.loads(path.read_text(encoding="utf-8"))
        cfg = load_config(CONFIGS_DIR / "train" / f"{run_id.split('_', 2)[2]}.yaml")
        out.append({"run_id": run_id, "latent_dim": int(cfg["model"]["latent_dim"]),
                    "same_config": _comparable(cfg) == _comparable(reference),
                    "auc_roc": round(val["global"]["auc_roc"], 3),
                    "sensitivity": round(val["global"]["sensitivity"], 3)})
    return out


def training_info(cfg: dict, meta: dict) -> dict:
    t = cfg["training"]
    return {"n_train": meta["n_train"], "n_train_noisy_excluded": meta["n_train_noisy_excluded"],
            "n_val_clean": meta["n_val"], "train_records": len(config.DS1_TRAIN),
            "val_records": len(config.DS1_VAL), "val_record_ids": config.DS1_VAL,
            "test_records": len(config.DS2_TEST), "batch_size": t["batch_size"],
            "learning_rate": t["learning_rate"], "max_epochs": t["max_epochs"],
            "patience": t["patience"], "seed": cfg["seed"], "device": cfg["device"],
            "loss": "MSE", "optimizer": "Adam", "threshold_percentile": 95}


def main() -> None:
    loaded = {run_id: load_run(RUNS_DIR / run_id) for run_id in RUN_IDS}
    models = {int(cfg["model"]["latent_dim"]): (m, cfg) for m, cfg in loaded.values()}
    # La forma y el filtro de ejemplo son los del modelo final (D-024); si no hay, la base (D-022)
    base, base_cfg = models[CHOSEN_LATENT or 32]
    kernel = int(base_cfg["model"]["kernel_size"])
    beats = load_beats(splits=("val",))  # solo val: test bloqueado
    examples = example_beats(models, beats)
    meta = json.loads((RUNS_DIR / RUN_IDS[0] / "meta.json").read_text(encoding="utf-8"))
    content = {
        "generated": {"git_commit": _git_commit(),
                      "data_version": json.loads((PROCESSED_DIR / "meta.json").read_text(
                          encoding="utf-8"))["data_version"]},
        "model": {"input_length": base.input_length, "fs": config.FS, "win_pre": config.WIN_PRE,
                  "channels": list(base.channels), "kernel_size": kernel,
                  "stages": layer_table(base),
                  "params_by_latent": {str(lat): count_parameters(m)
                                       for lat, (m, _c) in models.items()},
                  "receptive_field": receptive_fields(base, kernel)},
        "examples": examples,
        "kernel_demo": kernel_demo(base, examples[0]["z"]),
        "runs": runs_summary(loaded),
        "earlier_runs": earlier_runs(base_cfg),
        "training": training_info(base_cfg, meta),
        "decision": {"id": "D-024", "chosen": CHOSEN_LATENT},
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "arquitectura.json"
    text = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    print(f"{path}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
