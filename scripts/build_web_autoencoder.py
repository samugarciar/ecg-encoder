"""Genera el contenido de la página del autoencoder de la web (web/content/autoencoder.json).

Uso: python scripts/build_web_autoencoder.py [--run <run_id o carpeta del run>]
Por defecto usa el run del modelo final, con cuello de 8 (D-024); --run permite generarlo con otro.
Sale del run (pesos y scores_val.npz, contrato C2), de su resultado en results/ (umbral, C3) y de
los latidos de val. Solo se leen registros de DS1: ningún registro de test se lee ni se grafica
(regla 4). Escribe lo que muestra web/autoencoder.html:

- pipeline: un latido N y uno V de val que atraviesan la red, con sus mapas internos y sus
  valores del cuello.
- gallery: seis latidos N, S y V de val, de menor a mayor error, con su reconstrucción.
- conv: tres filtros reales de la primera capa, para la animación de la convolución.
- errors: el histograma del error en val (escala log) con el umbral P95 (D-010).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from ecg import config
from ecg.evaluate.metrics import fit_threshold
from ecg.io import load_beats
from ecg.models.autoencoder import ConvAutoencoder
from ecg.paths import PROCESSED_DIR, REPO_ROOT, RESULTS_DIR, RUNS_DIR
from ecg.score import load_run, reconstruct

OUT_DIR = REPO_ROOT / "web" / "content"
DEFAULT_RUN = "20261213-1923_samugarciar_cuello8_mps"
SPLIT_OF = ({r: "train" for r in config.DS1_TRAIN} | {r: "val" for r in config.DS1_VAL}
            | {r: "test" for r in config.DS2_TEST})

# Clases que se muestran: N limpios (label 0) y las dos familias de anómalos más numerosas
S_SYMBOLS = [s for s, a in config.AAMI_MAP.items() if a == "S"]
V_SYMBOLS = [s for s, a in config.AAMI_MAP.items() if a == "V"]
# Percentiles del error de cada clase con que se eligen los ejemplos de la galería
GALLERY_QUANTILES = (0.02, 0.2, 0.4, 0.6, 0.8, 0.98)
# Filas máximas de cada mapa interno que se exporta (ver heatmap)
MAP_ROWS = 32
# La galería va a media resolución (una muestra de cada dos; el pico R, la 90, se conserva)
GALLERY_EVERY = 2
# Ancho de cada barra del histograma en log10(error): 0,02 es un 4,7 % más de error por barra
HIST_STEP = 0.02
# Formas de referencia de 7 muestras para elegir filtros de la primera capa que se entiendan
FILTER_TEMPLATES = {
    "subida": np.linspace(-1, 1, 7),
    "bajada": np.linspace(1, -1, 7),
    "promedio": np.ones(7),
}


def _git_commit() -> str:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT,
                             capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"
    return out.stdout.strip()


def _dev_record(record: int) -> int:
    """Solo registros de DS1 (train y val): test no se mira (regla 4)."""
    if SPLIT_OF.get(int(record)) not in {"train", "val"}:
        raise PermissionError(f"El registro {record} no es de DS1: la web solo muestra train y val")
    return int(record)


def r2(values) -> list[float]:
    return [round(float(v), 2) for v in np.ravel(values)]


def r3(values) -> list[float]:
    return [round(float(v), 3) for v in np.ravel(values)]


def resolve_run(arg: str) -> Path:
    """Acepta el run_id (se busca en runs/) o la carpeta del run."""
    path = Path(arg)
    return path if path.is_dir() else RUNS_DIR / arg


def heatmap(m: np.ndarray) -> dict:
    """Mapa (canales × tiempo) como texto hexadecimal: 0 = apagado, f = el máximo del mapa.

    Se grafica la intensidad |v| de cada canal. Los canales se ordenan por el momento en que se
    encienden más, para que el mapa se lea de arriba abajo; los que no se encienden van al final.
    Para que el archivo sea liviano, cada fila junta hasta MAP_ROWS canales vecinos (su máximo):
    en pantalla un mapa mide menos de 100 px de alto, así que no se pierde nada visible.
    """
    v = np.abs(m)
    order = sorted(range(len(v)), key=lambda c: (int(np.argmax(v[c])) if v[c].max() > 0
                                                 else v.shape[1], c))
    v = v[order]
    rows = min(len(v), MAP_ROWS)
    v = v.reshape(rows, len(v) // rows, -1).max(axis=1)
    peak = v.max()
    q = np.rint(15 * v / peak).astype(int) if peak > 0 else np.zeros_like(v, dtype=int)
    text = "".join(f"{x:x}" for x in q.ravel())
    return {"channels": int(m.shape[0]), "length": int(m.shape[1]), "rows": rows, "data": text}


@torch.no_grad()
def trace_through(model: ConvAutoencoder, x: np.ndarray) -> dict:
    """Pasa un latido normalizado por la red y guarda lo que sale en cada nivel."""
    h = torch.from_numpy(x.astype(np.float32))[None, None, :]
    encoder = []
    for block in model.encoder:
        h = block(h)
        encoder.append(h[0].numpy())
    z = model.to_latent(h.flatten(1))
    d = model.from_latent(z).view(-1, model.channels[-1], model.bottleneck_length)
    decoder = [d[0].numpy()]  # salida de la capa densa, sin activación: se grafica |v|
    for block in model.decoder[:-2]:
        d = block(d)
        decoder.append(d[0].numpy())
    out = model.decoder[-1](model.decoder[-2](d))[0, 0].numpy()
    full = model(torch.from_numpy(x.astype(np.float32))[None, None, :])[0, 0].numpy()
    if not np.allclose(out, full, atol=1e-5):
        raise RuntimeError("El recorrido por capas no reproduce la salida del modelo")
    return {"latent": z[0].numpy(), "encoder": encoder, "decoder": decoder, "out": out}


def closest(errors: np.ndarray, mask: np.ndarray, target: float) -> int:
    """Índice del latido de `mask` cuyo error está más cerca de `target`."""
    idx = np.flatnonzero(mask)
    return int(idx[np.argmin(np.abs(errors[idx] - target))])


def beat_record(beats: dict, scores: dict, i: int, inputs: np.ndarray,
                outputs: np.ndarray) -> dict:
    """Datos comunes de un latido de ejemplo; verifica que su error coincida con C2."""
    err = float(np.mean((inputs[i] - outputs[i]) ** 2))
    if not np.isclose(err, float(scores["error"][i]), rtol=1e-3):
        raise RuntimeError(f"El error recalculado ({err:.5f}) no coincide con C2 "
                           f"({float(scores['error'][i]):.5f}) en el latido {i}")
    return {"record": _dev_record(beats["record"][i]), "symbol": str(beats["symbol"][i]),
            "error": round(float(scores["error"][i]), 4)}


def classes(scores: dict) -> dict[str, np.ndarray]:
    """Máscaras de las clases que se muestran, sin los latidos ruidosos (D-020)."""
    clean = ~scores["mlii_noisy"]
    return {
        "N": (scores["label"] == 0) & clean,
        "S": np.isin(scores["symbol"], S_SYMBOLS) & clean,
        "V": np.isin(scores["symbol"], V_SYMBOLS) & clean,
    }


def typical(scores: dict, mask: np.ndarray) -> int:
    """El latido de `mask` con el error mediano de su clase."""
    return closest(scores["error"], mask, float(np.median(scores["error"][mask])))


def pipeline(model, beats, scores, inputs, outputs, masks) -> list[dict]:
    """Un latido N y uno V de val, cada uno con el error mediano de su clase."""
    out = []
    for kind in ("N", "V"):
        i = typical(scores, masks[kind])
        t = trace_through(model, inputs[i])
        out.append({
            "kind": kind, **beat_record(beats, scores, i, inputs, outputs),
            "x": r2(inputs[i]), "recon": r2(outputs[i]), "latent": r2(t["latent"]),
            "encoder": [heatmap(m) for m in t["encoder"]],
            "decoder": [heatmap(m) for m in t["decoder"]],
        })
    return out


def gallery(beats, scores, inputs, outputs, masks) -> dict:
    """Seis latidos de cada clase, en percentiles crecientes de su error."""
    out = {"every": GALLERY_EVERY}
    for kind, mask in masks.items():
        e = scores["error"][mask]
        items = []
        for q in GALLERY_QUANTILES:
            i = closest(scores["error"], mask, float(np.quantile(e, q)))
            items.append({"quantile": q, **beat_record(beats, scores, i, inputs, outputs),
                          "x": r2(inputs[i][::GALLERY_EVERY]),
                          "recon": r2(outputs[i][::GALLERY_EVERY])})
        out[kind] = items
    return out


def first_layer_filters(model, x: np.ndarray) -> list[dict]:
    """Los filtros de la primera capa que más se parecen a una subida, una bajada y un promedio."""
    conv = model.encoder[0][0]
    w = conv.weight.detach().numpy()[:, 0, :]
    b = conv.bias.detach().numpy()
    stride, pad = conv.stride[0], conv.padding[0]
    with torch.no_grad():
        ref = conv(torch.from_numpy(x.astype(np.float32))[None, None, :])[0].numpy()
    # La misma cuenta que hace la página: suma de 7 productos más el sesgo, con ceros en los bordes
    xp = np.pad(x, pad)
    mine = np.array([[w[c] @ xp[j * stride:j * stride + w.shape[1]] + b[c]
                      for j in range(ref.shape[1])] for c in range(len(w))])
    if not np.allclose(mine, ref, atol=1e-4):
        raise RuntimeError("La convolución recalculada no coincide con la de PyTorch")
    cos = {k: w @ t / np.linalg.norm(w, axis=1) / np.linalg.norm(t)
           for k, t in FILTER_TEMPLATES.items()}
    out, used = [], set()
    for kind, sim in cos.items():
        c = next(int(c) for c in np.argsort(-sim) if int(c) not in used)
        used.add(c)
        out.append({"kind": kind, "channel": c, "similarity": round(float(sim[c]), 2),
                    "w": r3(w[c]), "b": round(float(b[c]), 3)})
    return out


def error_histogram(scores: dict, masks: dict, threshold: float) -> dict:
    """Histograma de log10(error) por clase, con un borde de barra justo en el umbral.

    Así, al mover el umbral en la página por bordes de barra, los conteos son exactos.
    """
    log_err = np.log10(scores["error"].astype(np.float64))
    k = np.floor((log_err - np.log10(threshold)) / HIST_STEP).astype(int)
    k_min, k_max = int(k.min()), int(k.max())
    # Las mismas cuentas que C3: N limpios contra todos los anómalos de cada clase AAMI
    aami = scores["aami"].astype(str)
    anomalous = scores["label"] == 1
    groups = {
        "N": masks["N"],
        "S": anomalous & (aami == "S"),
        "V": anomalous & (aami == "V"),
        # Lo demás que el proyecto llama anómalo: fusión (F) y escapes auriculares (e)
        "other": anomalous & ~np.isin(aami, ["S", "V"]),
    }
    hist = {g: np.bincount(k[m] - k_min, minlength=k_max - k_min + 1).tolist()
            for g, m in groups.items()}
    # Conteos exactos en el umbral (error > umbral, como en C3), para verificar los de la página
    above = {g: int((scores["error"][m] > threshold).sum()) for g, m in groups.items()}
    from_bins = {g: int(sum(h[-k_min:])) for g, h in hist.items()}
    if above != from_bins:
        raise RuntimeError(f"Los conteos del histograma no cuadran con el umbral: {from_bins} "
                           f"contra {above}")
    noisy_n = (scores["label"] == 0) & scores["mlii_noisy"]
    return {
        "log_threshold": round(float(np.log10(threshold)), 6),
        "step": HIST_STEP,
        "k_min": k_min,
        "hist": hist,
        "n": {g: int(m.sum()) for g, m in groups.items()},
        "above": above,
        "median": {g: round(float(np.median(scores["error"][m])), 4) for g, m in groups.items()},
        "other_symbols": {str(s): int(n) for s, n in zip(
            *np.unique(scores["symbol"][groups["other"]], return_counts=True), strict=True)},
        "noisy_normal": {"n": int(noisy_n.sum()),
                         "above": int((scores["error"][noisy_n] > threshold).sum())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Genera web/content/autoencoder.json.")
    parser.add_argument("--run", default=DEFAULT_RUN, help="run_id o carpeta runs/<run_id>")
    args = parser.parse_args()
    run_dir = resolve_run(args.run)
    run_id = run_dir.name

    model, cfg = load_run(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    c3 = json.loads((RESULTS_DIR / f"{run_id}__val.json").read_text(encoding="utf-8"))
    with np.load(run_dir / "scores_val.npz", allow_pickle=False) as data:
        scores = {k: np.asarray(data[k]) for k in data.files}
    scores["symbol"] = scores["symbol"].astype(str)
    beats = load_beats(splits=("val",))  # solo val; test bloqueado
    for key in ("record", "symbol", "label"):
        if not np.array_equal(np.asarray(beats[key]).astype(scores[key].dtype), scores[key]):
            raise RuntimeError(f"Los latidos de val no están en el orden de C2 ('{key}')")
    for r in np.unique(scores["record"]):
        _dev_record(r)

    threshold = float(c3["threshold"]["value"])
    refit = fit_threshold(scores, c3["threshold"]["percentile"])
    if not np.isclose(refit, threshold, rtol=1e-6):
        raise RuntimeError(f"El umbral de C3 ({threshold}) no coincide con el de C2 ({refit})")

    inputs, outputs = reconstruct(model, beats["X"], cfg["data"]["normalization"])
    masks = classes(scores)
    pipe = pipeline(model, beats, scores, inputs, outputs, masks)
    m = cfg["model"]
    content = {
        "generated": {"git_commit": _git_commit(), "run_id": run_id,
                      "data_version": json.loads((PROCESSED_DIR / "meta.json").read_text(
                          encoding="utf-8"))["data_version"]},
        "run": {
            "run_id": run_id, "input_length": m["input_length"], "channels": m["channels"],
            "kernel_size": m["kernel_size"], "latent_dim": m["latent_dim"],
            "parameters": meta["parameters"], "n_train": meta["n_train"],
            "best_epoch": meta["best_epoch"], "epochs_run": meta["epochs_run"],
            "fs": config.FS, "win_pre": config.WIN_PRE,
            "threshold": threshold, "percentile": c3["threshold"]["percentile"],
            "confusion": c3["confusion"], "n": c3["n"],
            "sensitivity": c3["global"]["sensitivity"], "specificity": c3["global"]["specificity"],
            "auc_roc": c3["global"]["auc_roc"], "per_aami_sensitivity": c3["per_aami_sensitivity"],
        },
        "pipeline": pipe,
        "gallery": gallery(beats, scores, inputs, outputs, masks),
        "conv": {"stride": int(model.encoder[0][0].stride[0]),
                 "padding": int(model.encoder[0][0].padding[0]),
                 # El mismo latido N de pipeline[0]
                 "filters": first_layer_filters(model, inputs[typical(scores, masks["N"])])},
        "errors": error_histogram(scores, masks, threshold),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "autoencoder.json"
    text = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    print(f"{path}: {path.stat().st_size / 1024:.0f} KB · run {run_id}")


if __name__ == "__main__":
    main()
