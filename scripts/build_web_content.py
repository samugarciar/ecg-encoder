"""Genera el contenido de las páginas explicativas de la web (web/content/*.json).

Uso: python scripts/build_web_content.py
Sale de C1 (data/processed/beats.npz) y de los registros crudos de MIT-BIH, siempre de DS1:
train y val. Ningún registro de test se lee ni se grafica (regla 4). Escribe datos.json con lo
que muestra web/datos.html: un latido anotado, los tipos de latido, la limpieza y los conteos.
"""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pandas as pd
from scipy import signal

from ecg import config
from ecg.io import load_beats
from ecg.paths import PROCESSED_DIR, RAW_DIR, REPO_ROOT

OUT_DIR = REPO_ROOT / "web" / "content"
SPLIT_OF = ({r: "train" for r in config.DS1_TRAIN} | {r: "val" for r in config.DS1_VAL}
            | {r: "test" for r in config.DS2_TEST})
SOS = signal.butter(config.FILTER_ORDER, config.BANDPASS, btype="bandpass", fs=config.FS,
                    output="sos")

# Qué significa cada símbolo para un médico (descripción breve, en lenguaje claro)
SYMBOLS = {
    "N": ("Normal", "Nace en el nódulo sinusal y recorre el corazón por el camino habitual."),
    "L": ("Bloqueo de rama izquierda", "El impulso no baja por la rama izquierda: el ventrículo "
          "izquierdo se activa tarde y el QRS se ensancha."),
    "R": ("Bloqueo de rama derecha", "Lo mismo, por la rama derecha: QRS ancho, a menudo con una "
          "muesca."),
    "A": ("Prematuro auricular", "Una zona de la aurícula dispara antes de tiempo. El QRS "
          "suele ser normal; cambia la onda P y el ritmo."),
    "a": ("Prematuro auricular aberrante", "Prematuro auricular que llega cuando una rama aún "
          "no se recupera, así que el QRS se deforma."),
    "J": ("Prematuro nodal", "Dispara antes de tiempo la unión entre aurículas y ventrículos."),
    "j": ("Escape nodal", "La unión toma el mando cuando el nódulo sinusal falla."),
    "e": ("Escape auricular", "Una zona de la aurícula toma el mando cuando el nódulo sinusal "
          "falla."),
    "V": ("Extrasístole ventricular", "Nace en el ventrículo: sin onda P, con QRS ancho y "
          "deformado y una T de sentido opuesto."),
    "E": ("Escape ventricular", "El ventrículo toma el mando porque los marcapasos de arriba "
          "fallan."),
    "F": ("Fusión", "Un latido normal y uno ventricular coinciden: la forma queda a medio camino."),
    "Q": ("No clasificable", "El cardiólogo no pudo asignarle un tipo."),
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
    if SPLIT_OF.get(record) not in {"train", "val"}:
        raise PermissionError(f"El registro {record} no es de DS1: la web solo muestra train y val")
    return record


def load_mlii(record: int) -> np.ndarray:
    """MLII en mV, eligiendo la columna por nombre (en el 114 es la segunda)."""
    df = pd.read_csv(RAW_DIR / f"{_dev_record(record)}.csv")
    df.columns = [c.strip("'") for c in df.columns]
    return (df[config.LEAD].to_numpy() - config.ADC_ZERO) / config.ADC_GAIN


def read_annotations(record: int) -> pd.DataFrame:
    """Anotaciones de un registro: muestra, símbolo, subtipo y texto auxiliar."""
    rows = []
    with open(RAW_DIR / f"{record}annotations.txt", encoding="utf-8") as f:
        next(f)
        for line in f:
            fixed, _, aux = line.rstrip("\n").partition("\t")
            _, sample, symbol, sub, _, _ = fixed.split()
            rows.append((int(sample), symbol, int(sub), aux.strip()))
    return pd.DataFrame(rows, columns=["sample", "symbol", "sub", "aux"])


def r3(values) -> list[float]:
    return [round(float(v), 3) for v in values]


def annotated_beat(beats: dict) -> dict:
    """Latido N típico del registro 101 (mediana) con sus ondas ubicadas."""
    mask = (beats["record"] == 101) & (beats["symbol"] == "N") & ~beats["mlii_noisy"]
    beat = np.median(beats["X"][mask], axis=0)
    pre = config.WIN_PRE
    ms = (np.arange(config.WIN_LEN) - pre) * 1000 / config.FS
    idx = lambda lo, hi: np.flatnonzero((ms >= lo) & (ms <= hi))  # noqa: E731
    p, t = idx(-240, -60), idx(120, 420)
    q, s = idx(-60, 0), idx(0, 70)
    marks = {
        "P": int(p[np.argmax(beat[p])]), "Q": int(q[np.argmin(beat[q])]), "R": pre,
        "S": int(s[np.argmin(beat[s])]), "T": int(t[np.argmax(beat[t])]),
    }
    return {"record": 101, "n": int(mask.sum()), "t_ms": r3(ms), "mv": r3(beat), "marks": marks}


def rhythm_strip(record: int, t0: float, seconds: float) -> dict:
    """Tramo filtrado con sus latidos anotados, para leer el ritmo y la frecuencia cardíaca."""
    x = signal.sosfiltfilt(SOS, load_mlii(record))
    a, b = int(t0 * config.FS), int((t0 + seconds) * config.FS)
    ann = read_annotations(record)
    inside = ann[(ann["sample"] >= a) & (ann["sample"] < b) & ann["symbol"].isin(config.AAMI_MAP)]
    return {"record": record, "t0": t0, "fs": config.FS // 2, "mv": r3(x[a:b:2]),
            "beats": [{"t": round((r - a) / config.FS, 3), "symbol": s}
                      for r, s in zip(inside["sample"], inside["symbol"])]}


def beat_types(beats: dict) -> list[dict]:
    """Forma típica (mediana) y su variabilidad (percentiles 10 y 90) de cada símbolo en DS1."""
    out = []
    for sym, (name, desc) in SYMBOLS.items():
        mask = (beats["symbol"] == sym) & ~beats["mlii_noisy"]
        n = int(mask.sum())
        if n < 5:
            continue
        X = beats["X"][mask]
        out.append({"symbol": sym, "aami": config.AAMI_MAP[sym], "name": name, "desc": desc, "n": n,
                    "label": 0 if sym in config.NORMAL_SYMBOLS else 1,
                    "median": r3(np.median(X, axis=0)), "p10": r3(np.percentile(X, 10, axis=0)),
                    "p90": r3(np.percentile(X, 90, axis=0))})
    return out


def cleaning(beats: dict) -> dict:
    """Las figuras de la limpieza: filtro, respuesta en frecuencia, ventanas y z-score."""
    raw108 = load_mlii(108)
    filt108 = signal.sosfiltfilt(SOS, raw108)
    a, b = 1213 * config.FS, 1221 * config.FS
    freqs = np.geomspace(0.05, config.FS / 2, 200)
    _, h = signal.sosfreqz(SOS, worN=freqs, fs=config.FS)

    x119 = signal.sosfiltfilt(SOS, load_mlii(119))
    a119, b119 = int(22.2 * config.FS), int(27.2 * config.FS)
    ann119 = read_annotations(119)
    in119 = ann119[(ann119["sample"] >= a119) & (ann119["sample"] < b119)
                   & ann119["symbol"].isin(config.AAMI_MAP)]

    train = (beats["split"] == "train") & (beats["label"] == 0) & ~beats["mlii_noisy"]
    amplitude = pd.Series(np.ptp(beats["X"][train], axis=1))
    by_record = amplitude.groupby(beats["record"][train]).median().sort_values()
    picked = [int(by_record.index[0]), int(by_record.index[len(by_record) // 2]),
              int(by_record.index[-1])]
    zs = []
    for rec in picked:
        x = beats["X"][train & (beats["record"] == rec)][100]
        zs.append({"record": rec, "mv": r3(x), "z": r3((x - x.mean()) / x.std())})

    return {
        "filter": {"record": 108, "t0": 1213, "fs": config.FS // 2, "raw": r3(raw108[a:b:2]),
                   "filtered": r3(filt108[a:b:2]), "band": list(config.BANDPASS),
                   "order": config.FILTER_ORDER},
        "response": {"f": r3(freqs), "gain_db": r3(40 * np.log10(np.maximum(np.abs(h), 1e-6)))},
        "windows": {"record": 119, "t0": 22.2, "fs": config.FS // 2, "mv": r3(x119[a119:b119:2]),
                    "pre_ms": round(config.WIN_PRE * 1000 / config.FS, 1),
                    "post_ms": round(config.WIN_POST * 1000 / config.FS, 1),
                    "beats": [{"t": round((r - a119) / config.FS, 3), "symbol": s}
                              for r, s in zip(in119["sample"], in119["symbol"])]},
        "zscore": zs,
    }


def counts(beats: dict) -> dict:
    """El embudo de los datos, de las anotaciones crudas a los latidos de entrenamiento."""
    meta = json.loads((PROCESSED_DIR / "meta.json").read_text(encoding="utf-8"))
    n_split = {s: sum(meta["counts"][s].values()) for s in ("train", "val", "test")}
    all_records = sorted(int(p.stem) for p in RAW_DIR.glob("*.csv"))
    n_ann = n_beats = n_beats_44 = 0
    for rec in all_records:
        ann = read_annotations(rec)
        is_beat = ann["symbol"].isin(config.AAMI_MAP)
        n_ann += len(ann)
        n_beats += int(is_beat.sum())
        if rec in SPLIT_OF:
            n_beats_44 += int(is_beat.sum())
    train_n = (beats["split"] == "train") & (beats["label"] == 0)
    return {
        "funnel": [
            {"label": "anotaciones en los 48 registros", "n": n_ann},
            {"label": "son latidos (15 símbolos AAMI)", "n": n_beats},
            {"label": "en los 44 registros sin marcapasos", "n": n_beats_44},
            {"label": "con la ventana completa (sin bordes)", "n": sum(n_split.values())},
            {"label": "de los 18 pacientes de entrenamiento", "n": n_split["train"]},
            {"label": "normales (N) de entrenamiento", "n": int(train_n.sum())},
            {"label": "normales sin ruido: con estos aprende",
             "n": int((train_n & ~beats["mlii_noisy"]).sum())},
        ],
        "splits": {"train": config.DS1_TRAIN, "val": config.DS1_VAL, "test": config.DS2_TEST,
                   "excluded": config.EXCLUDED},
        "beats_by_split": n_split,
        "aami_by_split": meta["counts"],
    }


def main() -> None:
    beats = load_beats()  # train y val; test bloqueado
    content = {
        "generated": {"git_commit": _git_commit(),
                      "data_version": json.loads((PROCESSED_DIR / "meta.json").read_text(
                          encoding="utf-8"))["data_version"]},
        "reading": {"beat": annotated_beat(beats), "strip": rhythm_strip(101, 0.0, 10.0)},
        "types": beat_types(beats),
        "cleaning": cleaning(beats),
        "counts": counts(beats),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / "datos.json"
    text = json.dumps(content, ensure_ascii=False, separators=(",", ":"))
    path.write_text(text, encoding="utf-8")
    print(f"{path}: {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
