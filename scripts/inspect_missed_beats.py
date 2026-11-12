"""Analiza qué latidos anómalos no detecta un run (solo train y val).

Uso: python -m scripts.inspect_missed_beats --run runs/<run_id> [--split val]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecg import config
from ecg.evaluate.metrics import DEFAULT_PERCENTILE, fit_threshold
from ecg.io import load_beats
from ecg.paths import PROCESSED_DIR, RESULTS_DIR
from ecg.score import load_run, reconstruct

DEV_SPLITS: tuple[str, ...] = ("train", "val")

# Zonas de la ventana, en muestras desde el R: P, QRS (±50 ms) y ST-T
QRS_HALF: int = round(0.050 * config.FS)
REGIONS: dict[str, tuple[int, int]] = {
    "P": (-config.WIN_PRE, -QRS_HALF),
    "QRS": (-QRS_HALF, QRS_HALF),
    "ST-T": (QRS_HALF, config.WIN_POST),
}
T_MS = (np.arange(config.WIN_LEN) - config.WIN_PRE) * 1000 / config.FS

C_INPUT, C_RECON = "#2a78d6", "#eb6834"
INK, MUTED = "#0b0b0b", "#52514e"
STYLE = {
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlesize": 10,
    "axes.edgecolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "axes.labelcolor": INK,
}


def region_errors(inputs: np.ndarray, outputs: np.ndarray) -> dict[str, np.ndarray]:
    """MSE por latido en cada zona y en la ventana completa (`total`)."""
    squared = (np.asarray(inputs, dtype=np.float32) - np.asarray(outputs, dtype=np.float32)) ** 2
    errors = {
        name: squared[:, start + config.WIN_PRE : stop + config.WIN_PRE].mean(axis=1)
        for name, (start, stop) in REGIONS.items()
    }
    errors["total"] = squared.mean(axis=1)
    return errors


def symbol_order(symbol: np.ndarray) -> list[str]:
    """N primero; después los símbolos de más a menos frecuentes."""
    uniques, counts = np.unique(np.asarray(symbol).astype(str), return_counts=True)
    pairs = sorted(zip(uniques.tolist(), counts.tolist()), key=lambda p: (p[0] != "N", -p[1], p[0]))
    return [sym for sym, _ in pairs]


def summarize_by_symbol(
    symbol: np.ndarray, label: np.ndarray, error: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Tabla por símbolo: latidos marcados (error > umbral) y no marcados."""
    symbol, label, error = np.asarray(symbol).astype(str), np.asarray(label), np.asarray(error)
    rows = []
    for sym in symbol_order(symbol):
        mask = symbol == sym
        sym_error = error[mask]
        flagged = sym_error > threshold
        rows.append({
            "simbolo": sym,
            "aami": config.AAMI_MAP.get(sym, "?"),
            "anomalo": int(label[mask].max()),
            "n": int(mask.sum()),
            "marcados": int(flagged.sum()),
            "no_marcados": int((~flagged).sum()),
            "pct_marcados": float(100 * flagged.mean()),
            "error_mediano_sobre_umbral": float(np.median(sym_error) / threshold),
            "no_marcados_sobre_umbral": (
                float(np.median(sym_error[~flagged]) / threshold) if (~flagged).any() else np.nan
            ),
        })
    return pd.DataFrame(rows)


def missed_by_record(
    record: np.ndarray, symbol: np.ndarray, label: np.ndarray, error: np.ndarray, threshold: float
) -> pd.DataFrame:
    """Anómalos no detectados por registro y símbolo."""
    missed = (np.asarray(label) == 1) & (np.asarray(error) <= threshold)
    if not missed.any():
        return pd.DataFrame()
    table = pd.crosstab(
        pd.Series(np.asarray(record)[missed], name="registro"),
        pd.Series(np.asarray(symbol).astype(str)[missed], name="simbolo"),
        margins=True,
        margins_name="total",
    )
    table.columns.name = None
    return table


def region_table(
    symbol: np.ndarray, error: np.ndarray, threshold: float, regions: dict[str, np.ndarray]
) -> pd.DataFrame:
    """Error mediano por zona para N y para cada anómalo, detectado o no."""
    symbol, error = np.asarray(symbol).astype(str), np.asarray(error)
    groups: list[tuple[str, np.ndarray]] = []
    for sym in symbol_order(symbol):
        if sym in config.NORMAL_SYMBOLS:
            groups.append((sym, symbol == sym))
            continue
        groups.append((f"{sym} no detectados", (symbol == sym) & (error <= threshold)))
        groups.append((f"{sym} detectados", (symbol == sym) & (error > threshold)))
    rows = []
    for name, mask in groups:
        if mask.any():
            medians = {zone: float(np.median(values[mask])) for zone, values in regions.items()}
            rows.append({"grupo": name, "n": int(mask.sum()), **medians})
    return pd.DataFrame(rows)


def pick_examples(indices: np.ndarray, error: np.ndarray, k: int) -> np.ndarray:
    """Hasta `k` índices repartidos a lo largo del error ordenado."""
    indices = np.asarray(indices)
    ordered = indices[np.argsort(np.asarray(error)[indices], kind="stable")]
    if len(ordered) <= k:
        return ordered
    return ordered[np.linspace(0, len(ordered) - 1, k).round().astype(int)]


def symbol_slug(sym: str) -> str:
    """Nombre de archivo para un símbolo (macOS no distingue mayúsculas)."""
    if sym.isalpha():
        return sym.upper() + ("_minuscula" if sym.islower() else "")
    return {"/": "barra"}.get(sym, f"u{ord(sym):04x}")


def plot_error_histograms(
    symbol: np.ndarray, error: np.ndarray, threshold: float, path: Path
) -> Path:
    """Histograma del error por símbolo con la línea del umbral."""
    symbol, error = np.asarray(symbol).astype(str), np.asarray(error)
    order = symbol_order(symbol)
    low = float(error[error > 0].min())
    high = float(max(error.max(), threshold)) * 1.05
    bins = np.geomspace(low, high, 50)
    n_cols = 3
    n_rows = int(np.ceil(len(order) / n_cols))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.6 * n_rows), sharex=True,
                                 squeeze=False)
        for i, (ax, sym) in enumerate(zip(axes.flat, order)):
            sym_error = error[symbol == sym]
            ax.hist(np.clip(sym_error, low, None), bins=bins, color=C_INPUT)
            ax.axvline(threshold, color=INK, ls="--", lw=1, label="umbral")
            ax.set_xscale("log")
            what = "falsas alarmas" if sym in config.NORMAL_SYMBOLS else "detectados"
            pct = 100 * np.mean(sym_error > threshold)
            ax.set_title(f"{sym} · n = {len(sym_error):,} · {pct:.0f} % {what}")
            if i % n_cols == 0:
                ax.set_ylabel("latidos")
            if i + n_cols >= len(order):
                ax.tick_params(labelbottom=True)
                ax.set_xlabel("error de reconstrucción (MSE, escala log)")
        for ax in axes.flat[len(order):]:
            ax.set_visible(False)
        axes.flat[0].legend(loc="upper right", frameon=False)
        fig.suptitle(f"Error por símbolo frente al umbral ({threshold:.4f})")
        fig.tight_layout()
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return path


def plot_gallery(
    sym: str,
    inputs: np.ndarray,
    outputs: np.ndarray,
    error: np.ndarray,
    record: np.ndarray,
    rows: list[tuple[str, np.ndarray]],
    threshold: float,
    n_examples: int,
    path: Path,
) -> Path:
    """Latidos no detectados y detectados con su reconstrucción."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(rows), n_examples, figsize=(2.3 * n_examples, 2.4 * len(rows)),
                                 sharex=True, sharey=True, squeeze=False)
        handles = None
        for r, (row_name, indices) in enumerate(rows):
            picks = pick_examples(indices, error, n_examples)
            for c in range(n_examples):
                ax = axes[r, c]
                if c >= len(picks):
                    if c == 0:
                        ax.text(0.5, 0.5, "ninguno", transform=ax.transAxes, ha="center",
                                va="center", color=MUTED)
                        ax.tick_params(labelleft=False, labelbottom=False)
                        ax.grid(False)
                    else:
                        ax.set_visible(False)
                    continue
                i = picks[c]
                ax.plot(T_MS, inputs[i], color=C_INPUT, lw=1.2, label="original (z-score)")
                ax.plot(T_MS, outputs[i], color=C_RECON, lw=1.2, label="reconstrucción")
                for edge in (-QRS_HALF, QRS_HALF):
                    ax.axvline(edge * 1000 / config.FS, color=MUTED, lw=0.6, ls=":")
                ax.set_title(f"reg. {record[i]} · {error[i] / threshold:.2f}× umbral",
                             fontsize=8.5)
                if r == len(rows) - 1:
                    ax.set_xlabel("ms desde el R")
                handles = handles or ax.get_legend_handles_labels()
            axes[r, 0].set_ylabel(f"{row_name}\n(n = {len(indices):,})")
        if handles:
            fig.legend(*handles, loc="upper right", ncol=2, frameon=False)
        aami = config.AAMI_MAP.get(sym, "?")
        fig.suptitle(f"{sym} (AAMI {aami}) · latidos a intervalos regulares del error · "
                     "punteado: zona del QRS (±50 ms)", x=0.02, ha="left", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)
    return path


def reported_threshold(run_id: str, percentile: float, results_dir: Path) -> float | None:
    """Umbral guardado en results/<run_id>__val.json, si existe."""
    path = Path(results_dir) / f"{run_id}__val.json"
    if not path.exists():
        return None
    threshold = json.loads(path.read_text(encoding="utf-8"))["threshold"]
    return float(threshold["value"]) if threshold["percentile"] == percentile else None


def analyze_run(
    run_dir: Path | str,
    split: str = "val",
    beats_path: Path | str | None = None,
    out_dir: Path | str | None = None,
    percentile: float = DEFAULT_PERCENTILE,
    n_examples: int = 6,
    results_dir: Path | str = RESULTS_DIR,
    verbose: bool = True,
) -> dict[str, Path]:
    """Corre el análisis de un split y devuelve las rutas de lo que escribió."""
    if split not in DEV_SPLITS:
        raise PermissionError(f"Split '{split}' no permitido: solo {DEV_SPLITS} (regla 4).")
    run_dir = Path(run_dir)
    beats_path = Path(beats_path) if beats_path is not None else PROCESSED_DIR / "beats.npz"
    out_dir = Path(out_dir) if out_dir is not None else run_dir / f"analisis_{split}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, run_config = load_run(run_dir)
    normalization = run_config["data"]["normalization"]

    # Umbral: percentil de los N de val (D-010)
    val = load_beats(beats_path, splits=("val",))
    val_inputs, val_outputs = reconstruct(model, val["X"], normalization)
    val_regions = region_errors(val_inputs, val_outputs)
    threshold = fit_threshold({"error": val_regions["total"], "label": val["label"]}, percentile)

    if split == "val":
        beats, inputs, outputs, regions = val, val_inputs, val_outputs, val_regions
    else:
        beats = load_beats(beats_path, splits=(split,))
        inputs, outputs = reconstruct(model, beats["X"], normalization)
        regions = region_errors(inputs, outputs)
    error = regions["total"]
    symbol = np.asarray(beats["symbol"]).astype(str)
    label = np.asarray(beats["label"]).astype(int)
    record = np.asarray(beats["record"])

    summary = summarize_by_symbol(symbol, label, error, threshold)
    by_record = missed_by_record(record, symbol, label, error, threshold)
    by_zone = region_table(symbol, error, threshold, regions)

    paths = {
        "resumen": out_dir / "resumen_por_simbolo.csv",
        "por_registro": out_dir / "no_detectados_por_registro.csv",
        "por_zona": out_dir / "error_por_zona.csv",
    }
    summary.to_csv(paths["resumen"], index=False, float_format="%.4f")
    by_record.to_csv(paths["por_registro"])
    by_zone.to_csv(paths["por_zona"], index=False, float_format="%.6f")
    paths["histograma"] = plot_error_histograms(symbol, error, threshold,
                                                out_dir / "histograma_error.png")

    for sym in symbol_order(symbol):
        mask = symbol == sym
        if sym in config.NORMAL_SYMBOLS:
            rows = [("no marcados", np.flatnonzero(mask & (error <= threshold))),
                    ("falsas alarmas", np.flatnonzero(mask & (error > threshold)))]
        else:
            rows = [("no detectados", np.flatnonzero(mask & (error <= threshold))),
                    ("detectados", np.flatnonzero(mask & (error > threshold)))]
        paths[f"galeria_{sym}"] = plot_gallery(
            sym, inputs, outputs, error, record, rows, threshold, n_examples,
            out_dir / f"galeria_{symbol_slug(sym)}.png",
        )

    if verbose:
        _report(run_dir.name, split, percentile, threshold, results_dir, summary, by_record,
                by_zone, out_dir)
    return paths


def _report(run_id, split, percentile, threshold, results_dir, summary, by_record, by_zone,
            out_dir) -> None:
    """Imprime el umbral, las tablas y la carpeta de salida."""
    print(f"{run_id} · split {split} · {int(summary['n'].sum()):,} latidos")
    print(f"Umbral: percentil {percentile:g} del error de los N de val = {threshold:.6f}")
    reported = reported_threshold(run_id, percentile, Path(results_dir))
    if reported is not None:
        same = bool(np.isclose(threshold, reported, rtol=1e-4))
        print(f"{'OK ' if same else 'DIF'} · umbral de results/{run_id}__val.json: {reported:.6f}")

    pd.set_option("display.width", 140)
    print("\nPor símbolo (marcados = error por encima del umbral; en N son falsas alarmas):")
    print(summary.round(3).to_string(index=False))
    print("\nAnómalos no detectados por registro:")
    print(by_record.to_string() if not by_record.empty else "ninguno")
    print("\nError mediano por zona de la ventana (P, QRS, ST-T y ventana completa):")
    print(by_zone.round(5).to_string(index=False))
    print(f"\nTablas y figuras en {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analiza los latidos que un run no detecta.")
    parser.add_argument("--run", required=True, help="carpeta runs/<run_id> con model.pt")
    parser.add_argument("--split", default="val", choices=DEV_SPLITS)
    parser.add_argument("--beats", default=None, help="beats.npz (por defecto data/processed/)")
    parser.add_argument("--out", default=None, help="carpeta de salida (por defecto en el run)")
    parser.add_argument("--percentile", type=float, default=DEFAULT_PERCENTILE,
                        help="percentil del error de los N de val que fija el umbral (D-010)")
    parser.add_argument("--examples", type=int, default=6, help="latidos por fila en las galerías")
    args = parser.parse_args()
    plt.switch_backend("Agg")
    analyze_run(args.run, args.split, args.beats, args.out, args.percentile, args.examples)


if __name__ == "__main__":
    main()
