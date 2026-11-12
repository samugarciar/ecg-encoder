"""Pruebas del análisis de latidos no detectados (scripts/inspect_missed_beats.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ecg import config
from ecg.io import load_beats
from ecg.train import train_autoencoder
from scripts.inspect_missed_beats import (
    REGIONS,
    analyze_run,
    missed_by_record,
    pick_examples,
    region_errors,
    summarize_by_symbol,
    symbol_slug,
)
from scripts.make_mock_beats import save_mock_beats

SYMBOL = np.array(["N", "N", "N", "V", "V", "A"])
LABEL = (SYMBOL != "N").astype(int)
ERROR = np.array([0.1, 0.2, 0.9, 0.95, 0.3, 0.4])
RECORD = np.array([100, 100, 101, 101, 101, 102])
THRESHOLD = 0.5


def test_regions_cover_the_window_once() -> None:
    covered = np.concatenate([np.arange(start, stop) for start, stop in REGIONS.values()])
    assert sorted(covered.tolist()) == list(range(-config.WIN_PRE, config.WIN_POST))


def test_region_errors_isolate_each_zone() -> None:
    inputs = np.zeros((1, config.WIN_LEN), dtype=np.float32)
    outputs = inputs.copy()
    outputs[0, config.WIN_PRE - 5 : config.WIN_PRE + 5] = 2.0  # 10 muestras, todas en el QRS
    errors = region_errors(inputs, outputs)
    assert errors["P"][0] == 0 and errors["ST-T"][0] == 0
    qrs_len = REGIONS["QRS"][1] - REGIONS["QRS"][0]
    assert errors["QRS"][0] == pytest.approx(4.0 * 10 / qrs_len)
    assert errors["total"][0] == pytest.approx(4.0 * 10 / config.WIN_LEN)


def test_summary_counts_flagged_beats() -> None:
    summary = summarize_by_symbol(SYMBOL, LABEL, ERROR, THRESHOLD).set_index("simbolo")
    assert list(summary.index) == ["N", "V", "A"]  # N primero, luego por frecuencia
    assert summary.loc["N", "marcados"] == 1  # la falsa alarma de 0.9
    assert (summary.loc["V", "marcados"], summary.loc["V", "no_marcados"]) == (1, 1)
    assert summary.loc["A", "no_marcados"] == 1
    assert summary.loc["V", "no_marcados_sobre_umbral"] == pytest.approx(0.3 / THRESHOLD)


def test_missed_by_record_counts_only_missed_anomalies() -> None:
    table = missed_by_record(RECORD, SYMBOL, LABEL, ERROR, THRESHOLD)
    assert table.loc[101, "V"] == 1  # el V de 0.3; el de 0.95 sí se detecta
    assert table.loc[102, "A"] == 1
    assert table.loc["total", "total"] == 2


def test_pick_examples_spreads_over_the_error() -> None:
    error = np.array([5.0, 1.0, 3.0, 2.0, 4.0])
    assert pick_examples(np.arange(5), error, 3).tolist() == [1, 2, 0]  # errores 1, 3 y 5
    assert pick_examples(np.array([0, 1]), error, 6).tolist() == [1, 0]

def test_symbol_slug_avoids_case_collisions() -> None:
    slugs = [symbol_slug(s) for s in config.AAMI_MAP]
    assert len({s.lower() for s in slugs}) == len(slugs)


def test_analyze_run_end_to_end(tmp_path: Path) -> None:
    beats_path, _ = save_mock_beats(target_dir=tmp_path, filename_prefix="beats", n_beats=300,
                                    seed=1)
    run_config = {
        "name": "analisis",
        "seed": 0,
        "device": "cpu",
        "data": {"exclude_noisy": True, "normalization": "zscore"},
        "model": {"input_length": 256, "channels": [4, 8], "kernel_size": 5, "latent_dim": 4},
        "training": {"batch_size": 64, "learning_rate": 0.001, "max_epochs": 2, "patience": 1,
                     "min_delta": 0.0},
    }
    run_dir = train_autoencoder(run_config, "test", beats_path, tmp_path / "runs", verbose=False)
    paths = analyze_run(run_dir, "val", beats_path, n_examples=3, results_dir=tmp_path,
                        verbose=False)
    for path in paths.values():
        assert path.exists(), path

    val = load_beats(beats_path, splits=("val",))
    summary = pd.read_csv(paths["resumen"], keep_default_na=False)
    assert summary["n"].sum() == len(val["X"])
    assert set(summary["simbolo"]) == set(val["symbol"].astype(str))
    assert (summary["marcados"] + summary["no_marcados"] == summary["n"]).all()


def test_analyze_run_blocks_test(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        analyze_run(tmp_path, "test")
