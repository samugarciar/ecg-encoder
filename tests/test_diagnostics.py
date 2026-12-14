"""Pruebas de los diagnósticos de sobreajuste (src/ecg/evaluate/diagnostics.py)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ecg.evaluate.diagnostics import (
    cached_checkpoint_curve,
    checkpoint_curve,
    list_checkpoints,
    normal_error_ratio,
    per_record_auc,
    separation_ratio,
)
from ecg.train import train_autoencoder
from scripts.make_mock_beats import save_mock_beats


def _scores(error, label, noisy=None, record=None) -> dict[str, np.ndarray]:
    n = len(error)
    return {
        "error": np.asarray(error, dtype=np.float32),
        "label": np.asarray(label, dtype=np.int8),
        "mlii_noisy": np.asarray(noisy if noisy is not None else [False] * n),
        "record": np.asarray(record if record is not None else [100] * n, dtype=np.int16),
    }


def test_separation_uses_clean_normals_only() -> None:
    # normales limpios: 1 y 3 (mediana 2); el normal ruidoso (100) no cuenta; anómalos: 10 y 30
    scores = _scores([1, 3, 100, 10, 30], [0, 0, 0, 1, 1], noisy=[False, False, True, False, False])
    assert separation_ratio(scores) == pytest.approx(20 / 2)


def test_separation_undefined_without_anomalies() -> None:
    assert separation_ratio(_scores([1, 2], [0, 0])) is None


def test_normal_error_ratio() -> None:
    train = _scores([1, 1, 50], [0, 0, 1])
    val = _scores([3, 3, 9], [0, 0, 1])
    assert normal_error_ratio(train, val) == pytest.approx(3.0)


def test_per_record_auc_marks_single_class_records() -> None:
    scores = _scores([1, 2, 5, 1, 2], [0, 0, 1, 0, 0], record=[100, 100, 100, 101, 101])
    out = per_record_auc(scores)
    assert out[100] == {"auc_roc": 1.0, "normal": 2, "anomalous": 1}
    assert out[101]["auc_roc"] is None


def test_list_checkpoints_ignores_other_files(tmp_path: Path) -> None:
    folder = tmp_path / "checkpoints"
    folder.mkdir()
    for name in ("epoch_020.pt", "epoch_010.pt", "notas.txt", "epoch_x.pt"):
        (folder / name).write_bytes(b"")
    assert [epoch for epoch, _ in list_checkpoints(tmp_path)] == [10, 20]


def test_checkpoint_curve_on_small_run(tmp_path: Path) -> None:
    beats_path, _ = save_mock_beats(
        target_dir=tmp_path, filename_prefix="beats", n_beats=300, seed=1
    )
    config = {
        "name": "diag", "seed": 0, "device": "cpu",
        "data": {"exclude_noisy": True, "normalization": "zscore"},
        "model": {"input_length": 256, "channels": [4, 8], "kernel_size": 5, "latent_dim": 4},
        "training": {"batch_size": 64, "learning_rate": 0.001, "max_epochs": 4, "patience": 99,
                     "min_delta": 0.0, "checkpoint_every": 2},
    }
    run_dir = train_autoencoder(config, "test", beats_path, tmp_path / "runs", verbose=False)
    rows = checkpoint_curve(run_dir, beats_path)
    assert cached_checkpoint_curve(run_dir, beats_path) == rows  # la primera vez la calcula
    assert (run_dir / "checkpoint_curve.json").exists()
    assert cached_checkpoint_curve(run_dir) == rows  # la segunda la lee, sin tocar C1

    epochs = sorted({r["epoch"] for r in rows})
    assert {2, 4} <= set(epochs)
    assert sum(r["is_best"] for r in rows) == 2  # la mejor época, en train y en val
    assert {r["split"] for r in rows} == {"train", "val"}
    for r in rows:
        assert r["auc_roc"] is None or 0.0 <= r["auc_roc"] <= 1.0
        assert r["normal_median"] > 0


def test_checkpoint_curve_blocks_test(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        checkpoint_curve(tmp_path, splits=("train", "test"))
