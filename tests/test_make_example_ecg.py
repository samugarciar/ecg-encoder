"""Pruebas del recorte del ECG de ejemplo de la web (scripts/make_example_ecg.py)."""

from __future__ import annotations

from pathlib import Path

import pytest

from ecg import config
from scripts.make_example_ecg import cut_example


def _fake_raw(raw: Path, record: int, minutes: int) -> None:
    n = minutes * 60 * config.FS
    rows = ["'sample #','MLII','V1'"] + [f"{i},{1000 + i % 7},{990}" for i in range(n)]
    (raw / f"{record}.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    header = "      Time   Sample #  Type  Sub Chan  Num\tAux"
    ann = [header,
           "    0:00.100       36     N    0    0    0",
           "    1:00.500    21780     +    0    0    0\t(B",
           "    1:00.800    21888     V    0    0    0",
           "    2:00.100    43236     N    0    0    0"]
    (raw / f"{record}annotations.txt").write_text("\n".join(ann) + "\n", encoding="utf-8")


def test_cut_rebases_samples_and_keeps_aux(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    _fake_raw(raw, 223, minutes=3)
    csv_path, ann_path = cut_example(223, 1, out_dir=tmp_path / "out", raw_dir=raw)

    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "'sample #','MLII','V1'"
    assert len(lines) == 1 + 60 * config.FS
    assert lines[1] == f"0,{1000 + (60 * config.FS) % 7},990"  # primera muestra del minuto 1

    ann = ann_path.read_text(encoding="utf-8").splitlines()[1:]
    assert [line.split()[1:3] for line in ann] == [["180", "+"], ["288", "V"]]
    assert ann[0].endswith("\t(B")
    assert ann[1].split()[0] == "0:00.800"


def test_only_validation_records(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        cut_example(config.DS2_TEST[0], 0, out_dir=tmp_path, raw_dir=tmp_path)
