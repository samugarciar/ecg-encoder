"""Recorta un minuto de un registro de validación de MIT-BIH como ECG de ejemplo de la web.

Uso: python -m scripts.make_example_ecg [--record 223] [--minute 29]
Escribe en web/samples/ el CSV de la señal y sus anotaciones con el mismo formato de MIT-BIH,
con las muestras y los tiempos contados desde el inicio del fragmento.

Solo acepta registros de validación (config.DS1_VAL): el modelo no entrenó con esos pacientes y
nunca se publica un registro de test (regla 4). MIT-BIH se distribuye con licencia ODC-By, que
permite publicarlo citando la fuente. Por defecto, el minuto 29 del 223: tiene latidos N, V y
supraventriculares, no tiene tramos ruidosos, y la sensibilidad del modelo en él (0,76) es la
más cercana a la de todo val (0,77) entre los minutos con esos tres tipos.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ecg import config
from ecg.paths import RAW_DIR, REPO_ROOT

SAMPLES_DIR: Path = REPO_ROOT / "web" / "samples"


def _timestamp(sample: int) -> str:
    """Tiempo en el formato de las anotaciones de MIT-BIH: m:ss.mmm."""
    seconds = sample / config.FS
    return f"{int(seconds // 60)}:{seconds % 60:06.3f}"


def example_name(record: int, minute: int) -> str:
    return f"mitbih_{record}_min{minute:02d}"


def cut_example(
    record: int, minute: int, out_dir: Path | str = SAMPLES_DIR, raw_dir: Path | str = RAW_DIR
) -> tuple[Path, Path]:
    """Escribe el minuto `minute` del registro `record` y sus anotaciones en `out_dir`."""
    if record not in config.DS1_VAL:
        raise PermissionError(f"Solo se publican registros de validación {config.DS1_VAL}")
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start, stop = minute * 60 * config.FS, (minute + 1) * 60 * config.FS
    name = example_name(record, minute)

    lines = (raw_dir / f"{record}.csv").read_text(encoding="utf-8").splitlines()
    header, rows = lines[0], lines[1 + start:1 + stop]
    if len(rows) != stop - start:
        raise ValueError(f"El registro {record} no tiene el minuto {minute} completo")
    body = []
    for i, row in enumerate(rows):
        _, rest = row.split(",", 1)
        body.append(f"{i},{rest}")
    csv_path = out_dir / f"{name}.csv"
    csv_path.write_text("\n".join([header, *body]) + "\n", encoding="utf-8")

    ann_lines = (raw_dir / f"{record}annotations.txt").read_text(encoding="utf-8").splitlines()
    out_lines = [ann_lines[0]]
    for line in ann_lines[1:]:
        fixed, tab, aux = line.partition("\t")
        _, sample, symbol, sub, chan, num = fixed.split()
        sample = int(sample)
        if start <= sample < stop:
            s = sample - start
            fields = f"{_timestamp(s):>12}{s:>9}{symbol:>6}{sub:>5}{chan:>5}{num:>5}"
            out_lines.append(fields + (tab + aux if tab else ""))
    ann_path = out_dir / f"{name}_annotations.txt"
    ann_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return csv_path, ann_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Recorta un minuto de val para la web.")
    parser.add_argument("--record", type=int, default=223)
    parser.add_argument("--minute", type=int, default=29)
    args = parser.parse_args()
    csv_path, ann_path = cut_example(args.record, args.minute)
    n = len(ann_path.read_text(encoding="utf-8").splitlines()) - 1
    print(f"{csv_path} · {ann_path.name}: {n} anotaciones")


if __name__ == "__main__":
    main()
