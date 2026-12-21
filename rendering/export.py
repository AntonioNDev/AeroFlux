import json
from datetime import datetime
from pathlib import Path

import numpy as np
import csv
from scipy.io import savemat

from formulas.pipeline import TestResult
from formulas.provenance import result_provenance

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"


def write_run(result: TestResult, root: Path = OUTPUT_DIR) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(root)
    base = f"{result.model.name}_{stamp}"
    folder = root / base
    attempt = 2
    while True:
        try:
            folder.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            folder = root / f"{base}_{attempt:02d}"
            attempt += 1
    write_mat(result, folder / "run.mat")
    write_json(result, folder / "summary.json")
    if result.closed_result is not None:
        write_mat(result.closed_result, folder / "closed.mat")
        write_json(result.closed_result, folder / "closed.json")
    return folder


def export_file(result: TestResult, path) -> None:
    path = Path(path)
    writers = {".csv": write_csv, ".json": write_json, ".mat": write_mat}
    if path.suffix.lower() not in writers:
        raise ValueError(f"Cannot export {path.suffix!r}")
    writers[path.suffix.lower()](result, path)


def write_mat(result: TestResult, path) -> None:
    model = result.model
    counts = {key: value for key, value in result.mesh_counts.items() if value is not None}
    
    savemat(path, {
        "vertices": model.vertices,
        "faces": (model.faces + 1).astype(float),
        "pressure": result.pressure.reshape(-1, 1),
        "cp": result.cp.reshape(-1, 1),
        "shear_pa": result.shear_pa if result.shear_pa is not None else np.empty((0, 3)),
        "wall_temperature": result.wall_temperature.reshape(-1, 1),
        "streamlines": result.streamlines,
        "wake": result.wake if result.wake is not None else {},
        "streamline_times_s": result.streamline_times_s if result.streamline_times_s is not None else np.empty((0, 0)),
        "summary": {**result.summary, "model": model.name},
        "settings": result.settings.as_dict(),
        "provenance": result_provenance(result),
        "mesh_counts": counts,
    })


def write_json(result: TestResult, path) -> None:
    body = {
        "model": result.model.name,
        "solver": result.solver,
        "provenance": result_provenance(result),
        "mesh_counts": result.mesh_counts,
        "settings": result.settings.as_dict(),
        "summary": result.summary,
        "advice": result.advice,
    }

    Path(path).write_text(json.dumps(body, indent=2))


def write_csv(result: TestResult, path) -> None:
    m = result.model

    table = np.column_stack([
        np.arange(len(m.faces)),
        m.face_centroids,
        m.face_areas,
        result.pressure,
        result.cp,
        result.wall_temperature,
    ])

    metadata = {**result_provenance(result), **result.mesh_counts}

    header = [
        "face",
        "x",
        "y",
        "z",
        "area_m2",
        "pressure_pa",
        "cp",
        "wall_temperature_k",
    ]

    if result.shear_pa is not None:
        table = np.column_stack((table, result.shear_pa))
        header.extend(["shear_x_pa", "shear_y_pa", "shear_z_pa"])

    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)

        writer.writerow(header + list(metadata))

        for row in table: 
            writer.writerow([f"{value:.6g}" for value in row] + list(metadata.values()))