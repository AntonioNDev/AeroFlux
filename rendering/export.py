import json
import numpy as np
import csv

from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from scipy.io import savemat
from formulas.pipeline import TestResult, validate_result
from formulas.provenance import result_provenance

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "output"
_output_lock = Lock()

def write_run(result: TestResult, root: Path = OUTPUT_DIR, *, checkpoint=None) -> Path:
    validate_result(result)
    if result.closed_result is not None:
        validate_result(result.closed_result)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)

    base = f"{Path(result.model.name).name}_{stamp}"
    with TemporaryDirectory(dir=root) as work:
        pending = Path(work) / "run"
        pending.mkdir()
        write_mat(result, pending / "run.mat")
        write_json(result, pending / "summary.json")

        if result.closed_result is not None:
            write_mat(result.closed_result, pending / "closed.mat")
            write_json(result.closed_result, pending / "closed.json")

        if checkpoint is not None:
            checkpoint()

        with _output_lock:
            folder = root / base
            attempt = 2

            while folder.exists():
                folder = root / f"{base}_{attempt:02d}"
                attempt += 1

            pending.rename(folder)
            return folder


def export_file(result: TestResult, path) -> None:
    path = Path(path)
    writers = {".csv": write_csv, ".json": write_json, ".mat": write_mat}

    if path.suffix.lower() not in writers:
        raise ValueError(f"Cannot export {path.suffix!r}")
    
    validate_result(result)
    with TemporaryDirectory(dir=path.parent) as folder:
        pending = Path(folder) / path.name
        writers[path.suffix.lower()](result, pending)
        pending.replace(path)


def write_mat(result: TestResult, path) -> None:
    model = result.model
    counts = {key: value for key, value in result.mesh_counts.items() if value is not None}
    
    savemat(path, {
        "vertices": model.vertices,
        "faces": (model.faces + 1).astype(float),
        "pressure": result.pressure.reshape(-1, 1),
        "cp": result.cp.reshape(-1, 1),
        "sample_speed_mps": (result.sample_speed_mps.reshape(-1, 1) if result.sample_speed_mps is not None else np.empty((0, 1))),
        "shear_pa": result.shear_pa if result.shear_pa is not None else np.empty((0, 3)),
        "wall_temperature": result.wall_temperature.reshape(-1, 1),
        "streamlines": result.streamlines,
        "wake": result.wake if result.wake is not None else {},
        "streamline_times_s": result.streamline_times_s if result.streamline_times_s is not None else np.empty((0, 0)),
        "summary": {**result.summary, "model": model.name},
        "settings": result.settings.as_dict(),
        "provenance": result_provenance(result),
        "mesh_counts": counts,
    }, long_field_names=True, appendmat=False)


def _json_scalar(value):
    if isinstance(value, np.integer):
        return int(value)
    
    if isinstance(value, np.floating):
        return float(value)
    
    if isinstance(value, np.bool_):
        return bool(value)
    
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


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

    data = json.dumps(body, indent=2, allow_nan=False, default=_json_scalar)
    Path(path).write_text(data, encoding="utf-8")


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

    metadata = {**result_provenance(result), **result.mesh_counts, **result.settings.as_dict()}

    for key in ("reference_area_m2", "unresolved_faces", "peak_mach", "max_cell_imbalance", "flux_mismatch", "grid_nx", "grid_ny", "grid_nz", "initial_one_cell", "narrow_gaps", "gap_target_missed"):
        if key in result.summary:
            metadata[key] = result.summary[key]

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

    if result.sample_speed_mps is not None:
        table = np.column_stack((table, result.sample_speed_mps))
        header.append("sample_speed_mps")

    if result.shear_pa is not None:
        table = np.column_stack((table, result.shear_pa))
        header.extend(["shear_x_pa", "shear_y_pa", "shear_z_pa"])

    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header + list(metadata))

        for row in table: 
            writer.writerow([f"{value:.6g}" for value in row] + list(metadata.values()))
