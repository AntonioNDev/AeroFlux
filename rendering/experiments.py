"""Small, portable comparisons of two AeroFlux JSON summaries."""
import csv
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

METRICS = {
    "drag_n": "Drag (N)", "lift_n": "Lift (N)", "downforce_n": "Downforce (N)",
    "side_force_n": "Side force (N)", "cd": "Cd", "cl": "Cl", "cy": "Cy",
    "efficiency": "|L/D|", "reference_area_m2": "Reference area (m²)",
    "max_pressure_pa": "Peak pressure (Pa)", "max_temp_k": "Max wall estimate (K)",
    "peak_sample_speed_mps": "Peak sample (m/s)",
    "peak_mach": "Peak Mach", "narrow_gaps": "One-cell crossings",
}

def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)

def load_snapshot(path):
    path = Path(path)
    if path.stat().st_size > 2 * 1024**2:
        raise ValueError("Select a summary JSON smaller than 2 MiB.")
    
    body = json.loads(path.read_text(encoding="utf-8"))
    parts = ("settings", "summary", "provenance", "mesh_counts")
    if not isinstance(body, dict) or any(not isinstance(body.get(k), dict) for k in parts):
        raise ValueError("Choose a saved AeroFlux run summary or snapshot.")
    
    s = body["summary"]
    for key in ("drag_n", "lift_n", "cl", "cd", "reference_area_m2"):
        if not _finite(s.get(key)):
            raise ValueError(f"Missing or invalid {key} in {path.name}.")
        
    for section in parts:
        for v in body[section].values():
            if not (v is None or isinstance(v, (bool, str)) or _finite(v)):
                raise ValueError(f"Invalid {section} in {path.name}.")
            
    name = path.stem if path.stem not in ("summary", "closed") else f"{path.parent.name}/{path.stem}"
    return {"name": name, "model": str(body.get("model", "")), **{k: body[k] for k in parts}}


def _metrics(snapshot):
    values = snapshot["summary"].copy()
    values["downforce_n"] = -values["lift_n"]

    if values["cd"] > 1e-5 and values["drag_n"] > 0:
        values["efficiency"] = abs(values["lift_n"] / values["drag_n"])

    return values


def compare(first, second):
    a, b = load_snapshot(first), load_snapshot(second)
    left, right = _metrics(a), _metrics(b)
    warnings = []

    for key, label in (("geometry_id", "Source geometry"), ("solver", "Solver"), ("version", "Application version"), ("area_basis", "Area basis")):
        x, y = a["provenance"].get(key), b["provenance"].get(key)

        if not x or not y or "unknown" in (x, y):
            warnings.append(f"{label} cannot be verified.")
        elif x != y:
            warnings.append(f"{label} differs.")

    if any(snap["provenance"].get("validation_status") != "unvalidated_preview" for snap in (a, b)):
        warnings.append("Check data origin. At least one case uses supplied or external loads.")

    if a["settings"].get("viscous") != b["settings"].get("viscous"):
        warnings.append("Flow methods differ.")

    if not math.isclose(left["reference_area_m2"], right["reference_area_m2"], rel_tol=1e-8):
        warnings.append("Reference areas differ. Interpret coefficients carefully.")

    if a["mesh_counts"].get("actual_faces") != b["mesh_counts"].get("actual_faces"):
        warnings.append("Prepared face counts differ.")

    grid = [f"grid_n{d}" for d in "xyz"] + [f"grid_d{d}_m" for d in "xyz"]
    if any(k not in left or k not in right for k in grid):
        warnings.append("Matching flow grids cannot be verified.")

    elif any(left[k] != right[k] for k in grid):
        warnings.append("Flow grid dimensions or spacing differ. Check resolution sensitivity.")

    for snap in (a, b):
        flags = snap["provenance"].get("quality_flags", "unknown")
        if flags != "none_detected":
            warnings.append(f"{snap['name']} · {flags}")

    rows = []
    for key, label in METRICS.items():
        x, y = left.get(key), right.get(key)
        if not (_finite(x) and _finite(y)):
            continue

        delta = y - x
        threshold = 1e-3 if key.endswith("_n") else 1e-6
        percent = 100 * delta / abs(x) if abs(x) > threshold else None

        if not _finite(delta) or (percent is not None and not _finite(percent)):
            raise ValueError("Metric difference exceeds the supported numeric range.")
        
        rows.append(dict(metric=label, baseline=x, selected=y, delta=delta, percent=percent))

    return {"baseline": a, "selected": b, "warnings": warnings, "metrics": rows}


def export_comparison(report, path):
    path = Path(path)
    with TemporaryDirectory(dir=path.parent) as root:
        staged = Path(root) / path.name
        if path.suffix.lower() == ".json":
            staged.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

        elif path.suffix.lower() == ".csv":
            with staged.open("w", newline="", encoding="utf-8") as out:
                writer = csv.writer(out)
                writer.writerow(["metric", "baseline", "selected", "delta", "percent", "baseline_name", "selected_name", "warnings"])
                names = [report[k]["name"] for k in ("baseline", "selected")]

                for r in report["metrics"]:
                    writer.writerow([r[k] for k in ("metric", "baseline", "selected", "delta", "percent")] + [f"Run {name}" for name in names] + ["Checks · " + " ".join(report["warnings"])])
        
        else:
            raise ValueError("Choose CSV or JSON for the comparison.")
        
        staged.replace(path)
