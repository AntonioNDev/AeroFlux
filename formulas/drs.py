"""Hinge geometry for the bundled two-element rear wing."""

from pathlib import Path

import numpy as np

from .diagnostics import quality_flags
from .mesh import MeshModel

DRS_FILE = Path(__file__).resolve().parents[1] / "assets/meshes/STL/formula_drs.stl"
OPEN_ANGLE = 12.0


def identify_flap(model):
    groups = model.connected_components()
    if len(groups) != 2:
        raise ValueError("DRS requires the original two-element mesh.")

    flap = max(groups, key=lambda group: model.face_centroids[group, 0].mean())
    indices = np.unique(model.faces[flap])
    model.flap_indices = indices

    return model


def set_opening(model, angle):
    if model.flap_indices is None:
        if angle != OPEN_ANGLE:
            raise ValueError("Only the bundled DRS wing has a defined hinge.")
        return model

    if angle == OPEN_ANGLE:
        return model

    vertices = model.vertices.copy()
    flap = model.flap_indices
    points = vertices[flap][:, [0, 2]]
    pivot = 0.75 * points[points[:, 0].argmax()] + 0.25 * points[points[:, 0].argmin()]
    theta = np.deg2rad(OPEN_ANGLE - angle)
    c, s = np.cos(theta), np.sin(theta)
    vertices[np.ix_(flap, [0, 2])] = (points - pivot) @ np.array([[c, s], [-s, c]]) + pivot

    return MeshModel(vertices, model.faces, model.name, model._watertight)


def compare_loads(result, closed):
    values, baseline = result.summary, closed.summary
    
    for key in ("drag_n", "lift_n", "cd", "cl"):
        values[f"closed_{key}"] = baseline[key]
        values[f"delta_{key}"] = values[key] - baseline[key]

    angle = result.settings.drs_opening
    drag = values["delta_drag_n"]
    downforce = -values["delta_lift_n"]
    flags = quality_flags(baseline)

    if flags != "none_detected":
        warnings = flags.replace("narrow_gaps", "one-cell passages").replace("_", " ")
        result.advice.insert(0, f"Closed DRS warnings · {warnings}. Treat load differences as provisional.")

    if "initial_one_cell" in baseline:
        width = baseline["gap_cells"]
        detail = f" Slot estimate {width} cells, target {baseline['target_gap_cells']}." if width else ""
        result.advice.insert(0, f"Closed pose · one-cell crossings {baseline['initial_one_cell']} → " f"{baseline['narrow_gaps']}." + detail)

    result.advice.insert(0, f"DRS {angle:g}° vs 0° · Δ drag {drag:+.2f} N · Δ downforce {downforce:+.2f} N")
