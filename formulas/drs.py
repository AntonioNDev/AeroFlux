"""Hinge geometry for the bundled two-element rear wing."""

from pathlib import Path
from itertools import product

import numpy as np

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


def prepare_geometry(model, length, budget, angle):
    placed = set_opening(model, angle)
    if model.flap_indices is None:
        return placed.scaled_to(length).simplified(budget)

    # Common origin, domain and reference area at every opening
    scale = length / model.length
    vertices = (placed.vertices - model.bounds.mean(axis=0)) * scale
    prepared = MeshModel(vertices, placed.faces, model.name, model._watertight).simplified(budget)
    projected = model.face_areas @ np.maximum(model.face_normals[:, 2], 0)
    prepared.drs_area = float(projected * scale**2)
    bounds = (model.bounds - model.bounds.mean(axis=0)) * scale
    bounds[:, [0, 2]] += np.array([[-0.01], [0.03]]) * scale
    prepared.drs_envelope = np.array(list(product(*bounds.T)))
    return prepared


def compare_loads(result, closed):
    values, baseline = result.summary, closed.summary
    for key in ("drag_n", "lift_n", "cd", "cl"):
        values[f"closed_{key}"] = baseline[key]
        values[f"delta_{key}"] = values[key] - baseline[key]

    angle = result.settings.drs_opening
    drag = values["delta_drag_n"]
    downforce = -values["delta_lift_n"]
    result.advice.insert(0, f"DRS {angle:g}° vs 0° · Δ drag {drag:+.2f} N · Δ downforce {downforce:+.2f} N")
