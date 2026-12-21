from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from formulas.mesh import MeshModel


@dataclass
class MeshDiagnostics:
    vertices: int
    faces: int
    connected_components: int
    boundary_edges: int
    non_manifold_edges: int
    inconsistent_edges: int
    minimum_angle: float
    maximum_aspect_ratio: float
    poor_quality_faces: int
    warnings: list[str]


def _topology_counts(model):
    """Group directed edges once for all four import diagnostics."""
    faces = model.faces
    a = faces.ravel()
    b = faces[:, [1, 2, 0]].ravel()
    keys = np.minimum(a, b) * np.int64(len(model.vertices)) + np.maximum(a, b)
    order = keys.argsort()
    sorted_keys = keys[order]
    shared = sorted_keys[1:] == sorted_keys[:-1]
    starts = np.r_[0, np.flatnonzero(~shared) + 1]
    counts = np.diff(np.r_[starts, len(order)])
    pairs = starts[counts == 2]
    forward = (a < b)[order]
    inconsistent = np.count_nonzero(forward[pairs] == forward[pairs + 1])
    # A chain joins every face incident to a non-manifold edge as well.
    owners = order // 3
    rows, cols = owners[:-1][shared], owners[1:][shared]
    graph = coo_matrix((np.ones(len(rows), dtype=bool), (rows, cols)),
                       shape=(len(faces), len(faces)))
    components = connected_components(graph, directed=False, return_labels=False)

    return components, np.count_nonzero(counts == 1), np.count_nonzero(counts > 2), inconsistent


def analyze_mesh(model: MeshModel) -> MeshDiagnostics:
    """
    Generates a diagnostic report for the imported 3D Mesh.

    Return:
        warnings: list of warnings
    """

    components, boundary, non_manifold, inconsistent = _topology_counts(model)
    quality = model.analyze_quality()
    warnings = []
    if boundary:
        warnings.append(f"Mesh contains {boundary} boundary edges.")
    if non_manifold:
        warnings.append(f"Mesh contains {non_manifold} non-manifold edges.")
    if inconsistent:
        warnings.append(f"Mesh contains {inconsistent} inconsistent winding edges.")

    if quality["poor_quality_count"] > 0:
        warnings.append(
            f"Mesh contains {quality['poor_quality_count']} "
            "triangles with minimum angles below 10 degrees."
        )

    return MeshDiagnostics(
        vertices=len(model.vertices),
        faces=len(model.faces),
        connected_components=components,
        boundary_edges=boundary,
        non_manifold_edges=non_manifold,
        inconsistent_edges=inconsistent,
        minimum_angle=quality["min_angle"],
        maximum_aspect_ratio=quality["max_aspect_ratio"],
        poor_quality_faces=quality["poor_quality_count"],
        warnings=warnings,
    )
