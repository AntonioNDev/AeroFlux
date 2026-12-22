from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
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
    duplicate_faces: int = 0
    crossings: int | None = None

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
    graph = coo_matrix((np.ones(len(rows), dtype=bool), (rows, cols)), shape=(len(faces), len(faces)))
    components = connected_components(graph, directed=False, return_labels=False)

    return components, np.count_nonzero(counts == 1), np.count_nonzero(counts > 2), inconsistent


def _pierces(source, target):
    """Strict edge crossings, excluding coplanar contact."""
    a, b, c = target.transpose(1, 0, 2)
    u, v = b - a, c - a
    normal = np.cross(u, v)
    hit = np.zeros(len(a), bool)

    for i in range(3):
        start = source[:, i] - a
        end = source[:, (i + 1) % 3] - a

        d0 = np.einsum("ij,ij->i", start, normal)
        d1 = np.einsum("ij,ij->i", end, normal)

        cuts = d0 * d1 < 0
        if not cuts.any():
            continue

        t = (d0[cuts] / (d0[cuts] - d1[cuts]))[:, None]
        point = start[cuts] + t * (end[cuts] - start[cuts])

        n = normal[cuts]
        area2 = (n * n).sum(axis=1)

        x = (np.cross(point, v[cuts]) * n).sum(axis=1)
        y = (np.cross(u[cuts], point) * n).sum(axis=1)
        tol = 1e-9 * area2
        hit[cuts] |= (x > tol) & (y > tol) & (x + y < area2 - tol)
    return hit


def _crossing_pairs(model):
    """Bound the broad phase on large or highly clustered meshes."""
    if len(model.faces) > 24000:
        return None
    
    tri = model.vertices[model.faces]
    low, high = tri.min(axis=1), tri.max(axis=1)
    centre = (low + high) * 0.5
    radius = np.linalg.norm(high - centre, axis=1)
    tree = cKDTree(centre)

    distance = radius + radius.max()
    sizes = tree.query_ball_point(centre, distance, return_length=True)

    if sizes.sum() > 600_000:
        return None
    
    i = np.repeat(np.arange(len(tri)), sizes)
    j = np.concatenate(tree.query_ball_point(centre, distance))
    keep = (i < j) & (low[i] <= high[j]).all(axis=1) & (low[j] <= high[i]).all(axis=1)
    i, j = i[keep], j[keep]
    separate = ~(model.faces[i, :, None] == model.faces[j, None, :]).any(axis=(1, 2))
    a, b = tri[i[separate]], tri[j[separate]]

    return int(np.count_nonzero(_pierces(a, b) | _pierces(b, a)))


def analyze_mesh(model: MeshModel) -> MeshDiagnostics:
    components, boundary, non_manifold, inconsistent = _topology_counts(model)
    duplicates = len(model.faces) - len(np.unique(np.sort(model.faces, axis=1), axis=0))
    crossings = _crossing_pairs(model)
    quality = model.analyze_quality()
    warnings = []

    if boundary:
        warnings.append(f"{boundary} boundary edges. Open surfaces may leak or lose the interior volume.")
    if non_manifold:
        warnings.append(f"{non_manifold} non-manifold edges. Solid occupancy can be ambiguous.")
    if inconsistent:
        warnings.append(f"{inconsistent} inconsistent winding edges. Reversed normals can corrupt pressure forces.")
    if duplicates:
        warnings.append(f"{duplicates} duplicate triangles. Forces on these faces will be counted more than once.")
    if crossings:
        warnings.append(f"{crossings} crossing triangle pairs. Intersecting surfaces can distort pressure and loads.")
    if quality["poor_quality_count"]:
        warnings.append(f"Poor quality on {quality['poor_quality_count']} triangles with minimum angles below 10 degrees.")

    return MeshDiagnostics(
        vertices=len(model.vertices), faces=len(model.faces), connected_components=components,
        boundary_edges=boundary, non_manifold_edges=non_manifold, inconsistent_edges=inconsistent,
        minimum_angle=quality["min_angle"], maximum_aspect_ratio=quality["max_aspect_ratio"],
        poor_quality_faces=quality["poor_quality_count"], warnings=warnings, duplicate_faces=duplicates, crossings=crossings,
    )


def _gap_widths(cells):
    """Count exact one-cell runs. Require neighbouring rays for refinement."""
    one = int(np.count_nonzero(cells[:-2] & ~cells[1:-1] & cells[2:]))

    # Gap starts and ends on each ray alternate, since the domain has
    # fluid margins. We match them in row-major order without full-grid indices.
    rays = np.moveaxis(cells, 0, -1)
    i, j, start = np.nonzero(rays[..., :-1] & ~rays[..., 1:])

    # The first rising edge and last falling edge on each ray are external.
    # Pair a falling edge with the NEXT rising edge on the same ray.
    ri, rj, end = np.nonzero(~rays[..., :-1] & rays[..., 1:])
    inner = (i[:-1] == ri[1:]) & (j[:-1] == rj[1:])
    widths = end[1:][inner] - start[:-1][inner]

    if not len(widths):
        return one, 0
    
    starts = start[:-1][inner]
    a, b = i[:-1][inner], j[:-1][inner]

    # The largest width in the narrowest supported triple avoids selecting a single outlier.
    sentinel = rays.shape[-1] + 1
    near = np.full(rays.shape, sentinel, dtype=np.int16)
    near[a, b, starts] = widths
    best = sentinel
    for axis in (0, 1):
        slab = np.moveaxis(near, axis, 0)
        triple = np.maximum(slab[:-2], slab[1:-1])
        np.maximum(triple, slab[2:], out=triple)
        best = min(best, int(triple.min(initial=sentinel)))

    return one, best if best != sentinel else 0


def grid_resolution(vertices, faces, field=None, *, solid=None, spacing=None):
    """Compare surface connectivity and occupied cells in the wind frame."""
    i, j = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    graph = coo_matrix((np.ones(len(i), bool), (i, j)), shape=(len(vertices),) * 2)
    count, groups = connected_components(graph, directed=False)

    low = np.full((count, 3), np.inf)
    high = -low

    np.minimum.at(low, groups, vertices)
    np.maximum.at(high, groups, vertices)
    used = np.unique(groups[faces[:, 0]])

    if field is not None:
        solid, spacing = field.solid, field.spacing

    widths = (high[used] - low[used]) / spacing

    _, bodies = label(solid)
    runs = [_gap_widths(np.moveaxis(solid, axis, 0)) for axis in range(3)]
    gaps = sum(n for n, _ in runs)

    detected = {f"gap_{d}_cells": w for d, (_, w) in zip("xyz", runs)}
    detected["gap_cells"] = min((w for w in detected.values() if w), default=0)
    thin = np.count_nonzero(widths.min(axis=1) < 2)

    return dict(thin_components=int(thin), merged_components=max(0, len(used) - bodies), narrow_gaps=int(gaps), **detected)


def quality_flags(summary):
    topology = ("boundary_edges", "non_manifold_edges", "inconsistent_edges", "duplicate_faces", "crossing_pairs")
    resolution = ("thin_components", "merged_components", "narrow_gaps", "gap_target_missed", "unresolved_faces")
    flow = ("iteration_limit_hit", "local_mach_exceeded", "negative_drag")
    flags = [key for key in topology + resolution + flow if summary.get(key)]

    if summary.get("crossings_checked") is False:
        flags.append("crossings_unchecked")
    return ", ".join(flags) or "none_detected"


def assessment(summary):
    """A qualitative use warning. No inferred error percentages."""
    if any(summary.get(k) for k in ("non_manifold_edges", "crossing_pairs", "duplicate_faces", "inconsistent_edges", "negative_drag")):
        return "Loads unreliable"
    
    if any(summary.get(k) for k in ("merged_components", "local_mach_exceeded", "iteration_limit_hit", "boundary_edges", "unresolved_faces")):
        return "Significant limitations"
    
    if quality_flags(summary) != "none_detected":
        return "Interpret with caution"
    
    return "Preliminary comparisons only"
