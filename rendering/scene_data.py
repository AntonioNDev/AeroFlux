"""Display-only geometry and colour preparation for the Matplotlib viewport.

The result keeps every solver triangle. A smaller mesh is used only to draw it.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from threading import Lock

import matplotlib
import numpy as np
from scipy.spatial import cKDTree

from formulas.mesh import MeshModel
from .scene_settings import DISPLAY_FACES, FIELDS, LIGHT, field_normalization


@dataclass(frozen=True)
class DisplayGeometry:
    mesh: MeshModel
    source_faces: np.ndarray
    reduced: bool


@dataclass(frozen=True)
class DisplayData:
    geometry: DisplayGeometry
    plain_colors: np.ndarray
    field_colors: dict
    normalizations: dict


def plain_colors(mesh: MeshModel) -> np.ndarray:
    shade = 0.70 + 0.30 * np.abs(mesh.face_normals @ LIGHT)
    rgb = np.clip(np.array([0.65, 0.72, 0.84])[None, :] * shade[:, None], 0, 1)

    return np.column_stack([rgb, np.ones(len(mesh.faces))])


def build_display_geometry(mesh: MeshModel, face_limit=DISPLAY_FACES) -> DisplayGeometry:
    if len(mesh.faces) <= face_limit:
        return DisplayGeometry(mesh, np.arange(len(mesh.faces)), False)
    try:
        display = mesh.simplified(face_limit)

    except (ImportError, ValueError, RuntimeError):
        # letting a display-only optimization invalidate the simulation.
        return DisplayGeometry(mesh, np.arange(len(mesh.faces)), False)

    # Simplification changes topology. Match display faces to nearby source faces
    # for colouring the exported numerical arrays stay entirely untouched.
    source_faces = cKDTree(mesh.face_centroids).query(display.face_centroids, workers=1)[1]
    return DisplayGeometry(display, np.asarray(source_faces, dtype=int), True)

def build_display_data(result, geometry: DisplayGeometry) -> DisplayData:
    mesh = geometry.mesh
    plain = plain_colors(mesh)

    colors = {}
    normalizations = {}
    
    for field, (_label, _unit, palette) in FIELDS.items():
        source = getattr(result, field)
        norm = field_normalization(source)
        colors[field] = matplotlib.colormaps[palette](norm(source[geometry.source_faces]))
        normalizations[field] = norm

    return DisplayData(geometry, plain, colors, normalizations)

class DisplayMeshCache:
    def __init__(self, max_entries=2, max_bytes=64 * 1024 * 1024):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._cached = OrderedDict()
        self._lock = Lock()

    def clear(self):
        with self._lock:
            self._cached.clear()

    def get(self, mesh: MeshModel) -> DisplayGeometry:
        key = id(mesh)

        with self._lock:
            saved = self._cached.get(key)
            if saved is not None and saved[0] is mesh:
                self._cached.move_to_end(key)
                return saved[1]

            geometry = build_display_geometry(mesh)
            size = sum(a.nbytes for a in (
                geometry.mesh.vertices, geometry.mesh.faces,
                geometry.mesh.face_normals, geometry.mesh.face_centroids,
                geometry.source_faces,
            ))

            if size <= self.max_bytes and self.max_entries > 0:
                self._cached[key] = (mesh, geometry, size)

                while len(self._cached) > self.max_entries or self._size() > self.max_bytes:
                    self._cached.popitem(last=False)
                    
            return geometry

    def _size(self):
        return sum(saved[2] for saved in self._cached.values())
