"""Reuse a prepared mesh while the original model and its dimensions stay the same."""

from collections import OrderedDict
from threading import Lock

from .drs import OPEN_ANGLE, set_opening
from .mesh import MeshModel


def prepare_geometry(model, length, budget, angle):
    placed = model if angle == OPEN_ANGLE else set_opening(model, angle)
    reference = model.scaled_to(length).simplified(budget)
    scale = length / model.length
    prepared = reference

    if placed is not model:
        vertices = (placed.vertices - model.bounds.mean(axis=0)) * scale
        prepared = MeshModel(vertices, placed.faces, model.name, model._watertight).simplified(budget)
        prepared.reference_vertices = reference.vertices

    prepared.reference_area = model.projected_area * scale**2
    return prepared


class MeshCache:
    def __init__(self, max_entries=3, max_bytes=128 * 1024 * 1024):
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._source = None
        self._meshes = OrderedDict()
        self._lock = Lock()
        self.hits = 0
        self.misses = 0

    def clear(self):
        with self._lock:
            self._source = None
            self._meshes.clear()

    def prepare(self, source, length, face_budget, opening=OPEN_ANGLE):
        key = (float(length), int(face_budget), float(opening))
        with self._lock:
            # two files can have the same name and face count.
            if source is not self._source:
                self._source = source
                self._meshes.clear()

            if key in self._meshes:
                self.hits += 1
                self._meshes.move_to_end(key)
                return self._meshes[key]

            self.misses += 1
            prepared = prepare_geometry(source, length, face_budget, opening)
            size = self._mesh_bytes(prepared)

            if size <= self.max_bytes and self.max_entries > 0:
                self._meshes[key] = prepared
                
                while len(self._meshes) > self.max_entries or self._size() > self.max_bytes:
                    self._meshes.popitem(last=False)

            return prepared

    @staticmethod
    def _mesh_bytes(mesh):
        arrays = (mesh.vertices, mesh.faces, mesh.face_normals, mesh.face_areas, mesh.face_centroids, mesh.reference_vertices)
        return sum(a.nbytes for a in arrays if a is not None)

    def _size(self):
        return sum(self._mesh_bytes(mesh) for mesh in self._meshes.values())
