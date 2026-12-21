"""Reuse a prepared mesh while the original model and its dimensions stay the same."""

from collections import OrderedDict
from threading import Lock

from .drs import OPEN_ANGLE, prepare_geometry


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
            size = sum(array.nbytes for array in (
                prepared.vertices, prepared.faces, prepared.face_normals,
                prepared.face_areas, prepared.face_centroids,
            ))

            if size <= self.max_bytes and self.max_entries > 0:
                self._meshes[key] = prepared
                while len(self._meshes) > self.max_entries or self._size() > self.max_bytes:
                    self._meshes.popitem(last=False)

            return prepared

    def _size(self):
        return sum(
            array.nbytes
            for mesh in self._meshes.values()
            for array in (mesh.vertices, mesh.faces, mesh.face_normals, mesh.face_areas, mesh.face_centroids)
        )
