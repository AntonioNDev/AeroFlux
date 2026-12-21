"""Finite-span potential jumps and a span-averaged trailing-edge condition."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def wing_elements(vertices, faces):
    length, span, height = np.ptp(vertices, axis=0)
    if span < length or height > 0.55 * length or not length:
        return []

    row, col = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    edges = coo_matrix((np.ones(len(row), bool), (row, col)), shape=(len(vertices),) * 2)
    count, labels = connected_components(edges, directed=False)
    if count > 4:
        return []

    groups = []
    for index in range(count):
        group = faces[labels[faces[:, 0]] == index]
        if len(group) < 40:
            return []
        tri = vertices[group]
        if not all(_sharp_section(tri, f) for f in (0.28, 0.51, 0.72)):
            return []
        groups.append(group)
    return sorted(groups, key=lambda group: vertices[group, 0].mean())


def _sharp_section(tri, fraction):
    y = tri[:, :, 1]
    side = y > y.min() + fraction * np.ptp(y)
    i, j = np.where(side != np.roll(side, -1, axis=1))
    if len(i) < 12:
        return False

    p, q = tri[i, j], tri[i, (j + 1) % 3]
    w = (y.min() + fraction * np.ptp(y) - p[:, 1]) / (q[:, 1] - p[:, 1])
    x, _, z = (p + w[:, None] * (q - p)).T
    chord = np.ptp(x)
    if chord <= 0:
        return False
    x = (x - x.min()) / chord
    z = (z - z[x.argmin()] - x * (z[x.argmax()] - z[x.argmin()])) / chord
    tail = z[x > 0.95]
    return 0.035 < np.ptp(z) < 0.26 and len(tail) >= 3 and np.ptp(tail) < 0.38 * np.ptp(z)


@dataclass
class WakeSheet:
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    slope: np.ndarray
    weight: np.ndarray

    def jump(self, shape, h):
        """Unit potential jump on a wind-aligned, stepped wake sheet."""
        nx, ny, nz = shape
        span = np.zeros((nx, ny + 1, nz), dtype=np.float32)
        height = np.zeros((nx, ny, nz + 1), dtype=np.float32)
        for i, (x, y, z, strength) in enumerate(zip(self.x, self.y, self.z, self.weight)):
            height[x:, y, z] = -strength / h[2]
            if i and z != self.z[i - 1]:
                start = max(x, self.x[i - 1])
                lo, hi = sorted((z, self.z[i - 1]))
                average = (strength + self.weight[i - 1]) * 0.5
                span[start:, y, lo:hi] = np.sign(z - self.z[i - 1]) * average / h[1]
        return span, height

    def residual(self, velocity):
        u, _, w = velocity
        x, y, z = self.x + 1, self.y, self.z
        axial = (u[x, y, z - 1] + u[x, y, z]) * 0.5
        vertical = (w[x - 1, y, z] + w[x, y, z]) * 0.5
        return np.average(vertical - self.slope * axial, weights=self.weight)


def trailing_edge(solid, spacing):
    y = np.flatnonzero(solid.any(axis=(0, 2)))
    if len(y) < 6 or np.any(np.diff(y) != 1):
        return None

    occupied = solid[:, y].any(axis=2)
    end = len(occupied) - occupied[::-1].argmax(axis=0)
    chord = end - occupied.argmax(axis=0)
    if np.median(chord) < 8:
        return None

    def middle(x):
        col = solid[x, y]
        return (col.argmax(axis=1) + col.shape[1] - col[:, ::-1].argmax(axis=1)) * 0.5

    z = middle(end - 1)
    dx = np.maximum(2, np.rint(0.18 * chord).astype(int))
    slope = (z - middle(end - 1 - dx)) * spacing[2] / (dx * spacing[0])
    eta = 2 * (np.arange(len(y)) + 0.5) / len(y) - 1
    return WakeSheet(end, y, z.round().astype(int), slope, np.sqrt(1 - eta**2))
