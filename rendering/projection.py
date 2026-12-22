"""Batch projection for fixed triangle meshes and equal-length flow paths."""

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgba
from mpl_toolkits.mplot3d import proj3d


def _project(points, matrix):
    flat = points.reshape(-1, 3)
    return np.column_stack(proj3d.proj_transform(*flat.T, matrix)).reshape(points.shape)


class MeshCollection(PolyCollection):
    """Project shared vertices once and depth-sort whole arrays in NumPy."""

    def __init__(self, mesh):
        # Shared triangle transforms
        super().__init__(
            [[(0., 0.), (1., 0.), (0., 1.)]], offsets=np.zeros((len(mesh.faces), 2)),
            linewidths=0, edgecolors="none", antialiaseds=False,
        )
        self.mesh = mesh
        self.cull = len(mesh.faces) > 2000 and mesh.is_watertight
        self.matrix = None
        self.colors = None
        self.transforms = np.zeros((len(mesh.faces), 3, 3))
        self.transforms[:, 2, 2] = 1.0

    def get_transforms(self):
        return self.transforms

    def paint(self, colors):
        self.colors = colors
        self.matrix = None
        self.stale = True

    def do_3d_projection(self):
        matrix = self.axes.M

        if not np.array_equal(matrix, self.matrix):
            points = _project(self.mesh.vertices, matrix)
            triangles = points[self.mesh.faces]
            colors = self.colors

            if self.cull:
                a, b, c = triangles[:, :, :2].transpose(1, 0, 2)
                u, v = b - a, c - a
                front = u[:, 0] * v[:, 1] > u[:, 1] * v[:, 0]
                if front.any():
                    triangles = triangles[front]
                    colors = colors[front]

            self.triangles = triangles
            order = np.argsort(-triangles[:, :, 2].mean(axis=1), kind="stable")
            a, b, c = triangles[order, :, :2].transpose(1, 0, 2)
            if len(order) != len(self.transforms):
                self.transforms = np.zeros((len(order), 3, 3))
                self.transforms[:, 2, 2] = 1
                self.set_offsets(np.zeros((len(order), 2)))

            self.transforms[:, :2, 0] = b - a
            self.transforms[:, :2, 1] = c - a
            self.transforms[:, :2, 2] = a

            self.set_facecolor(colors[order])
            self.matrix = matrix.copy()
            self.depth = points[:, 2].min()

        return self.depth


def _hide_occluded(lines, triangles, size=144):
    """Mask samples behind the displayed surface, only when the camera moves."""
    xy = triangles[:, :, :2]
    origin = xy.min(axis=(0, 1))
    span = xy.max(axis=(0, 1)) - origin

    if np.any(span <= 1e-12):
        return
    
    scale = (size - 1) / span
    pixels = (xy - origin) * scale

    lo = np.ceil(pixels.min(axis=1)).astype(int)
    hi = np.floor(pixels.max(axis=1)).astype(int)

    width, height = (hi - lo + 1).T
    counts = width * height

    if counts.sum() > 300_000:
        if size > 18:
            _hide_occluded(lines, triangles, size // 2)
        return

    face = np.repeat(np.arange(len(triangles)), counts)
    cell = np.arange(len(face)) - np.repeat(counts.cumsum() - counts, counts)

    x = lo[face, 0] + cell % width[face]
    y = lo[face, 1] + cell // width[face]
    a, b, c = pixels.transpose(1, 2, 0)
    u, v = b - a, c - a

    det = u[0] * v[1] - u[1] * v[0]
    valid = np.abs(det[face]) > 1e-12

    x, y, face = x[valid], y[valid], face[valid]
    dx, dy = x - a[0, face], y - a[1, face]
    s = (dx * v[1, face] - dy * v[0, face]) / det[face]
    t = (dy * u[0, face] - dx * u[1, face]) / det[face]

    inside = (s >= -1e-8) & (t >= -1e-8) & (s + t <= 1 + 1e-8)
    za, zb, zc = triangles[face, :, 2].T
    z = za + s * (zb - za) + t * (zc - za)

    depth = np.full((size, size), np.inf)
    np.minimum.at(depth, (x[inside], y[inside]), z[inside])

    samples = lines.reshape(-1, 3)
    coords = np.rint((samples[:, :2] - origin) * scale).astype(int)
    ids = np.flatnonzero(((coords >= 0) & (coords < size)).all(axis=1))
    hidden = samples[ids, 2] > depth[tuple(coords[ids].T)]
    samples[ids[hidden], :2] = np.nan


class FlowProjection:
    """Share one projection across the smoke, tails, heads and playback ticks."""

    def __init__(self, lines, surface):
        self.surface = surface
        self.lines = lines
        self.matrix = None

    def project(self, matrix):
        if not np.array_equal(matrix, self.matrix):
            self.points = _project(self.lines, matrix)
            self.surface.do_3d_projection()
            _hide_occluded(self.points, self.surface.triangles)
            self.matrix = matrix.copy()

        return self.points


class FlowCollection(LineCollection):
    def __init__(self, flow, **kwargs):
        super().__init__([], **kwargs)
        self.flow = flow
        self.previous = None

    def do_3d_projection(self):
        points = self.flow.project(self.axes.M)
        if self.previous is not points:
            self.set_segments(points[:, :, :2])
            self.previous = points
        return 0.0


class TracerCollection(FlowCollection):
    """Repeated tracer streaks sampled by flight time."""

    def __init__(self, flow, times, length, color):
        ramp = [to_rgba(color, a) for a in (0.12, 0.30, 0.54, 0.84)]
        super().__init__(flow, colors=ramp, linewidths=1.55)

        self.times = times
        self.period = max(np.median(times[:, -1]) / 3, times[:, -1].max() / 24)
        self.phase = 0.0
        self.last_phase = None
        self.offset = (np.arange(len(times)) * 0.61803398875) % 1
        self.packets = np.arange(int(np.ceil(times[:, -1].max() / self.period)) + 1)
        self.trail = np.linspace(-0.07 - 0.14 * min(length, 2), 0, 13)
        self.sections = np.arange(4)[:, None] * 3 + np.arange(4)
        self.base = np.arange(len(times)) * (self.packets[-1] + 3)
        self.lookup = (times / self.period + self.base[:, None]).ravel()

    def _streaks(self, points):
        now = (self.offset + self.phase * 3) % 1
        starts = now[:, None] + self.packets
        i, j = np.where((starts >= 0) & (starts + self.trail[0] <= self.times[:, -1:] / self.period))

        sample = starts[i, j, None] + self.trail
        sample = np.clip(sample, 0, self.times[i, -1:] / self.period)

        index = np.searchsorted(self.lookup, sample + self.base[i, None])
        index = np.clip(index - i[:, None] * self.times.shape[1], 1, self.times.shape[1] - 1)

        rows = i[:, None]
        t0, t1 = self.times[rows, index - 1], self.times[rows, index]
        weight = (sample * self.period - t0) / (t1 - t0)
        a, b = points[rows, index - 1, :2], points[rows, index, :2]
        xy = a + weight[..., None] * (b - a)

        return xy[:, self.sections].reshape(-1, 4, 2)

    def do_3d_projection(self):
        points = self.flow.project(self.axes.M)
        if self.previous is not points or self.last_phase != self.phase:
            self.set_segments(self._streaks(points))
            self.previous = points
            self.last_phase = self.phase

        return 0.0


class WakeCollection(FlowCollection):
    """Replay evolving pathlines on their solver clock."""
    def __init__(self, flow, times, length, color):
        ramp = [to_rgba(color, a) for a in (0.18, 0.40, 0.68, 0.95)]
        super().__init__(flow, colors=ramp, linewidths=1.55)
        self.times = times / times[-1]
        self.trail = 0.035 + 0.035 * min(length, 2)
        self.phase = 0.0
        self.last_phase = None

    def do_3d_projection(self):
        points = self.flow.project(self.axes.M)
        if self.previous is points and self.last_phase == self.phase:
            return 0.0

        stop = np.clip(np.searchsorted(self.times, self.phase), 1, len(self.times) - 1)
        start = min(stop - 1, np.searchsorted(self.times, self.phase - self.trail))

        weight = (self.phase - self.times[stop - 1]) / (self.times[stop] - self.times[stop - 1])
        xy = points[:, start:stop + 1, :2].copy()
        xy[:, -1] = xy[:, -2] + weight * (xy[:, -1] - xy[:, -2])

        edges = np.linspace(0, stop - start, 5).round().astype(int)
        sections = [xy[:, a:b + 1] for a, b in zip(edges, edges[1:])]
        
        self.set_segments([line for track in zip(*sections) for line in track])
        self.previous = points
        self.last_phase = self.phase

        return 0.0
