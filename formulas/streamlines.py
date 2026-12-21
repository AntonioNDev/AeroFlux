"""Surface sampling and streamline integration in the wind frame."""

from collections import OrderedDict
from hashlib import blake2b
from threading import Lock

import numpy as np
from scipy.ndimage import map_coordinates

from .potential import SHAPE, solve_field
from .viscous import VISCOUS_SHAPE, advance, air_viscosity

STEPS = 320


def _basis(vertices, wind):
    up = [0, 0, 1] if abs(wind[2]) < 0.95 else [0, 1, 0]
    span = np.cross(up, wind)
    span /= np.linalg.norm(span)
    basis = np.column_stack((wind, span, np.cross(wind, span)))
    width, height = np.ptp(vertices @ basis[:, 1:], axis=0)
    return basis[:, [0, 2, 1]] if height > 1.1 * width else basis


def _velocity(field, points):
    indices = points.T - 0.5
    speed = np.empty_like(points)
    for dim, flux in enumerate(field.velocity):
        indices[dim] += 0.5
        speed[:, dim] = map_coordinates(flux, indices, order=1, mode="nearest")
        indices[dim] -= 0.5
    return speed / field.spacing


def _seeds(vertices, field, count):
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    length, width, height = high - low
    margin = low - field.origin
    start, stop = low[0] - 0.79 * margin[0], high[0] + 0.79 * margin[0]
    radius = min(0.95 * height + 0.12 * length, height / 2 + 0.63 * margin[2])
    grid = (2 * np.arange(count) + 1) / count - 1
    y, z = np.meshgrid(grid, grid, indexing="ij")
    zw = np.where(z == 0, 0.45 / count, z)
    seeds = np.zeros((count * count, 3))
    seeds[:, 0] = start
    seeds[:, 1] = (low[1] + high[1]) / 2 + (0.5 * width + 0.08 * margin[1]) * y.ravel()
    seeds[:, 2] = (low[2] + high[2]) / 2 + radius * zw.ravel()
    return (seeds - field.origin) / field.spacing, (stop - field.origin[0]) / field.spacing[0], radius


def _trace(field, seeds, outlet):
    """Midpoint integration with a local cell-crossing time limit."""
    points = seeds.copy()
    count = len(points)
    shape = np.asarray(field.solid.shape)
    limit = STEPS * 3
    tracks = np.empty((count, limit + 1, 3))
    clock = np.zeros((count, limit + 1))
    tracks[:, 0] = points
    ends = np.zeros(count, dtype=int)
    ids = np.arange(count)

    for step in range(1, limit + 1):
        if not len(ids):
            break
        p = points[ids]
        rate = _velocity(field, p)
        dt = 0.43 / np.maximum(np.abs(rate).max(axis=1), 1e-9)
        mid = p + 0.5 * dt[:, None] * rate
        velocity = _velocity(field, mid)
        dt = np.minimum(dt, (outlet - p[:, 0]) / np.maximum(velocity[:, 0], 1e-9))
        q = p + dt[:, None] * velocity
        inside = ((q > 0) & (q < shape)).all(axis=1)
        cells = np.clip(q.astype(int), 0, shape - 1)
        valid = inside & ~field.solid[tuple(cells.T)] & (np.linalg.norm(velocity * field.spacing, axis=1) > 1e-4)
        points[ids] = q
        tracks[ids, step] = q
        clock[ids, step] = clock[ids, step - 1] + dt
        done = q[:, 0] >= outlet - 1e-8
        ends[ids[valid & done]] = step
        ids = ids[valid & ~done]

    good = np.flatnonzero(ends)
    sample = ends[good, None] * np.linspace(0, 1, STEPS + 1)
    k = np.minimum(sample.astype(int), ends[good, None] - 1)
    weight = sample - k
    rows = good[:, None]
    a, b = tracks[rows, k], tracks[rows, k + 1]
    paths = a + weight[..., None] * (b - a)
    t = clock[rows, k] + weight * (clock[rows, k + 1] - clock[rows, k])
    free = _clear_paths(field.solid, paths)
    return good[free], paths[free], t[free]


def _clear_paths(solid, paths):
    """Check every voxel crossed by the resampled segments."""
    start = paths[:, :-1]
    end = paths[:, 1:]
    delta = end - start
    hit = solid[tuple(paths.astype(int).T)].T.any(axis=1)
    for axis in range(3):
        a = start[..., axis].astype(int)
        b = end[..., axis].astype(int)
        i, j = np.where(a != b)
        if not len(i):
            continue
        first = np.minimum(a[i, j], b[i, j]) + 1
        span = np.abs(a[i, j] - b[i, j])
        for step in range(span.max()):
            keep = span > step
            rows, cols = i[keep], j[keep]
            p, d = start[rows, cols], delta[rows, cols]
            t = (first[keep] + step - p[:, axis]) / d[:, axis]
            crossing = p + d * t[:, None]
            for side in (-1e-7, 1e-7):
                cell = (crossing + side * d).astype(int)
                hit[rows[solid[tuple(cell.T)]]] = True
    return ~hit


def _paths(vertices, field, settings, progress):
    seeds, outlet, radius = _seeds(vertices, field, settings.line_count)
    paths = np.empty((len(seeds), STEPS + 1, 3))
    times = np.empty(paths.shape[:2])
    missing = np.arange(len(seeds))

    for attempt, shift in enumerate((0, 0.35, -0.35, 0.72, -0.72)):
        progress(0.83 + 0.015 * attempt, "Integrating streamlines")
        trial = seeds[missing].copy()
        trial[:, 2] += shift * radius / (settings.line_count * field.spacing[2])
        valid, lines, clock = _trace(field, trial, outlet)
        paths[missing[valid]] = lines
        times[missing[valid]] = clock
        missing = np.delete(missing, valid)
        if not len(missing):
            break

    paths = np.delete(paths, missing, axis=0)
    times = np.delete(times, missing, axis=0)
    return paths * field.spacing + field.origin, times / settings.speed


def _surface_samples(field, centres, normals):
    """Locate fluid just outside each triangle in grid coordinates."""
    source = (centres - field.origin) / field.spacing
    step = normals / field.spacing
    step /= np.linalg.norm(step, axis=1)[:, None]
    samples = source.copy()
    unresolved = np.arange(len(source))
    bounds = np.array(field.solid.shape) - 1
    for distance in (2.0, 1.5, 1.0, 0.7, 2.5, 3.0):
        points = source[unresolved] + distance * step[unresolved]
        cells = np.clip(points.astype(int), 0, bounds)
        blocked = field.solid[tuple(cells.T)]
        samples[unresolved[~blocked]] = points[~blocked]
        unresolved = unresolved[blocked]
        if not len(unresolved):
            break

    if len(unresolved):
        from scipy.ndimage import distance_transform_edt
        nearest = distance_transform_edt(field.solid, return_distances=False, return_indices=True)
        samples[unresolved] = nearest[:, *cells[blocked].T].T + 0.5
    return samples, len(unresolved)


def _surface_loads(field, centres, normals, pressure, viscosity):
    points, unresolved = _surface_samples(field, centres, normals)
    velocity = _velocity(field, points) * field.spacing
    tangent = velocity - (velocity * normals).sum(axis=1, keepdims=True) * normals
    if pressure is None:
        return 1.0 - (tangent**2).sum(axis=1), None, unresolved

    fluid = ~field.solid
    coords = points.T - 0.5
    fraction = map_coordinates(fluid.astype(float), coords, order=1, mode="nearest")
    cp = map_coordinates(pressure * fluid, coords, order=1, mode="nearest") / fraction
    nu = map_coordinates(viscosity * fluid, coords, order=1, mode="nearest") / fraction
    distance = np.linalg.norm(field.origin + field.spacing * points - centres, axis=1)
    friction = (2 * nu / distance)[:, None] * tangent
    return cp, friction, unresolved


class FlowCache:
    """Retain two solved fields so both DRS positions fit."""

    def __init__(self):
        self._fields = OrderedDict()
        self._lock = Lock()

    def get(self, key):
        with self._lock:
            if key in self._fields:
                self._fields.move_to_end(key)
                return self._fields[key]

    def store(self, key, solution):
        with self._lock:
            self._fields[key] = solution
            self._fields.move_to_end(key)
            if len(self._fields) > 2:
                self._fields.popitem(last=False)


def _field_key(vertices, faces, domain, shape, settings):
    geometry = blake2b(digest_size=16)
    geometry.update(np.ascontiguousarray(vertices))
    geometry.update(np.ascontiguousarray(faces))
    if domain is not vertices:
        geometry.update(np.ascontiguousarray(domain))
    conditions = (settings.speed, settings.altitude) if settings.viscous else None
    return geometry.digest(), len(vertices), len(faces), shape, conditions


def _solve_grid(vertices, faces, domain, shape, settings, atmosphere, progress):
    field = solve_field(vertices, faces, progress, shape, domain)
    if not settings.viscous:
        return field, None, None, {}, None

    length, span, height = np.ptp(domain, axis=0)
    scale = max(length, height, 0.12 * span)
    pressure, viscosity, metrics, history = advance(field, settings.speed, atmosphere, progress, 1.6 * scale)
    return field, pressure, viscosity, metrics, history


def solve_airflow(model, settings, atmosphere, progress, cache=None):
    if atmosphere.outside_incompressible_range:
        limit = int(atmosphere.incompressible_limit_mps)
        raise ValueError(f"Mach {atmosphere.mach:.3f} is outside the incompressible range. Use at most {limit} m/s at this altitude.")

    centre = model.bounds.mean(axis=0) if model.drs_envelope is None else np.zeros(3)
    basis = _basis(model.vertices - centre, settings.wind)
    vertices = (model.vertices - centre) @ basis
    shape = VISCOUS_SHAPE if settings.viscous else SHAPE
    domain = vertices if model.drs_envelope is None else model.drs_envelope @ basis
    key = _field_key(vertices, model.faces, domain, shape, settings) if cache is not None else None
    solution = cache.get(key) if cache is not None else None
    reused = solution is not None
    if reused:
        progress(0.80, "Reusing solved flow field")
    else:
        solution = _solve_grid(vertices, model.faces, domain, shape, settings, atmosphere, progress)
        if cache is not None:
            cache.store(key, solution)

    field, pressure, viscosity, metrics, history = solution
    stats = {"wall_flux_residual": field.residual, "flow_iterations": field.iterations, "flow_cache_hit": reused}
    stats["incompressible_limit_mps"] = atmosphere.incompressible_limit_mps
    stats["kutta_elements"] = len(field.circulation)
    stats["kutta_residual"] = field.kutta_residual
    for i, gamma in enumerate(field.circulation, 1):
        stats[f"initial_gamma_{i}_m2_s"] = float(gamma * settings.speed)

    mu = air_viscosity(atmosphere.temperature_k)
    stats["reynolds_length"] = float(atmosphere.density_kg_m3 * settings.speed * model.length / mu)
    stats.update(grid_nx=shape[0], grid_ny=shape[1], grid_nz=shape[2])
    wake = None
    if history is not None:
        stats.update(metrics)
        times, axial = history
        iy, iz = np.indices(shape[1:]) + 0.5
        plane = np.empty((*iy.shape, 3))
        plane[..., 0] = metrics["wake_plane_x_m"]
        plane[..., 1] = field.origin[1] + iy * field.spacing[1]
        plane[..., 2] = field.origin[2] + iz * field.spacing[2]
        wake = {"time_s": times.copy(), "axial_mps": axial.copy(), "positions_m": plane @ basis.T + centre}

    normals = model.face_normals @ basis
    centres = (model.face_centroids - centre) @ basis
    cp, shear, unresolved = _surface_loads(field, centres, normals, pressure, viscosity)
    stats["unresolved_faces"] = unresolved
    if shear is not None:
        shear = shear @ basis.T

    paths, times = _paths(domain, field, settings, progress)
    stats["flow_paths"] = len(paths)
    return cp, shear, paths @ basis.T + centre, times, stats, wake


def mesh_streamlines(model, settings, progress):
    from .atmosphere import calculate_atmosphere
    atmosphere = calculate_atmosphere(settings.altitude, settings.speed)
    return solve_airflow(model, settings, atmosphere, progress)[2:5]
