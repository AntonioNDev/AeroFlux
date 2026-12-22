"""Surface sampling and streamline integration in the wind frame."""

from collections import OrderedDict
from hashlib import blake2b
from threading import Lock

import numpy as np
from scipy.ndimage import map_coordinates

from .refinement import GridPlan, plan_grids
from .potential import SHAPE, solve_field
from .viscous import VISCOUS_SHAPE, advance, air_viscosity, divergence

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

def _trace(field, seeds, outlet, checkpoint=None):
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
        if checkpoint and step % 64 == 0:
            checkpoint()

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
    valid = (np.isfinite(paths) & (paths >= 0) & (paths < solid.shape)).all(axis=(1, 2))

    if not valid.all():
        valid[valid] = _clear_paths(solid, paths[valid])
        return valid
    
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
                cell = np.clip((crossing + side * d).astype(int), 0, np.array(solid.shape) - 1)
                hit[rows[solid[tuple(cell.T)]]] = True

    return ~hit


def _paths(vertices, field, settings, progress):
    seeds, outlet, radius = _seeds(vertices, field, settings.line_count)
    paths = np.empty((len(seeds), STEPS + 1, 3))
    times = np.empty(paths.shape[:2])
    missing = np.arange(len(seeds))

    for attempt, shift in enumerate((0, 0.35, -0.35, 0.72, -0.72)):
        def checkpoint():
            progress(0.83 + 0.015 * attempt, "Integrating streamlines")

        checkpoint()
        trial = seeds[missing].copy()
        trial[:, 2] += shift * radius / (settings.line_count * field.spacing[2])
        valid, lines, clock = _trace(field, trial, outlet, checkpoint)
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


def _surface_loads(field, centres, normals, pressure, viscosity, *, speed_ratio=None):
    points, unresolved = _surface_samples(field, centres, normals)
    velocity = _velocity(field, points) * field.spacing

    if speed_ratio is not None:
        speed_ratio[:] = np.linalg.norm(velocity, axis=1)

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


class WakeTracers:
    """Advect small releases downstream of the solid with predictor-corrector steps."""

    def __init__(self, field, duration):
        self.field = field
        self.duration = duration

        solid = field.solid
        footprint = solid.any(axis=0)
        y = np.flatnonzero(footprint.any(axis=1))
        seeds = []

        for j in y[np.unique(np.linspace(0, len(y) - 1, 5).round().astype(int))]:
            z = np.flatnonzero(footprint[j])
            for k in z[np.unique(np.linspace(0, len(z) - 1, 5).round().astype(int))]:
                end = np.flatnonzero(solid[:, j, k])[-1]
                seeds.append((end + 2.5, j + 0.5, k + 0.5))

        self.points = np.tile(seeds, (4, 1))
        self.release = np.repeat(np.arange(4) * duration / 4, len(seeds))
        self.alive = np.ones(len(self.points), bool)
        self.frames = [self.points.copy()]
        self.clock = [0.0]

    def predict(self, time, dt):
        self.ids = np.flatnonzero(self.alive & (time >= self.release))
        self.start = self.points[self.ids]
        self.predicted = self.start + dt * _velocity(self.field, self.start)

    def correct(self, time, dt):
        end = self.predicted + dt * _velocity(self.field, self.predicted)
        next_points = 0.5 * (self.start + end)
        solid = self.field.solid
        inside = ((next_points > 0) & (next_points < solid.shape)).all(axis=1)
        cells = np.clip(next_points.astype(int), 0, np.array(solid.shape) - 1)
        valid = inside & ~solid[tuple(cells.T)]

        self.points[self.ids[valid]] = next_points[valid]
        self.alive[self.ids[~valid]] = False

        if time - self.clock[-1] >= self.duration / 180 or time >= self.duration * (1 - 1e-12):
            self.clock.append(time)
            self.frames.append(self.points.copy())

    def tracks(self, speed):
        paths = np.stack(self.frames, axis=1)
        keep = _clear_paths(self.field.solid, paths)
        keep &= np.any(np.ptp(paths, axis=1) > 1e-5, axis=1)
        points = paths[keep] * self.field.spacing + self.field.origin

        return np.asarray(self.clock) / speed, points

class FlowCache:
    """Retain two solved fields so both DRS positions fit."""
    def __init__(self, max_bytes=128 * 1024**2):
        self.max_bytes = max_bytes
        self._fields = OrderedDict()
        self._plans = OrderedDict()
        self._lock = Lock()

    def clear(self):
        with self._lock:
            self._fields.clear()
            self._plans.clear()

    def get_plans(self, key):
        with self._lock:
            return self._plans.get(key)

    def save_plans(self, key, plans):
        with self._lock:
            # A cached plan never holds an occupancy mask or mutable velocity.
            self._plans[key] = tuple(GridPlan(p.shape, p.stats.copy()) for p in plans)
            if len(self._plans) > 8:
                self._plans.popitem(last=False)

    def get(self, key):
        with self._lock:
            if key in self._fields:
                self._fields.move_to_end(key)
                return self._fields[key][0]

    def store(self, key, solution):
        field, pressure, viscosity, _, history = solution
        arrays = (field.solid, *field.velocity, pressure, viscosity, *(history or ()))
        size = sum(a.nbytes for a in arrays if a is not None)

        if size > self.max_bytes:
            return
        
        with self._lock:
            self._fields[key] = solution, size
            self._fields.move_to_end(key)

            while len(self._fields) > 2 or sum(item[1] for item in self._fields.values()) > self.max_bytes:
                self._fields.popitem(last=False)


def _field_key(vertices, faces, domain, shape, settings):
    geometry = blake2b(digest_size=16)
    geometry.update(np.ascontiguousarray(vertices))
    geometry.update(np.ascontiguousarray(faces))

    if domain is not vertices:
        geometry.update(np.ascontiguousarray(domain))

    conditions = (settings.speed, settings.altitude) if settings.viscous else None
    return geometry.digest(), len(vertices), len(faces), shape, conditions

def _solve_grid(vertices, faces, domain, plan, settings, atmosphere, progress):
    shape = plan.shape
    field = solve_field(vertices, faces, progress, shape, domain, lifting=not settings.viscous, grid=plan.grid)
    metrics = {}
    pressure = viscosity = history = None

    if settings.viscous:
        length, span, height = np.ptp(domain, axis=0)
        duration = 1.6 * max(length, height, 0.12 * span)
        tracers = WakeTracers(field, duration)
        pressure, viscosity, stats, plane = advance(field, settings.speed, atmosphere, progress, duration, tracers=tracers)
        metrics.update(stats)
        history = (*plane, *tracers.tracks(settings.speed))

        if not all(np.isfinite(array).all() for array in (*history, pressure, viscosity)):
            raise ValueError("Non-finite pressure, viscosity or wake history.")
        
        if np.any(np.diff(history[0]) <= 0) or np.any(np.diff(history[2]) <= 0):
            raise ValueError("Wake samples must have increasing timestamps.")
        
        metrics["wake_paths"] = len(history[-1])
    else:
        imbalance = np.max(np.abs(divergence(field.velocity, field.spacing))) * field.spacing.min()
        metrics["max_cell_imbalance"] = float(imbalance)

    axial = field.velocity[0]
    metrics["flux_mismatch"] = float(abs(axial[-1].mean(dtype=float) - axial[0].mean(dtype=float)))
    speed2 = np.zeros(shape, dtype=np.float32)

    for axis, flux in enumerate(field.velocity):
        u = np.moveaxis(flux, axis, 0)
        np.moveaxis(speed2, axis, 0)[:] += (0.5 * (u[:-1] + u[1:]))**2

    metrics["peak_speed_ratio"] = float(np.sqrt(speed2.max()))
    if not np.isfinite(list(metrics.values())).all() or metrics["max_cell_imbalance"] > 0.005 or metrics["flux_mismatch"] > 1e-4:
        raise ValueError("The flow field failed the mass balance or finite-value check. Check geometry and scale.")
    
    return field, pressure, viscosity, metrics, history

def _wind_frame(model, settings):
    reference = model.reference_vertices
    source = model.vertices if reference is None else reference
    centre = (source.min(axis=0) + source.max(axis=0)) / 2
    basis = _basis(source - centre, settings.wind)
    vertices = (model.vertices - centre) @ basis
    domain = vertices if reference is None else (reference - centre) @ basis

    return centre, basis, vertices, domain

def prepare_plans(models, settings, progress, cache):
    base = VISCOUS_SHAPE if settings.viscous else SHAPE
    cases = []

    for model in models:
        _, _, vertices, domain = _wind_frame(model, settings)
        cases.append((vertices, model.faces, domain))

    keys = tuple(_field_key(*case, base, settings)[:-1] for case in cases)
    key = (keys, settings.viscous, settings.grid_quality, settings.grid_lock, settings.memory_mib, settings.line_count)
    plans = cache.get_plans(key) if cache is not None else None
    
    if plans is None:
        plans = plan_grids(cases, base, settings, progress)
        if cache is not None:
            cache.save_plans(key, plans)

    return plans


def solve_airflow(model, settings, atmosphere, progress, cache=None, plan=None, *, sample_speed=None):
    if not 1 <= settings.line_count <= 32:
        raise ValueError("Line count must be between 1 and 32 per side.")
    
    if atmosphere.outside_incompressible_range:
        limit = int(atmosphere.incompressible_limit_mps)
        raise ValueError(f"Mach {atmosphere.mach:.3f} is outside the incompressible range. Use at most {limit} m/s at this altitude.")

    centre, basis, vertices, domain = _wind_frame(model, settings)
    if plan is None:
        plan, = prepare_plans([model], settings, progress, cache)

    shape = plan.shape
    key = _field_key(vertices, model.faces, domain, shape, settings) if cache is not None else None
    solution = cache.get(key) if cache is not None else None
    reused = solution is not None

    if reused:
        progress(0.80, "Reusing solved flow field")
    else:
        solution = _solve_grid(vertices, model.faces, domain, plan, settings, atmosphere, progress)
        if cache is not None:
            cache.store(key, solution)

    field, pressure, viscosity, metrics, history = solution

    stats = {"wall_flux_residual": field.residual, "flow_iterations": field.iterations, "flow_cache_hit": reused}
    stats["incompressible_limit_mps"] = atmosphere.incompressible_limit_mps
    stats["iteration_limit_hit"] = field.iteration_limit_hit
    stats["kutta_elements"] = len(field.circulation)
    stats["kutta_residual"] = field.kutta_residual

    for i, gamma in enumerate(field.circulation, 1):
        stats[f"initial_gamma_{i}_m2_s"] = float(gamma * settings.speed)

    mu = air_viscosity(atmosphere.temperature_k)
    stats["reynolds_length"] = float(atmosphere.density_kg_m3 * settings.speed * model.length / mu)
    stats.update(grid_nx=shape[0], grid_ny=shape[1], grid_nz=shape[2])
    wake = None

    stats.update(metrics)
    stats.update(plan.stats)
    stats.update({f"grid_d{d}_m": float(h) for d, h in zip("xyz", field.spacing)})
    stats["peak_mach"] = metrics["peak_speed_ratio"] * atmosphere.mach

    if history is not None:
        times, axial, clock, tracks = history
        iy, iz = np.indices(shape[1:]) + 0.5
        plane = np.empty((*iy.shape, 3))
        plane[..., 0] = metrics["wake_plane_x_m"]
        plane[..., 1] = field.origin[1] + iy * field.spacing[1]
        plane[..., 2] = field.origin[2] + iz * field.spacing[2]
        wake = {"time_s": times.copy(), "axial_mps": axial.copy(), "positions_m": plane @ basis.T + centre}
        wake.update(tracer_times_s=clock.copy(), tracer_positions_m=tracks @ basis.T + centre)

    normals = model.face_normals @ basis
    centres = (model.face_centroids - centre) @ basis
    cp, shear, unresolved = _surface_loads(field, centres, normals, pressure, viscosity, speed_ratio=sample_speed)
    
    if sample_speed is not None:
        sample_speed *= settings.speed
        stats["peak_sample_speed_mps"] = float(sample_speed.max())

    stats["unresolved_faces"] = unresolved
    if not np.isfinite(cp).all() or (shear is not None and not np.isfinite(shear).all()):
        raise ValueError("Non-finite surface pressure or shear. Check the local mesh resolution.")
    
    if shear is not None:
        shear = shear @ basis.T

    paths, times = _paths(domain, field, settings, progress)
    if not np.isfinite(paths).all() or not np.isfinite(times).all() or np.any(np.diff(times, axis=1) <= 0):
        raise ValueError("Invalid streamline coordinates or travel times. Check the model scale.")
    
    stats["flow_paths"] = len(paths)
    return cp, shear, paths @ basis.T + centre, times, stats, wake

def mesh_streamlines(model, settings, progress):
    from .atmosphere import calculate_atmosphere
    atmosphere = calculate_atmosphere(settings.altitude, settings.speed)
    return solve_airflow(model, settings, atmosphere, progress)[2:5]
