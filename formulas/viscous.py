"""Transient incompressible momentum and pressure on the wind-aligned MAC grid."""

import numpy as np
from .potential import pressure_inverse

VISCOUS_SHAPE = (96, 32, 72)
CS = 0.15

def air_viscosity(temperature):
    return 1.716e-5 * (temperature / 273.15)**1.5 * 383.55 / (temperature + 110.4)

def _pairs(a, axis):
    if axis == 0:
        return a[:-1], a[1:]
    if axis == 1:
        return a[:, :-1], a[:, 1:]
    return a[:, :, :-1], a[:, :, 1:]

def _average(a, axis):
    left, right = _pairs(a, axis)
    mean = left + right
    mean *= 0.5
    return mean

def _inside(a, axis):
    if axis == 0:
        return a[1:-1]
    if axis == 1:
        return a[:, 1:-1]
    return a[:, :, 1:-1]

def _blocked(solid):
    masks = []

    for axis in range(3):
        a, b = _pairs(solid, axis)
        masks.append(a | b)

    walls = {}
    for i, mask in enumerate(masks):
        for j in range(3):
            if i != j:
                left, right = _pairs(mask, j)
                walls[i, j] = np.nonzero(left ^ right)

    return masks, walls

def _strain(velocity, spacing):
    normal = [np.diff(u, axis=i) / spacing[i] for i, u in enumerate(velocity)]
    norm2 = 2 * sum(d * d for d in normal)
    shear = {}

    for i, j in ((0, 1), (0, 2), (1, 2)):
        du = np.diff(_inside(velocity[i], i), axis=j) / spacing[j]
        dv = np.diff(_inside(velocity[j], j), axis=i) / spacing[i]
        du += dv
        shear[i, j] = shear[j, i] = du
        edge = du**2
        edge *= 0.25

        for di in (0, 1):
            for dj in (0, 1):
                corner = _pairs(_pairs(norm2, i)[di], j)[dj]
                corner += edge

    return normal, shear, np.sqrt(norm2)

def _transport(left, right, speed):
    flux = left + right
    flux *= speed
    damping = np.abs(speed)
    damping *= 0.32
    damping *= right - left
    flux -= damping
    flux *= 0.5

    return flux

def momentum(velocity, spacing, masks, walls, molecular, cs=CS):
    normal, shear, strain = _strain(velocity, spacing)
    eddy = (cs * np.prod(spacing)**(1 / 3))**2 * strain
    nu = molecular + eddy
    rates = []

    for i, u in enumerate(velocity):
        left, right = _pairs(u, i)
        flux = _transport(left, right, (left + right) * 0.5) - 2 * nu * normal[i]
        rate = -np.diff(flux, axis=i) / spacing[i]
        interior = _inside(u, i)

        for j, v in enumerate(velocity):
            if i == j:
                continue

            left, right = _pairs(interior, j)
            speed = _average(_inside(v, j), i)
            viscosity = _average(_average(nu, i), j)
            flux = _transport(left, right, speed) - viscosity * shear[i, j]

            # Reflected tangential velocity at a stationary wall
            wall = walls[i, j]

            flux[wall] = -2 * viscosity[wall] * (right[wall] - left[wall]) / spacing[j]
            flux /= spacing[j]
            lower, upper = _pairs(rate, j)
            lower -= flux
            upper += flux

            if j == 0:
                rate[-1] -= interior[-1] * _average(v[-1:], i)[0] / spacing[j]

        rate[masks[i]] = 0
        rates.append(rate)

    return rates, eddy


def divergence(velocity, spacing):
    return sum(np.diff(v, axis=i) / spacing[i] for i, v in enumerate(velocity))


def _correct(velocity, masks, h, potential):
    for i, u in enumerate(velocity):
        face = _inside(u, i)
        gradient = np.diff(potential, axis=i)
        gradient /= h[i]
        face += gradient
        face[masks[i]] = 0

def advance(field, speed, atmosphere, progress, duration, cs=CS, closed=False, tracers=None):
    """Time in freestream travel distance. Pressure in units of rho U²."""
    velocity, solid = field.velocity, field.solid
    h = field.spacing.astype(np.float32)
    masks, walls = _blocked(solid)
    invert = pressure_inverse(solid.shape, field.spacing)
    molecular = np.float32(air_viscosity(atmosphere.temperature_k) / (atmosphere.density_kg_m3 * speed))
    pressure = np.zeros(solid.shape, dtype=np.float32)
    time, steps = 0.0, 0
    plane = round(0.85 * solid.shape[0])
    samples, times = [], []
    peak_cfl = 0.0
    peak_eddy = 0.0

    while time < duration * (1 - 1e-12):
        progress(0.32 + 0.47 * time / duration, f"Viscous flow · step {steps}")
        rates, eddy = momentum(velocity, h, masks, walls, molecular, cs)
        convection = np.max(sum(np.abs(_average(u, i)) / h[i] for i, u in enumerate(velocity)))
        max_eddy = eddy.max()
        peak_eddy = max(peak_eddy, max_eddy)
        diffusion = 4 * (molecular + max_eddy) * np.sum(h**-2)
        dt = float(0.30 / (convection + diffusion))

        if not np.isfinite(dt) or dt <= 0 or steps >= 1800:
            raise ValueError("Viscous flow did not reach the requested time. Check geometry and grid resolution.")

        remaining = duration - time
        if remaining < 2 * dt:
            dt = remaining if remaining <= dt else remaining / 2

        peak_cfl = max(peak_cfl, dt * convection)
        if tracers is not None:
            tracers.predict(time, dt)

        for i, u in enumerate(velocity):
            face = _inside(u, i)
            face += dt * rates[i]

        if not closed:
            outlet = velocity[0][-1]
            outlet[:] = velocity[0][-2]
            outlet += 1 - outlet.mean(dtype=np.float64)
        _correct(velocity, masks, h, -dt * pressure)

        for _ in range(3):
            correction = invert(divergence(velocity, h))
            pressure -= correction / dt
            _correct(velocity, masks, h, correction)

        time += dt
        if tracers is not None:
            tracers.correct(time, dt)

        steps += 1
        samples.append(velocity[0][plane].copy())
        times.append(time / speed)

    pressure -= pressure[0].mean()
    residual = float(np.max(np.abs(divergence(velocity, h))) * h.min())
    stats = {"time_steps": steps, "flow_time_s": time / speed, "max_cell_imbalance": residual}

    if not np.isfinite(residual) or residual > 0.005:
        raise ValueError(f"Viscous pressure projection failed (cell imbalance {residual:.3g}).")
    
    x = float(field.origin[0] + plane * field.spacing[0])
    axial = np.array(samples) * speed
    times = np.asarray(times)
    weights = np.diff(np.maximum(np.r_[0, times], times[-1] * 0.5))
    mean = np.average(axial, axis=0, weights=weights)
    variance = np.average((axial - mean)**2, axis=0, weights=weights)

    stats.update(wake_plane_x_m=x, wake_min_axial_mps=float(axial[-1].min()))
    stats["wake_peak_axial_rms_mps"] = float(np.sqrt(variance.max()))
    stats["peak_cfl"] = float(peak_cfl)
    stats["last_pressure_update_cp"] = float(2 * np.max(np.abs(correction[~solid])) / dt)
    stats["smagorinsky_cs"] = cs
    stats["peak_eddy_viscosity_m2_s"] = float(peak_eddy * speed)
    
    return 2 * pressure, molecular + eddy, stats, (times, axial)
