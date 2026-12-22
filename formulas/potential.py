"""Steady incompressible potential flow on a staggered Cartesian grid."""

import os
from dataclasses import dataclass

import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import binary_fill_holes
from scipy.sparse.linalg import LinearOperator, cg

from .circulation import trailing_edge, wing_elements

SHAPE = (128, 72, 96)
CPU_COUNT = getattr(os, "process_cpu_count", os.cpu_count)() or 1
FFT_WORKERS = max(1, min(4, CPU_COUNT // 2))

@dataclass
class FlowField:
    origin: np.ndarray
    spacing: np.ndarray
    solid: np.ndarray
    velocity: tuple
    residual: float
    iterations: int
    circulation: tuple = ()
    kutta_residual: float = 0.0
    iteration_limit_hit: bool = False

def _overlap(tri, cells, ids):
    """Triangle-box separating axes in cell coordinates."""
    edges = np.roll(tri, -1, axis=1) - tri
    normals = np.cross(edges[:, 0], edges[:, 1])
    axes = [normals]
    for edge in edges.transpose(1, 0, 2):
        axes.extend(np.cross(edge, unit) for unit in np.eye(3))

    keep = np.ones(len(cells), dtype=bool)
    for axis in axes:
        bounds = np.einsum('ijk,ik->ij', tri, axis)
        distance = np.einsum('ij,ij->i', cells, axis[ids])
        radius = np.abs(axis).sum(axis=1) * 0.5 + 1e-10
        keep &= distance >= (bounds.min(axis=1) - radius)[ids]
        keep &= distance <= (bounds.max(axis=1) + radius)[ids]

    return keep


def _rasterize(solid, tri):
    lo = np.floor(tri.min(axis=1)).astype(int)
    hi = np.floor(tri.max(axis=1)).astype(int)
    widths = hi - lo + 1
    counts = np.prod(widths, axis=1)

    if counts.sum() > 150_000 and len(tri) > 1:
        for part in np.array_split(tri, 2):
            _rasterize(solid, part)

        return

    # One large diagonal triangle can span millions of candidate voxels.
    if len(tri) == 1 and counts[0] > 150_000:
        for start in range(0, counts[0], 150_000):
            offset = np.arange(start, min(start + 150_000, counts[0]))
            _mark(solid, tri, widths, lo, np.zeros_like(offset), offset)
        return
    
    ids = np.repeat(np.arange(len(tri)), counts)
    offset = np.arange(len(ids)) - np.repeat(counts.cumsum() - counts, counts)
    _mark(solid, tri, widths, lo, ids, offset)


def _mark(solid, tri, widths, lo, ids, offset):
    nx, ny, _ = widths[ids].T
    cells = lo[ids] + np.column_stack((offset % nx, offset // nx % ny, offset // (nx * ny)))
    hit = _overlap(tri, cells + 0.5, ids)
    solid[tuple(cells[hit].T)] = True


def _walls(solid, spacing):
    """Fluid-solid face indices and difference weights."""
    index = np.arange(solid.size).reshape(solid.shape)
    left, right, axes = [], [], []

    for axis in range(3):
        cuts = np.diff(solid, axis=axis)
        cells = np.moveaxis(index, axis, 0)
        mask = np.moveaxis(cuts, axis, 0)
        left.append(cells[:-1][mask])
        right.append(cells[1:][mask])
        axes.append(np.full(mask.sum(), axis))

    axis = np.concatenate(axes)
    return np.concatenate(left), np.concatenate(right), 1 / spacing[axis], axis


def pressure_inverse(shape, spacing):
    eigen = [4 * np.sin(np.arange(n) * np.pi / (2 * n))**2 / h**2 for n, h in zip(shape, spacing)]
    laplace = eigen[0][:, None, None] + eigen[1][None, :, None] + eigen[2]
    laplace[0, 0, 0] = 1
    inverse = (1 / laplace).astype(np.float32)
    inverse[0, 0, 0] = 0

    workers = FFT_WORKERS if inverse.size >= 100_000 else 1

    def poisson(divergence):
        """Reuse the input buffer for both transforms."""
        coeff = dctn(divergence, workers=workers, overwrite_x=True)
        coeff *= inverse
        return idctn(coeff, workers=workers, overwrite_x=True)

    return poisson


def _project(solid, spacing, progress, sheets):
    """Project unit inlet flow onto divergence-free, impermeable face fluxes."""
    shape = solid.shape
    left, right, weight, axis = _walls(solid, spacing)
    poisson = pressure_inverse(shape, spacing)
    rhs = np.empty(solid.size, dtype=np.float32)
    iterations = 0
    limit_hit = False
    x_end, y_end = np.searchsorted(axis, [1, 2])
    sections = (slice(x_end), slice(x_end, y_end), slice(y_end, None))

    def potential(strength):
        rhs.fill(0)
        flux = weight * strength

        # Cells are unique within each face direction.
        for section in sections:
            rhs[left[section]] -= flux[section]

        for section in sections:
            rhs[right[section]] += flux[section]

        return poisson(rhs.reshape(shape))

    def response(strength):
        nonlocal iterations
        iterations += 1

        if iterations % 2 == 0:
            progress(0.12 + 0.17 * min(iterations / (80 * (1 + len(sheets))), 1), "Solving wall fluxes")
        phi = potential(strength).ravel()

        return strength - weight * (phi[right] - phi[left])

    system = LinearOperator((len(axis), len(axis)), matvec=response, dtype=float)

    def solve(sheet=None):
        nonlocal limit_hit

        base = [1.0, 0.0, 0.0]
        inlet = (axis == 0).astype(float)

        if sheet is not None:
            span, height = sheet.jump(shape, spacing)
            div = np.diff(span, axis=1) / spacing[1] + np.diff(height, axis=2) / spacing[2]
            correction = poisson(div.astype(np.float32))

            base = [np.diff(correction, axis=i) / np.float32(h) for i, h in enumerate(spacing)]
            base[1] += span[:, 1:-1]
            base[2] += height[:, :, 1:-1]

            for dim, flux in enumerate(base):
                mask = np.diff(solid, axis=dim)
                inlet[axis == dim] = np.moveaxis(flux, dim, 0)[np.moveaxis(mask, dim, 0)]

        strength, info = cg(system, inlet, rtol=2e-5, maxiter=180)
        limit_hit |= info > 0
        phi = potential(strength)
        flat = phi.ravel()
        error = inlet - strength + weight * (flat[right] - flat[left])
        residual = float(np.max(np.abs(error)))

        if info < 0 or not np.isfinite(residual) or residual > 0.005:
            raise ValueError(f"Potential flow failed to converge (wall residual {residual:.3g}).")

        velocity = []
        for dim, h in enumerate(spacing):
            flux = np.diff(phi, axis=dim) / np.float32(h)
            flux += base[dim]
            flux[np.diff(solid, axis=dim)] = 0

            pad = [(0, 0)] * 3
            pad[dim] = (1, 1)
            boundary = float(sheet is None and dim == 0)
            velocity.append(np.pad(flux, pad, constant_values=boundary))

        return tuple(velocity), residual

    velocity, residual = solve()
    if not sheets:
        return velocity, residual, iterations, (), 0.0, bool(limit_hit)

    # Kutta condition along each trailing-edge bisector
    responses = [solve(sheet) for sheet in sheets]
    matrix = [[edge.residual(flow) for flow, _ in responses] for edge in sheets]
    target = [-edge.residual(velocity) for edge in sheets]
    if np.linalg.cond(matrix) > 1e5:
        raise ValueError("The flow grid cannot distinguish these trailing edges.")
    
    gamma = np.linalg.solve(matrix, target)
    for scale, (flow, error) in zip(gamma, responses):
        for flux, delta in zip(velocity, flow):
            flux += np.float32(scale) * delta
        residual += abs(scale) * error

    kutta = max(abs(edge.residual(velocity)) for edge in sheets)
    return velocity, float(residual), iterations, tuple(gamma), float(kutta), bool(limit_hit)


def build_grid(vertices, faces, progress, shape, envelope=None, *, lifting=True):
    """Wind coordinates with freestream along +x."""
    domain = vertices if envelope is None else envelope
    low, high = domain.min(axis=0), domain.max(axis=0)
    chord, span, height = high - low
    scale = max(chord, height, 0.12 * span)
    margin = np.array([max(0.90 * scale, 1.7 * height), max(0.55 * scale, 1.25 * height), max(0.46 * scale, 1.25 * height)])
    spacing = (high - low + 2 * margin) / shape
    origin = low - margin

    if not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Invalid computational domain. Check model dimensions.")
    
    grid = (vertices - origin) / spacing
    if not np.isfinite(grid).all() or (grid < 2).any() or (grid > np.array(shape) - 2).any():
        raise ValueError("Insufficient clearance between the mesh and domain boundaries.")
    
    solid = np.zeros(shape, dtype=bool)
    sheets = []
    groups = wing_elements(vertices, faces) if lifting else []

    for group in groups or [faces]:
        part = np.zeros(shape, dtype=bool)
        for start in range(0, len(group), 4096):
            progress(0.10, "Building flow grid")
            _rasterize(part, grid[group[start:start + 4096]])

        part = binary_fill_holes(part)
        solid |= part
        if groups:
            sheet = trailing_edge(part, spacing)
            if sheet is not None:
                sheets.append(sheet)

    if len(groups) > 1:  # Separate bodies can also enclose a sealed pocket together.
        solid = binary_fill_holes(solid)
        
    if not solid.any():
        raise ValueError("The grid did not resolve the surface.")
    
    if len(sheets) != len(groups):
        sheets.clear()

    return origin, spacing, solid, sheets


def solve_field(vertices, faces, progress, shape=SHAPE, envelope=None, *, lifting=True, grid=None):
    """Project only after the grid planner selects the final occupancy."""
    if grid is None:
        grid = build_grid(vertices, faces, progress, shape, envelope, lifting=lifting)

    origin, spacing, solid, sheets = grid
    field = FlowField(origin, spacing, solid, *_project(solid, spacing, progress, sheets))

    if not np.isfinite(field.residual) or field.residual > 0.005 or not np.isfinite(field.kutta_residual):
        raise ValueError("The combined surface solution failed its residual check.")
    
    for i, flux in enumerate(field.velocity):
        interior = np.moveaxis(flux, i, 0)[1:-1]
        cells = np.moveaxis(solid, i, 0)
        interior[cells[:-1] | cells[1:]] = 0

    return field
