from __future__ import annotations

import numpy as np

from .atmosphere import calculate_atmosphere
from .forces import integrate_pressure_forces, calculate_aerodynamic_loads
from .mesh import MeshModel
from .pipeline import Progress, Solver, TestResult, TestSettings
from .potential import CPU_COUNT
from .pressure import dynamic_pressure, pressure_from_cp
from .streamlines import FlowCache, solve_airflow


def _reference_area(model, wind, lifting):
    if model.drs_area is not None:
        return model.drs_area

    direction = [0, 0, 1] if lifting else -wind
    projected = model.face_areas @ np.maximum(model.face_normals @ direction, 0)
    if projected < 1e-10 * model.length**2:
        return float(model.face_areas.sum())
    return float(projected)


def _flow_advice(stats, settings):
    lines = [f"Re (length) {stats['reynolds_length']:.3g} · Reference area {stats['reference_area_m2']:.4g} m²"]
    if stats["flow_cache_hit"]:
        lines.append("Reused the solved flow field and recalculated paths and loads.")
    if settings.viscous:
        lines.append(f"Viscous snapshot at {stats['flow_time_s']:.4g} s · {stats['time_steps']} steps.")
        lines.append(f"Minimum axial wake speed {stats['wake_min_axial_mps']:.2f} m/s.")
        lines.append(f"Peak RMS axial fluctuation {stats['wake_peak_axial_rms_mps']:.2f} m/s over the last half of the run.")
        lines.append("Short transient. Boundary layers and turbulence are under-resolved.")
    else:
        lines.append("Potential flow excludes separation and skin friction. Drag can be dominated by grid error.")

    if stats["kutta_elements"]:
        lines.append(f"Span-averaged Kutta condition on {stats['kutta_elements']} element(s) in potential flow.")
    else:
        lines.append("No lifting section identified. Potential flow uses zero circulation.")

    if stats["unresolved_faces"]:
        lines.append(f"Nearest fluid used for {stats['unresolved_faces']} unresolved faces. Check gaps and mesh normals.")
    if stats["flow_paths"] < settings.line_count**2:
        lines.append(f"Showing {stats['flow_paths']} through paths. Stalled and blocked seeds omitted.")
    lines.append("Wall temperature is an incidence-based estimate. Loads are unvalidated.")
    return lines


class PrescribedCpSolver(Solver):
    """Shared force integration for solved and supplied pressure coefficients."""

    name = "prescribed-cp-V1"
    estimate_name = "coupled-cp-V2"

    def __init__(self, cp: np.ndarray | None = None, reference_area_m2: float | None = None):
        if (cp is None) != (reference_area_m2 is None):
            raise ValueError("Supply both Cp and reference area, or neither.")
        self.cp = None if cp is None else np.asarray(cp, dtype=float).copy()
        self.reference_area_m2 = reference_area_m2
        if cp is None:
            self.parallel_drs = CPU_COUNT >= 4
            self.flow_cache = FlowCache()
            self.name = self.estimate_name

    def _supplied(self, model):
        cp = self.cp.copy()
        if cp.shape != (len(model.faces),):
            raise ValueError("Cp array must contain one value per prepared mesh face.")
        if not np.all(np.isfinite(cp)):
            raise ValueError("Cp values must be finite.")
        area = float(self.reference_area_m2)
        if not np.isfinite(area) or area <= 0:
            raise ValueError("Reference area must be finite and positive.")
        return cp, area

    def run(self, model: MeshModel, settings: TestSettings, progress: Progress) -> TestResult:
        if settings.speed <= 0:
            raise ValueError("The solver requires positive airflow speed.")

        wind = settings.wind
        atmosphere = calculate_atmosphere(settings.altitude, settings.speed)
        temp = atmosphere.temperature_k
        rho = atmosphere.density_kg_m3
        q = dynamic_pressure(rho, settings.speed)
        times = shear = wake = None

        if self.cp is None:
            cp, shear, lines, times, stats, wake = solve_airflow(model, settings, atmosphere, progress, self.flow_cache)
            area = _reference_area(model, wind, stats["kutta_elements"])
            facing = np.maximum(-model.face_normals @ wind, 0.0)
            heat = 0.85 * settings.thermal_weight * temp * 0.2 * atmosphere.mach**2
            wall = temp + heat * (0.25 + 0.75 * facing)
            stats["max_temp_k"] = float(wall.max())
        else:
            cp, area = self._supplied(model)
            stats = {}
            wall = np.full(len(cp), temp)
            lines = np.empty((0, 0, 3))

        progress(0.91, "Integrating aerodynamic loads")
        pressure = pressure_from_cp(cp, atmosphere.pressure_pa, rho, settings.speed)
        forces = integrate_pressure_forces(model, pressure, atmosphere.pressure_pa)
        total = forces.total_force_n.copy()
        if shear is not None:
            skin = q * (model.face_areas @ shear)
            total += skin
            stats["shear_drag_n"] = float(skin @ wind)
            stats["pressure_drag_n"] = float(forces.total_force_n @ wind)

        up = [0., 1., 0.] if abs(wind[2]) > 0.95 else [0., 0., 1.]
        loads = calculate_aerodynamic_loads(total, wind, rho, settings.speed, area, up)
        stats.update(drag_n=loads.drag_n, lift_n=loads.lift_n, side_force_n=loads.side_force_n)
        stats.update(cd=loads.cd, cl=loads.cl, cy=loads.cy, reference_area_m2=area)
        stats.update(max_pressure_pa=float(pressure.max()), min_cp=float(cp.min()), max_cp=float(cp.max()))

        if self.cp is None:
            advice = _flow_advice(stats, settings)
        else:
            advice = ["Verification only. Cp values were supplied.", "Wall temperature and airflow are not calculated."]

        result = TestResult(model, settings, pressure, cp, wall, lines, stats, advice, solver=self.name, atmosphere=atmosphere)
        result.streamline_times_s = times
        result.wake = wake
        result.shear_pa = None if shear is None else q * shear
        return result
