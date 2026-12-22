from __future__ import annotations

import numpy as np

from .atmosphere import INCOMPRESSIBLE_MACH_LIMIT, calculate_atmosphere
from .forces import integrate_pressure_forces, calculate_aerodynamic_loads
from .mesh import MeshModel
from .diagnostics import assessment
from .pipeline import Progress, Solver, TestResult, TestSettings
from .potential import CPU_COUNT
from .pressure import dynamic_pressure, pressure_from_cp
from .streamlines import FlowCache, prepare_plans, solve_airflow


def _flow_advice(stats, settings):
    grid = " × ".join(str(stats[f"grid_n{d}"]) for d in "xyz")
    action = "Refined" if stats["grid_refined"] else "Base"

    if stats["grid_locked"]:
        action = "Locked"

    shared = " · shared by both poses" if stats["shared_grid"] else ""
    lines = [assessment(stats), f"{action} grid {grid}{shared}. "f"Estimated solve memory {stats['estimated_mib']} / {settings.memory_mib} MiB."]

    initial, final = stats["initial_gap_cells"], stats["gap_cells"]
    if initial or final:
        before, after = initial or "undetected", final or "undetected"
        lines.append(f"Narrowest supported gap estimate {before} → {after} cells. "
                     f"Target {stats['target_gap_cells']}. One-cell crossings "
                     f"{stats['initial_one_cell']} → {stats['narrow_gaps']}.")
        
    if stats["memory_limited"]:
        lines.append("Finer grid exceeded the memory budget. Try a single pose or reduce surface detail.")

    if stats["gap_target_missed"]:
        tip = ("Compare against a finer external solution." if settings.grid_quality == "Precision" else "Try Precision and check whether the loads change.")
        if stats["grid_locked"]:
            tip = "Unlock the grid to try automatic refinement."
        lines.append("Passage target missed. Local flow and loads remain uncertain. " + tip)

    if stats["grid_refined"]:
        lines.append("Check grid sensitivity against Fixed. Keep both poses on a shared grid.")
    if not stats["crossings_checked"]:
        lines.append("Intersection scan skipped for complexity. Check the mesh in a geometry editor.")
    if stats["negative_drag"]:
        lines.append("Negative drag on a passive model. Check grid resolution, geometry and transient effects before interpreting loads.")
    if stats["iteration_limit_hit"]:
        lines.append("Wall solve reached its iteration limit. Inspect the residual before interpreting loads.")
    if stats["local_mach_exceeded"]:
        lines.append(f"Estimated local Mach reaches {stats['peak_mach']:.2f}. Compressibility may affect these results.")
    if stats["thin_components"]:
        lines.append(f"{stats['thin_components']} component(s) span fewer than two cells on one axis. Refine before using loads.")
    if stats["merged_components"]:
        lines.append("Separate mesh surfaces touch or merge on the flow grid. Narrow passages may be blocked.")
    if stats["narrow_gaps"]:
        lines.append("One-cell passages detected. Local velocities and surface pressures may be unreliable.")
    if stats["unresolved_faces"]:
        lines.append(f"Nearest fluid used for {stats['unresolved_faces']} unresolved faces. Check gaps and mesh normals.")
    if stats["flow_paths"] < settings.line_count**2:
        lines.append(f"Showing {stats['flow_paths']} through paths. Stalled and blocked seeds omitted.")

    lines.append(f"Re (length) {stats['reynolds_length']:.3g} · Reference area {stats['reference_area_m2']:.4g} m²")
    if stats["flow_cache_hit"]:
        lines.append("Reused the solved flow field and recalculated paths and loads.")

    if settings.viscous:
        lines.append(f"Viscous snapshot at {stats['flow_time_s']:.4g} s · {stats['time_steps']} steps.")
        lines.append(f"Minimum axial wake speed {stats['wake_min_axial_mps']:.2f} m/s.")
        lines.append(f"Peak RMS axial fluctuation {stats['wake_peak_axial_rms_mps']:.2f} m/s over the last half of the run.")
        lines.append("Short transient. Boundary layers and turbulence are under-resolved.")

        if stats["wake_paths"]:
            lines.append("Amber tracks follow the evolving wake.")
            if stats["flow_paths"]:
                lines.append("Blue lines show the final field.")
        else:
            lines.append("No valid wake tracks remained after the collision check.")
    else:
        lines.append("Potential flow excludes separation and skin friction. Drag can be dominated by grid error.")
        if stats["kutta_elements"]:
            lines.append(f"Span-averaged Kutta condition on {stats['kutta_elements']} element(s).")
        else:
            lines.append("No lifting section identified. Potential flow uses zero circulation.")
            if abs(stats["cd"]) < 1e-4:
                lines.insert(1, "Near-zero potential drag excludes real wake losses. Use viscous mode to explore the wake.")
    
    lines.append(f"Peak cell imbalance {stats['max_cell_imbalance']:.2g} · Mean inlet/outlet mismatch {stats['flux_mismatch']:.2g}.")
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

    def preflight(self, model, settings):
        if self.cp is not None:
            return
        
        from math import prod
        from .potential import SHAPE
        from .viscous import VISCOUS_SHAPE
        from .refinement import estimate_mib, locked_shape

        air = calculate_atmosphere(settings.altitude, settings.speed)
        if air.outside_incompressible_range:
            raise ValueError(f"Mach {air.mach:.3f} exceeds the inlet limit. " f"Use at most {int(air.incompressible_limit_mps)} m/s at this altitude.")
        
        base = VISCOUS_SHAPE if settings.viscous else SHAPE
        shape = locked_shape(settings, base) or base
        estimate = estimate_mib(prod(shape), settings, min(len(model.faces), settings.mesh_detail), 2 if settings.compare_drs else 1)
        
        if estimate > settings.memory_mib:
            raise ValueError(f"Estimated solve memory {estimate} MiB exceeds the budget. " "Reduce detail, disable pairing or raise the budget.")

    def plan_pair(self, models, settings, progress):
        if self.cp is None:
            return prepare_plans(models, settings, progress, self.flow_cache)
        
        return (None, None)

    def run(self, model: MeshModel, settings: TestSettings, progress: Progress, *, plan=None) -> TestResult:
        if settings.speed <= 0:
            raise ValueError("The solver requires positive airflow speed.")

        wind = settings.wind
        atmosphere = calculate_atmosphere(settings.altitude, settings.speed)
        temp = atmosphere.temperature_k
        rho = atmosphere.density_kg_m3
        q = dynamic_pressure(rho, settings.speed)
        times = shear = wake = sample_speed = None

        if self.cp is None:
            sample_speed = np.empty(len(model.faces))
            cp, shear, lines, times, stats, wake = solve_airflow(
                model, settings, atmosphere, progress, self.flow_cache, plan, sample_speed=sample_speed)

            area = model.reference_area or model.projected_area
            facing = np.maximum(-model.face_normals @ wind, 0.0)
            heat = 0.85 * settings.thermal_weight * temp * 0.2 * atmosphere.mach**2
            wall = temp + heat * (0.25 + 0.75 * facing)

            if not np.isfinite(wall).all():
                raise ValueError("Non-finite temperature estimate. Check the thermal weight.")
            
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
        stats.update(dynamic_pressure_pa=q, drag_n=loads.drag_n, lift_n=loads.lift_n, side_force_n=loads.side_force_n)
        stats.update(cd=loads.cd, cl=loads.cl, cy=loads.cy, reference_area_m2=area)
        stats.update(max_pressure_pa=float(pressure.max()), min_cp=float(cp.min()), max_cp=float(cp.max()))

        if not np.isfinite(list(stats.values())).all():
            raise ValueError("Non-finite aerodynamic result. Check scale, geometry and input conditions.")

        if self.cp is None:
            report = model.diagnostics
            stats.update(boundary_edges=report.boundary_edges, non_manifold_edges=report.non_manifold_edges)
            stats.update(inconsistent_edges=report.inconsistent_edges, duplicate_faces=report.duplicate_faces)
            stats["crossings_checked"] = report.crossings is not None
            stats["crossing_pairs"] = report.crossings or 0
            stats["negative_drag"] = bool(loads.cd < -1e-5)
            stats["local_mach_exceeded"] = bool(stats["peak_mach"] > INCOMPRESSIBLE_MACH_LIMIT)
            advice = _flow_advice(stats, settings)
            advice[1:1] = report.warnings
            
        else:
            advice = ["Verification only. Cp values were supplied.", "Wall temperature and airflow are not calculated."]

        result = TestResult(model, settings, pressure, cp, wall, lines, stats, advice, solver=self.name, atmosphere=atmosphere)
        result.streamline_times_s = times
        result.wake = wake
        result.sample_speed_mps = sample_speed
        result.shear_pa = None if shear is None else q * shear
        return result
