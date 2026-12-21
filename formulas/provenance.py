from .atmosphere import INCOMPRESSIBLE_MACH_LIMIT
from .prescribed_solver import PrescribedCpSolver


def result_provenance(result):
    if result.solver == PrescribedCpSolver.estimate_name:
        if result.settings.viscous:
            method = "Transient 3D Navier-Stokes · Smagorinsky"
            fields = "Projection pressure, near-wall shear estimate, incidence-based wall temperature"
            paths = "Streamlines of the final snapshot. Coarse grid with subgrid eddy viscosity."
        else:
            method = "3D potential flow"
            fields = "Bernoulli pressure from near-wall tangential velocity, incidence-based wall temperature"
            paths = "Steady slip flow with finite-span wake sheets on detected lifting surfaces."

        if result.is_drs:
            method += f" · DRS {result.settings.drs_opening:g}°"
        return {
            "solver": result.solver,
            "validation_status": "unvalidated_preview",
            "notice": f"{method} | Mach ≤ {INCOMPRESSIBLE_MACH_LIMIT:.2f} | Unvalidated",
            "surface_fields": fields,
            "flow_fields": paths,
            "atmospheric_reference": "ISA model and thermal references from pipeline",
        }

    if result.solver == PrescribedCpSolver.name:
        return {
            "solver": result.solver,
            "validation_status": "verification_only",
            "notice": "Verification only | Supplied Cp, not a CFD solution",
            "surface_fields": "Pressure from supplied Cp; wall temperature not solved",
            "flow_fields": "Not calculated",
            "atmospheric_reference": "ISA model and thermal references from pipeline",
        }

    return {
        "solver": result.solver,
        "validation_status": "not_established",
        "notice": "Physical validation not established",
        "surface_fields": "Solver-dependent",
        "flow_fields": "Solver-dependent",
        "atmospheric_reference": "Pipeline reference calculations when available",
    }
