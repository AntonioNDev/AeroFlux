from . import __version__
from .atmosphere import INCOMPRESSIBLE_MACH_LIMIT
from .diagnostics import quality_flags, assessment
from .prescribed_solver import PrescribedCpSolver


def result_provenance(result):
    if result.solver == PrescribedCpSolver.estimate_name:
        if result.settings.viscous:
            method = "Viscous · Smagorinsky"
            fields = "Projection pressure, near-wall shear estimate, incidence-based wall temperature"
            paths = "Final-field streamlines and transient wake pathlines. Zero-circulation start, coarse grid."
        else:
            method = "3D potential flow"
            fields = "Bernoulli pressure from near-wall tangential velocity, incidence-based wall temperature"
            paths = "Steady slip flow with finite-span wake sheets on detected lifting surfaces."

        if result.is_drs:
            method += f" · DRS {result.settings.drs_opening:g}°"
        metadata = {
            "solver": result.solver,
            "version": __version__,
            "geometry_id": result.geometry_id or "unknown",
            "validation_status": "unvalidated_preview",
            "quality_flags": quality_flags(result.summary),
            "assessment": assessment(result.summary),
            "notice": f"{method} | Inlet Mach ≤ {INCOMPRESSIBLE_MACH_LIMIT:.2f} | Unvalidated",
            "surface_fields": fields,
            "area_basis": "Largest one-sided body-axis projection of the original mesh, including overlapping surfaces",
            "flow_fields": paths,
            "atmospheric_reference": "ISA model and thermal references from pipeline",
        }

        if result.closed_result is not None:
            metadata["closed_assessment"] = assessment(result.closed_result.summary)
            metadata["closed_quality_flags"] = quality_flags(result.closed_result.summary)
        return metadata

    if result.solver == PrescribedCpSolver.name:
        return {
            "solver": result.solver,
            "version": __version__,
            "geometry_id": result.geometry_id or "unknown",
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
