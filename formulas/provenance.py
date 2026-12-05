from .placeholder import PlaceholderSolver
from .prescribed_solver import PrescribedCpSolver


def result_provenance(result):
    if result.solver == PlaceholderSolver.name:
        return {
            "solver": result.solver,
            "validation_status": "unvalidated_preview",
            "notice": "Preview mode | Non-CFD estimates",
            "surface_fields": (
                "Heuristic pressure, Cp and wall temperature"
            ),
            "flow_fields": (
                "Illustrative streamlines around an approximate sphere"
            ),
            "atmospheric_reference": (
                "ISA model and thermal references from pipeline"
            ),
        }

    if result.solver == PrescribedCpSolver.name:
        return {
            "solver": result.solver,
            "validation_status": "verification_only",
            "notice": (
                "Verification only | Supplied Cp, not a CFD solution"
            ),
            "surface_fields": (
                "Pressure from supplied Cp; wall temperature not solved"
            ),
            "flow_fields": "Not calculated",
            "atmospheric_reference": (
                "ISA model and thermal references from pipeline"
            ),
        }

    return {
        "solver": result.solver,
        "validation_status": "not_established",
        "notice": "Physical validation not established",
        "surface_fields": "Solver-dependent",
        "flow_fields": "Solver-dependent",
        "atmospheric_reference": (
            "Pipeline reference calculations when available"
        ),
    }