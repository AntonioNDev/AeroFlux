import math

from dataclasses import dataclass, field
from numbers import Integral, Real
from .pipeline import TestSettings
from .mesh import MeshModel
from .drs import OPEN_ANGLE
from .diagnostics import MeshDiagnostics


@dataclass(slots=True)
class ReadinessReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def can_run(self) -> bool:
        return not self.errors

def validate_number(value, name, minimum=None, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Real):
        return [f"{name} must be a number."]
    
    try:
        if not math.isfinite(value):
            return [f"{name} must be finite."]
    except OverflowError:
        return [f"{name} is outside the numeric range."]

    if minimum is not None and value < minimum:
        return [f"{name} must be >= {minimum}."]
    if maximum is not None and value > maximum:
        return [f"{name} must be <= {maximum}."]
    
    return []

def validate_settings(settings: TestSettings) -> ReadinessReport:
    from .atmosphere import EARTH_RADIUS_M, MAX_GEOPOTENTIAL_ALTITUDE_M
    from .refinement import TARGETS, locked_shape
    from .potential import SHAPE
    from .viscous import VISCOUS_SHAPE

    report = ReadinessReport()
    limit = EARTH_RADIUS_M * MAX_GEOPOTENTIAL_ALTITUDE_M / (EARTH_RADIUS_M - MAX_GEOPOTENTIAL_ALTITUDE_M)
    report.errors.extend(validate_number(settings.altitude, "Altitude", 0, limit))
    report.errors.extend(validate_number(settings.angle_of_attack, "Angle of attack"))
    report.errors.extend(validate_number(settings.sideslip, "Sideslip"))
    report.errors.extend(validate_number(settings.turbulence, "Turbulence trail length", 0))
    report.errors.extend(validate_number(settings.thermal_weight, "Thermal weight", 0))
    report.errors.extend(validate_number(settings.drs_opening, "DRS opening", 0, OPEN_ANGLE))

    for value, name in [(settings.speed, "Airspeed"), (settings.model_length, "Model length")]:
        issues = validate_number(value, name)
        if not issues and value <= 0:
            issues.append(f"{name} must be greater than zero.")
        report.errors.extend(issues)

    for value, name in [(settings.mesh_detail, "Mesh detail"), (settings.line_count, "Line count")]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
            report.errors.append(f"{name} must be a positive integer.")

    if not isinstance(settings.grid_quality, str) or settings.grid_quality not in TARGETS:
        report.errors.append("Select Fixed, Fast, Balanced or Precision flow grid.")
    elif not isinstance(settings.grid_lock, str):
        report.errors.append("Invalid grid lock.")

    else:
        try:
            locked_shape(settings, VISCOUS_SHAPE if settings.viscous is True else SHAPE)
        except ValueError as exc:
            report.errors.append(str(exc))

    if type(settings.memory_mib) is not int or not 128 <= settings.memory_mib <= 4096:
        report.errors.append("Grid memory budget must be 128–4096 MiB.")
    if isinstance(settings.line_count, Integral) and settings.line_count > 32:
        report.errors.append("Line count cannot exceed 32 per side.")
    if not isinstance(settings.compare_drs, bool):
        report.errors.append("DRS comparison must be on or off.")
    if not isinstance(settings.viscous, bool):
        report.errors.append("Viscous mode must be on or off.")
        
    return report

def validate_geometry(model: MeshModel, diagnostics: MeshDiagnostics | None = None) -> ReadinessReport:
    report = ReadinessReport()

    if not isinstance(model, MeshModel):
        report.errors.append("A valid MeshModel must be loaded.")
        return report

    if diagnostics is None:
        diagnostics = model.diagnostics

    report.warnings.extend(diagnostics.warnings)

    if diagnostics.connected_components > 1 and model.flap_indices is None:
        report.warnings.append(f"Mesh contains {diagnostics.connected_components} disconnected components.")

    return report

def check_readiness(model: MeshModel, settings: TestSettings, diagnostics: MeshDiagnostics | None = None) -> ReadinessReport:
    settings_report = validate_settings(settings)
    geometry_report = validate_geometry(model, diagnostics)

    return ReadinessReport(
        errors=settings_report.errors + geometry_report.errors,
        warnings=settings_report.warnings + geometry_report.warnings,
    )
