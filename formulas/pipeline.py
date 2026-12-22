from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from .atmosphere import AtmosphereState, calculate_atmosphere
from .thermal import calculate_thermal_references
from math import cos, radians, sin
from hashlib import blake2b
from threading import Lock
from time import perf_counter
from typing import Callable

import numpy as np

from .mesh import MeshModel
from .drs import OPEN_ANGLE, compare_loads
from .mesh_cache import prepare_geometry

Progress = Callable[[float, str], None]

@dataclass(frozen=True)
class TestSettings:
    speed: float = 70.0          # m/s
    altitude: float = 0.0         # m
    angle_of_attack: float = 0.0  # deg
    sideslip: float = 0.0         # deg
    turbulence: float = 1.0       # visual trail length
    thermal_weight: float = 1.0   # weight, 1 = nominal
    model_length: float = 4.0     # m, longest side of the model
    mesh_detail: int = 1200       # face budget for the tested mesh
    line_count: int = 7           # streamline seeds per side, lines = n * n

    drs_opening: float = OPEN_ANGLE
    viscous: bool = False
    compare_drs: bool = False
    grid_quality: str = "Balanced"
    memory_mib: int = 1024
    grid_lock: str = "auto"

    @property
    def wind(self) -> np.ndarray:
        a, b = radians(self.angle_of_attack), radians(self.sideslip)
        return np.array([cos(a) * cos(b), sin(b), sin(a) * cos(b)])

    def as_dict(self) -> dict:
        return asdict(self)

@dataclass
class TestResult:
    model: MeshModel
    settings: TestSettings
    pressure: np.ndarray           # per face, Pa
    cp: np.ndarray                 # per face
    wall_temperature: np.ndarray   # per face, K
    streamlines: np.ndarray        # (lines, steps, 3)
    summary: dict[str, float] = field(default_factory=dict)
    advice: list[str] = field(default_factory=list)
    solver: str = ""
    elapsed: float = 0.0

    atmosphere: AtmosphereState | None = None # atmospheric conditions used for this simulation
    original_face_count: int | None = None
    streamline_times_s: np.ndarray | None = None
    is_drs: bool = False
    shear_pa: np.ndarray | None = None
    closed_result: TestResult | None = None
    wake: dict[str, np.ndarray] | None = None
    geometry_id: str = ""
    sample_speed_mps: np.ndarray | None = None

    @property
    def mesh_counts(self) -> dict:
        return {
            "original_faces": self.original_face_count,
            "target_faces": self.settings.mesh_detail,
            "actual_faces": len(self.model.faces),
        }
    
class Solver(ABC):
    """Subclass this in formulas/ and hand it to App in main.py."""

    name = "solver"
    parallel_drs = False

    @abstractmethod
    def run(self, model: MeshModel, settings: TestSettings, progress: Progress) -> TestResult:
        ...

def run_test(solver: Solver, model: MeshModel, settings: TestSettings, progress: Progress, advisor=None, prepared_cache=None, *, run_pair=None) -> TestResult:
    from .readiness import validate_settings

    readiness = validate_settings(settings)
    if not readiness.can_run:
        raise ValueError("Invalid simulation configuration:\n" + "\n".join(readiness.errors))
    
    if not isinstance(model, MeshModel):
        raise ValueError("A valid MeshModel must be loaded.")

    if hasattr(solver, "preflight"):
        solver.preflight(model, settings)

    if not settings.compare_drs:
        return _run_once(solver, model, settings, progress, advisor, prepared_cache)
    
    if model.flap_indices is None or settings.drs_opening <= 0:
        raise ValueError("Select the DRS wing and an opening above 0° for comparison.")

    baseline = replace(settings, drs_opening=0, compare_drs=False)
    started = perf_counter()
    progress(0.03, "Preparing both poses")
    models = [_prepare(model, pose, prepared_cache) for pose in (baseline, settings)]
    plans = solver.plan_pair(models, settings, progress) if hasattr(solver, "plan_pair") else (None, None)
    fractions = [0.07, 0.07]
    lock = Lock()

    def solve(index, label, pose):
        def report(value, message):
            with lock:
                fractions[index] = value
                progress(sum(fractions) / 2, f"{label} · {message}")

        return _run_once(solver, model, pose, report, advisor, prepared_cache, prepared=models[index], plan=plans[index])

    if run_pair is not None and solver.parallel_drs and advisor is None:
        closed, result = run_pair(lambda: solve(0, "Closed", baseline), lambda: solve(1, "Selected", settings))
    
    else:
        closed = solve(0, "Closed", baseline)
        result = solve(1, "Selected", settings)

    result.closed_result = closed
    result.elapsed = perf_counter() - started
    result.summary["elapsed_s"] = result.elapsed
    compare_loads(result, closed)
    validate_result(result)
    return result


def _prepare(model, settings, prepared_cache):
    prepare = prepare_geometry if prepared_cache is None else prepared_cache.prepare
    return prepare(model, settings.model_length, settings.mesh_detail, settings.drs_opening)


def _run_once(solver, model, settings, progress, advisor, prepared_cache, *, prepared=None, plan=None):
    atmosphere = calculate_atmosphere(altitude_m=settings.altitude, speed_mps=settings.speed)
    started = perf_counter()

    if prepared is None:
        progress(0.03, "Preparing mesh")
        prepared = _prepare(model, settings, prepared_cache)

    result = (solver.run(prepared, settings, progress) if plan is None else solver.run(prepared, settings, progress, plan=plan))
    result.atmosphere = atmosphere
    result.original_face_count = len(model.faces)
    result.is_drs = model.flap_indices is not None

    fingerprint = blake2b(digest_size=16)
    fingerprint.update(np.ascontiguousarray(model.vertices, dtype="<f8"))
    fingerprint.update(np.ascontiguousarray(model.faces, dtype="<i8"))

    result.geometry_id = fingerprint.hexdigest()
    result.elapsed = perf_counter() - started
    result.solver = solver.name

    thermal_references = calculate_thermal_references(atmosphere)

    result.summary.update(thermal_references)
    result.summary["elapsed_s"] = result.elapsed
    result.summary["mach"] = atmosphere.mach
    result.summary["air_density_kg_m3"] = atmosphere.density_kg_m3
    result.summary["ambient_pressure_pa"] = atmosphere.pressure_pa
    result.summary["ambient_temperature_k"] = atmosphere.temperature_k
    result.summary["speed_of_sound_mps"] = atmosphere.speed_of_sound_mps

    validate_result(result)
    if advisor is not None:
        progress(0.93, "Asking advisor")
        result.advice = list(advisor.advise(result))

    return result


def validate_result(result):
    """Enforce result shape and finiteness at the pipeline and export boundaries."""
    count = len(result.model.faces)
    for key in ("cp", "pressure", "wall_temperature"):
        values = getattr(result, key)

        if np.shape(values) != (count,) or not np.isfinite(values).all():
            raise ValueError(f"Invalid {key} values. Expected one finite value per face.")
        
    if result.sample_speed_mps is not None:
        speed = result.sample_speed_mps
        if speed.shape != (count,) or not np.isfinite(speed).all() or (speed < 0).any():
            raise ValueError("Invalid near-surface speed samples.")
        
    if result.shear_pa is not None and result.shear_pa.shape != (count, 3):
        raise ValueError("Invalid wall shear dimensions.")
    
    if result.streamlines.ndim != 3 or result.streamlines.shape[-1] != 3:
        raise ValueError("Invalid streamline dimensions.")
    
    if result.streamline_times_s is not None and result.streamline_times_s.shape != result.streamlines.shape[:2]:
        raise ValueError("Streamline times do not match the path samples.")
    
    arrays = [result.streamlines, result.streamline_times_s, result.shear_pa, *(result.wake or {}).values()]
    if any(a is not None and not np.isfinite(a).all() for a in arrays):
        raise ValueError("Non-finite flow or surface data.")
    
    for key, value in result.summary.items():
        if not isinstance(value, (int, float, np.integer, np.floating, np.bool_)):
            raise TypeError(f"Summary entry {key} must be a numeric scalar.")
        
        if not np.isfinite(value):
            raise ValueError(f"Non-finite result for {key}.")
