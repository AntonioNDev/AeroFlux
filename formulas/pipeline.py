from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, replace
from .atmosphere import AtmosphereState, calculate_atmosphere
from .thermal import calculate_thermal_references
from math import cos, radians, sin
from threading import Lock
from time import perf_counter
from typing import Callable

import numpy as np

from .mesh import MeshModel
from .drs import OPEN_ANGLE, compare_loads, prepare_geometry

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
    if not settings.compare_drs:
        return _run_once(solver, model, settings, progress, advisor, prepared_cache)
    if not isinstance(model, MeshModel) or model.flap_indices is None or settings.drs_opening <= 0:
        raise ValueError("Select the DRS wing and an opening above 0° for comparison.")

    baseline = replace(settings, drs_opening=0, compare_drs=False)
    fractions = [0.0, 0.0]
    lock = Lock()

    def solve(index, label, pose):
        def report(value, message):
            with lock:
                fractions[index] = value
                progress(sum(fractions) / 2, f"{label} · {message}")

        return _run_once(solver, model, pose, report, advisor, prepared_cache)

    started = perf_counter()
    if run_pair is not None and solver.parallel_drs and advisor is None:
        closed, result = run_pair(lambda: solve(0, "Closed", baseline), lambda: solve(1, "Selected", settings))
    else:
        closed = solve(0, "Closed", baseline)
        result = solve(1, "Selected", settings)

    result.closed_result = closed
    result.elapsed = perf_counter() - started
    result.summary["elapsed_s"] = result.elapsed
    compare_loads(result, closed)
    return result


def _run_once(solver, model, settings, progress, advisor, prepared_cache):
    from .readiness import validate_settings
    
    readiness = validate_settings(settings)

    if not readiness.can_run:
        raise ValueError("Invalid simulation configuration:\n"
                        + "\n".join(readiness.errors))

    if not isinstance(model, MeshModel):
        raise ValueError("A valid MeshModel must be loaded.")

    atmosphere = calculate_atmosphere(altitude_m=settings.altitude, speed_mps=settings.speed)
    
    progress(0.03, "Preparing mesh")
    if prepared_cache is None:
        prepared = prepare_geometry(model, settings.model_length, settings.mesh_detail, settings.drs_opening)
    else:
        prepared = prepared_cache.prepare(model, settings.model_length, settings.mesh_detail, settings.drs_opening)

    started = perf_counter()

    result = solver.run(prepared, settings, progress)
    result.atmosphere = atmosphere
    result.original_face_count = len(model.faces)
    result.is_drs = model.flap_indices is not None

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

    if advisor is not None:
        progress(0.93, "Asking advisor")
        result.advice = list(advisor.advise(result))
    return result
