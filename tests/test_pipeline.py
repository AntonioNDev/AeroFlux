import numpy as np
import pytest
from formulas.mesh import MeshModel
from formulas.pipeline import (
    Solver,
    TestResult as SimulationResults,
    TestSettings as SimulationSettings,
    run_test,
)
from formulas.prescribed_solver import PrescribedCpSolver
from formulas.readiness import check_readiness, validate_geometry, validate_settings
from formulas.thermal import adiabatic_wall_temperature, recovery_factor, stagnation_temperature


# Configuration and geometry readiness

def test_default_settings_are_valid():
    report = validate_settings(SimulationSettings())
    assert report.can_run
    assert report.errors == []


@pytest.mark.parametrize("changes,label", [
    ({"speed": -50}, "Airspeed"), ({"model_length": 0}, "Model length"),
    ({"mesh_detail": -10}, "Mesh detail"), ({"line_count": 0}, "Line count"),
    ({"angle_of_attack": np.nan}, "Angle of attack"), ({"altitude": -1}, "Altitude"),
    ({"altitude": 30000}, "Altitude"), ({"speed": np.inf}, "Airspeed"),
    ({"line_count": 2.5}, "Line count"), ({"turbulence": -1}, "Turbulence"),
    ({"thermal_weight": -1}, "Thermal weight"), ({"sideslip": np.inf}, "Sideslip"),
])
def test_invalid_settings(changes, label):
    report = validate_settings(SimulationSettings(**changes))
    assert not report.can_run
    assert any(label.lower() in error.lower() for error in report.errors)


def test_multiple_invalid_settings():
    settings = SimulationSettings(speed=-20.0, model_length=0.0, line_count=-3)
    report = validate_settings(settings)
    assert len(report.errors) == 3
    assert not report.can_run


def test_missing_geometry_is_rejected():
    report = validate_geometry(None)
    assert not report.can_run
    assert report.errors


def test_open_geometry_produces_warning():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    model = MeshModel(vertices, [[0, 1, 2]])
    report = validate_geometry(model)
    assert report.can_run
    assert any(('boundary' in warning.lower() for warning in report.warnings))


def test_readiness_combines_errors_and_warnings():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    model = MeshModel(vertices, [[0, 1, 2]])
    settings = SimulationSettings(speed=-10.0)
    report = check_readiness(model, settings)
    assert not report.can_run
    assert report.errors
    assert report.warnings


# Reject invalid requests before running a solver

class TrackingSolver(Solver):
    name = 'tracking'

    def __init__(self):
        self.called = False

    def run(self, model, settings, progress):
        self.called = True
        return None


def test_pipeline_rejects_invalid_settings():
    solver = TrackingSolver()
    model = MeshModel.demo()
    settings = SimulationSettings(speed=-100.0)
    with pytest.raises(ValueError, match='Airspeed'):
        run_test(solver, model, settings, lambda fraction, message: None)
    assert not solver.called


def test_pipeline_rejects_missing_mesh():
    solver = TrackingSolver()
    settings = SimulationSettings()
    with pytest.raises(ValueError, match='MeshModel'):
        run_test(solver, None, settings, lambda fraction, message: None)
    assert not solver.called


# Atmospheric references independent of solver

class AtmosphereTestSolver(Solver):
    name = 'atmosphere-test-solver'

    def run(self, model, settings, progress):
        count = len(model.faces)
        return SimulationResults(
            model=model, settings=settings, pressure=np.zeros(count), cp=np.zeros(count),
            wall_temperature=np.zeros(count), streamlines=np.empty((0, 0, 3)),
        )


def test_pipeline_attaches_atmosphere():
    model = MeshModel.demo()
    settings = SimulationSettings(altitude=3000.0, speed=100.0)
    result = run_test(solver=AtmosphereTestSolver(), model=model, settings=settings, progress=lambda value, message: None)
    assert result.atmosphere is not None
    assert result.atmosphere.altitude_m == 3000.0
    assert result.atmosphere.temperature_k == pytest.approx(268.7, abs=0.1)
    assert result.summary['mach'] == pytest.approx(result.atmosphere.mach)
    assert result.summary['air_density_kg_m3'] == pytest.approx(result.atmosphere.density_kg_m3)
    assert result.summary['ambient_pressure_pa'] == pytest.approx(result.atmosphere.pressure_pa)


def test_pipeline_uses_selected_speed():
    model = MeshModel.demo()
    result_slow = run_test(AtmosphereTestSolver(), model, SimulationSettings(speed=100.0), lambda value, message: None)
    result_fast = run_test(AtmosphereTestSolver(), model, SimulationSettings(speed=200.0), lambda value, message: None)
    assert result_fast.atmosphere.mach == pytest.approx(2.0 * result_slow.atmosphere.mach)
    assert result_fast.atmosphere.density_kg_m3 == pytest.approx(result_slow.atmosphere.density_kg_m3)


# Thermal references in completed results

def test_pipeline_includes_thermal_references():
    model = MeshModel.demo()
    settings = SimulationSettings(speed=200.0, altitude=1000.0, model_length=4.0, mesh_detail=1200)
    prepared = model.scaled_to(settings.model_length).simplified(settings.mesh_detail)
    cp = np.zeros(len(prepared.faces))
    solver = PrescribedCpSolver(cp=cp, reference_area_m2=1.0)
    result = run_test(solver=solver, model=model, settings=settings, progress=lambda fraction, message: None)
    atmosphere = result.atmosphere
    assert atmosphere is not None
    expected_stagnation = stagnation_temperature(atmosphere.temperature_k, atmosphere.mach)
    assert result.summary['stagnation_temperature_k'] == pytest.approx(expected_stagnation)
    expected_recovery = recovery_factor(0.71, 'turbulent')
    assert result.summary['recovery_factor'] == pytest.approx(expected_recovery)
    expected_wall_reference = adiabatic_wall_temperature(atmosphere.temperature_k, atmosphere.mach, expected_recovery)
    assert result.summary['adiabatic_wall_reference_k'] == pytest.approx(expected_wall_reference)


# Prescribed solver integration

def progress(value, message):
    pass


def test_prescribed_solver_pipeline():
    """Verify integration with run_test()."""
    model = MeshModel.demo()
    settings = SimulationSettings(speed=120.0, altitude=2000.0, model_length=4.0, mesh_detail=1200)
    prepared = model.scaled_to(settings.model_length).simplified(settings.mesh_detail)
    cp = np.zeros(len(prepared.faces))
    solver = PrescribedCpSolver(cp=cp, reference_area_m2=1.0)
    result = run_test(solver=solver, model=model, settings=settings, progress=progress)
    assert result.solver == solver.name
    assert len(result.pressure) == len(result.model.faces)
    assert len(result.cp) == len(result.model.faces)
    assert result.summary['drag_n'] == pytest.approx(0.0, abs=1e-08)
    assert result.summary['lift_n'] == pytest.approx(0.0, abs=1e-08)
    assert result.summary['cd'] == pytest.approx(0.0, abs=1e-08)
    assert result.elapsed >= 0.0


# Preview atmospheric consistency

def test_preview_uses_pipeline_atmosphere(preview):
    atmosphere = preview.atmosphere
    q = 0.5 * atmosphere.density_kg_m3 * preview.settings.speed**2
    np.testing.assert_allclose(preview.pressure, atmosphere.pressure_pa + q * preview.cp)
    assert preview.summary["mach"] == pytest.approx(atmosphere.mach)


def test_prepared_mesh_reused_for_flight_conditions(monkeypatch):
    from dataclasses import replace
    from formulas.mesh_cache import MeshCache
    from formulas.placeholder import PlaceholderSolver

    model = MeshModel.demo()
    cache = MeshCache()
    calls = []
    original = MeshModel.scaled_to

    def scale(self, length):
        calls.append(length)
        return original(self, length)

    monkeypatch.setattr(MeshModel, "scaled_to", scale)
    settings = SimulationSettings(mesh_detail=len(model.faces))
    solver = PlaceholderSolver()
    first = run_test(solver, model, settings, lambda *_: None, prepared_cache=cache)
    second = run_test(solver, model, replace(settings, speed=300), lambda *_: None, prepared_cache=cache)

    assert first.model is second.model
    assert len(calls) == 1
    assert cache.hits == 1
    assert first.summary["mach"] != second.summary["mach"]

    run_test(solver, model, replace(settings, model_length=7), lambda *_: None, prepared_cache=cache)
    assert len(calls) == 2

    cache.clear()
    run_test(solver, model, settings, lambda *_: None, prepared_cache=cache)
    assert len(calls) == 3
