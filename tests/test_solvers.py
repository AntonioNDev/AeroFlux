import numpy as np
import pytest
from formulas.atmosphere import calculate_atmosphere
from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings as SimulationSettings, run_test
from formulas.prescribed_solver import PrescribedCpSolver
from formulas.provenance import result_provenance
from rendering.scene import SceneView
from types import SimpleNamespace


# Prescribed pressure verification
def make_triangle():
    return MeshModel(vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), faces=np.array([[0, 1, 2]]))

def progress(value, message):
    pass

def test_prescribed_solver_calculates_aerodynamic_loads():
    model = make_triangle()
    settings = SimulationSettings(speed=20.0, altitude=0.0, angle_of_attack=90.0)
    solver = PrescribedCpSolver(cp=np.array([-1.0]), reference_area_m2=0.5)
    result = solver.run(model, settings, progress)
    
    assert result.summary['drag_n'] == pytest.approx(122.5, rel=0.001)
    assert result.summary['cd'] == pytest.approx(1.0)
    assert result.summary['lift_n'] == pytest.approx(0.0, abs=1e-10)
    assert result.pressure.shape == (1,)
    assert result.cp.shape == (1,)
    assert result.streamlines.shape == (0, 0, 3)


def test_prescribed_solver_rejects_wrong_cp_shape():
    solver = PrescribedCpSolver(cp=np.array([0.2, 0.5]), reference_area_m2=0.5)
   
    with pytest.raises(ValueError, match='Cp array'):
        solver.run(make_triangle(), SimulationSettings(speed=20.0), progress)


def test_prescribed_solver_rejects_zero_speed():
    solver = PrescribedCpSolver(cp=np.array([-1.0]), reference_area_m2=0.5)
   
    with pytest.raises(ValueError, match='positive airflow speed'):
        solver.run(make_triangle(), SimulationSettings(speed=0.0), progress)


# Solver contracts and flow orientations

@pytest.mark.parametrize('angle_of_attack,sideslip', [
    (0.0, 0.0),
    (45.0, 0.0),
    (90.0, 0.0),
    (-90.0, 0.0),
    (0.0, 90.0),
])
def test_prescribed_solver_supports_flow_orientations(angle_of_attack, sideslip):
    model = MeshModel.demo()
    settings = SimulationSettings(speed=100.0, angle_of_attack=angle_of_attack, sideslip=sideslip)
    solver = PrescribedCpSolver(cp=np.zeros(len(model.faces)), reference_area_m2=1.0)
    result = solver.run(model, settings, lambda value, message: None)
    
    for key in ('drag_n', 'lift_n', 'side_force_n', 'cd', 'cl', 'cy'):
        assert np.isfinite(result.summary[key])
        assert result.summary[key] == pytest.approx(0.0, abs=1e-08)


def test_prescribed_solver_reports_its_limitations():
    model = MeshModel.demo()
    solver = PrescribedCpSolver(cp=np.zeros(len(model.faces)), reference_area_m2=1.0)
    result = solver.run(model, SimulationSettings(speed=100.0), lambda value, message: None)
    
    assert solver.name == "prescribed-cp-V1"
    assert result.streamlines.size == 0
    assert any(('supplied' in msg.lower() for msg in result.advice))
    assert any(('not calculated' in msg.lower() for msg in result.advice))


def test_surface_cp_solver_returns_estimates_and_flow():
    model = MeshModel.demo()
    settings = SimulationSettings(speed=100.0, altitude=1000.0, angle_of_attack=0.0)
    result = run_test(solver=PrescribedCpSolver(), model=model, settings=settings, progress=lambda value, message: None)
   
    assert result.solver == PrescribedCpSolver.estimate_name
    assert result.pressure.shape == (len(result.model.faces),)
    assert result.cp.shape == (len(result.model.faces),)
    assert result.wall_temperature.shape == (len(result.model.faces),)
    assert result.streamlines.ndim == 3
    assert result.streamlines.shape[0] > 0
    assert result.streamlines.shape[2] == 3
    assert np.all(np.isfinite(result.pressure))
    assert np.all(np.isfinite(result.streamlines))


# Pressure loads on a multi-face geometry

def test_prescribed_pressure_load_on_demo_mesh():
    """Verify pressure loads on a multi-face demo mesh."""
    model = MeshModel.demo()
    settings = SimulationSettings(speed=100.0, altitude=1000.0, angle_of_attack=0.0)
    cp = np.zeros(len(model.faces))
    face_index = int(np.argmax(np.abs(model.face_normals @ settings.wind)))
    cp[face_index] = -0.5
    solver = PrescribedCpSolver(cp=cp, reference_area_m2=1.0)
    result = solver.run(model, settings, progress)
   
    assert len(result.pressure) == len(model.faces)
    assert len(result.cp) == len(model.faces)
    assert np.all(np.isfinite(result.pressure))
    assert np.isfinite(result.summary['drag_n'])
    assert np.isfinite(result.summary['lift_n'])
    assert np.isfinite(result.summary['cd'])
    atmosphere = calculate_atmosphere(settings.altitude, settings.speed)
    q = 0.5 * atmosphere.density_kg_m3 * settings.speed ** 2
    expected_force = -cp[face_index] * q * model.face_areas[face_index] * model.face_normals[face_index]
    expected_drag = np.dot(expected_force, settings.wind)
    assert result.summary['drag_n'] == pytest.approx(expected_drag)


# Verification solver provenance

def test_prescribed_solver_stays_verification_only():
    model = MeshModel.demo()
    result = run_test(PrescribedCpSolver(np.zeros(len(model.faces)), 1.0), model, SimulationSettings(), lambda *_: None)
    
    assert result_provenance(result)['validation_status'] == 'verification_only'
    assert result.streamlines.size == 0
    assert not SceneView.has_flow.fget(SimpleNamespace(result=result))
