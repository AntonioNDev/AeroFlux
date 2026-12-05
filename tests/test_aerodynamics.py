import numpy as np
import pytest
from formulas.atmosphere import calculate_atmosphere
from formulas.forces import calculate_aerodynamic_loads, integrate_pressure_forces
from formulas.mesh import MeshModel
from formulas.pressure import cp_from_pressure, dynamic_pressure, pressure_from_cp

# Pressure and coefficient conversions
def test_dynamic_pressure():
    q = dynamic_pressure(1.225, 20.0)
    assert q == pytest.approx(245.0)

def test_pressure_from_cp():
    pressure = pressure_from_cp(cp=np.array([1.0, 0.0, -1.0]), ambient_pressure_pa=101325.0, density_kg_m3=1.225, speed_mps=20.0)
    np.testing.assert_allclose(pressure, [101570.0, 101325.0, 101080.0])

def test_pressure_cp_roundtrip():
    original_cp = np.array([-0.5, 0.0, 0.8])
    pressure = pressure_from_cp(original_cp, 101325.0, 1.225, 20.0)
    recovered_cp = cp_from_pressure(pressure, 101325.0, 1.225, 20.0)
    np.testing.assert_allclose(recovered_cp, original_cp, atol=1e-12)

def test_cp_undefined_at_zero_speed():
    with pytest.raises(ValueError):
        cp_from_pressure(np.array([101325.0]), 101325.0, 1.225, 0.0)

def test_zero_speed_produces_ambient_pressure():
    pressure = pressure_from_cp(np.array([-1.0, 0.0, 1.0]), 101325.0, 1.225, 0.0)
    np.testing.assert_allclose(pressure, np.full(3, 101325.0))

# Surface forces and wind-axis projections
def test_pressure_force_on_single_triangle():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    model = MeshModel(vertices, faces)
    result = integrate_pressure_forces(model=model, pressure_pa=np.array([110.0]), ambient_pressure_pa=100.0)
    np.testing.assert_allclose(result.total_force_n, [0.0, 0.0, -5.0], atol=1e-12)

def test_uniform_pressure_on_closed_tetrahedron():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    model = MeshModel(vertices, faces)
    result = integrate_pressure_forces(model=model, pressure_pa=np.full(4, 120000.0), ambient_pressure_pa=101325.0)
    np.testing.assert_allclose(result.total_force_n, np.zeros(3), atol=1e-09)


def test_invalid_pressure_array():
    model = MeshModel.demo()
    with pytest.raises(ValueError):
        integrate_pressure_forces(model, pressure_pa=np.array([100.0]), ambient_pressure_pa=101325.0)


def test_nonfinite_pressure():
    model = MeshModel.demo()
    pressure = np.full(len(model.faces), 101325.0)
    pressure[0] = np.nan
    with pytest.raises(ValueError):
        integrate_pressure_forces(model, pressure, ambient_pressure_pa=101325.0)

def test_drag_and_lift_projection():
    result = calculate_aerodynamic_loads(
        total_force_n=np.array([100.0, 0.0, 50.0]), flow_direction=np.array([1.0, 0.0, 0.0]),
        density_kg_m3=1.225, speed_mps=20.0, reference_area_m2=2.0,
    )
    assert result.drag_n == pytest.approx(100.0)
    assert result.lift_n == pytest.approx(50.0)
    assert result.side_force_n == pytest.approx(0.0)
    assert result.cd == pytest.approx(100.0 / 490.0)
    assert result.cl == pytest.approx(50.0 / 490.0)

def test_rotated_flow_direction():
    result = calculate_aerodynamic_loads(
        total_force_n=np.array([0.0, 100.0, 0.0]), flow_direction=np.array([0.0, 1.0, 0.0]),
        density_kg_m3=1.225, speed_mps=20.0, reference_area_m2=2.0,
    )
    assert result.drag_n == pytest.approx(100.0)
    assert result.lift_n == pytest.approx(0.0)

def test_invalid_reference_area():
    with pytest.raises(ValueError):
        calculate_aerodynamic_loads(
            total_force_n=np.array([100.0, 0.0, 0.0]), flow_direction=np.array([1.0, 0.0, 0.0]),
            density_kg_m3=1.225, speed_mps=20.0, reference_area_m2=0.0,
        )

def test_parallel_reference_up():
    with pytest.raises(ValueError):
        calculate_aerodynamic_loads(
            total_force_n=np.array([100.0, 0.0, 0.0]), flow_direction=np.array([1.0, 0.0, 0.0]),
            density_kg_m3=1.225, speed_mps=20.0, reference_area_m2=2.0,
            reference_up=np.array([1.0, 0.0, 0.0]),
        )

# Analytical pressure-load benchmarks
def make_test_triangle():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]])
    return MeshModel(vertices, faces)

def test_complete_aerodynamic_calculation():
    model = make_test_triangle()
    atmosphere = calculate_atmosphere(altitude_m=0.0, speed_mps=20.0)
    cp = np.array([-1.0])
    pressure = pressure_from_cp(cp=cp, ambient_pressure_pa=atmosphere.pressure_pa, density_kg_m3=atmosphere.density_kg_m3, speed_mps=20.0)
    forces = integrate_pressure_forces(model=model, pressure_pa=pressure, ambient_pressure_pa=atmosphere.pressure_pa)
    loads = calculate_aerodynamic_loads(
        total_force_n=forces.total_force_n, flow_direction=np.array([0.0, 0.0, 1.0]),
        density_kg_m3=atmosphere.density_kg_m3, speed_mps=20.0, reference_area_m2=0.5,
        reference_up=np.array([0.0, 1.0, 0.0]),
    )
    assert loads.drag_n == pytest.approx(122.5, rel=0.001)
    assert loads.lift_n == pytest.approx(0.0, abs=1e-10)
    assert loads.cd == pytest.approx(1.0, rel=1e-10)

def test_force_scales_with_speed_squared():
    model = make_test_triangle()

    def calculate_force(speed):
        atmosphere = calculate_atmosphere(0.0, speed)
        pressure = pressure_from_cp(
            cp=np.array([-1.0]), ambient_pressure_pa=atmosphere.pressure_pa,
            density_kg_m3=atmosphere.density_kg_m3, speed_mps=speed,
        )
        return integrate_pressure_forces(model, pressure, atmosphere.pressure_pa).total_force_n
    slow = calculate_force(20.0)
    fast = calculate_force(40.0)
    np.testing.assert_allclose(fast, 4.0 * slow, rtol=1e-10, atol=1e-10)

@pytest.mark.parametrize("density,speed", [(0, 20), (-1, 20), (1, -1), (np.nan, 20), (1, np.inf)])
def test_dynamic_pressure_invalid(density, speed):
    with pytest.raises(ValueError):
        dynamic_pressure(density, speed)

@pytest.mark.parametrize("cp,ambient", [([[1]], 100), ([np.nan], 100), ([1], 0), ([-100], 100)])
def test_invalid_absolute_pressure(cp, ambient):
    with pytest.raises(ValueError):
        pressure_from_cp(cp, ambient, 1.225, 20)
