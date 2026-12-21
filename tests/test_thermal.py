import pytest
from formulas.atmosphere import calculate_atmosphere
from formulas.thermal import (
    adiabatic_wall_temperature,
    calculate_thermal_references,
    convective_heat_flux,
    convective_heat_transfer_rate,
    recovery_factor,
    stagnation_temperature,
)


# Thermal reference equations and invalid inputs

@pytest.mark.parametrize("temperature,mach,expected", [(288.15, 0, 288.15), (300, 1, 360), (300, 2, 540)])
def test_stagnation_temperature(temperature, mach, expected):
    assert stagnation_temperature(temperature, mach) == pytest.approx(expected)


def test_stagnation_temperature_with_atmosphere():
    atmosphere = calculate_atmosphere(altitude_m=5000.0, speed_mps=300.0)
    result = stagnation_temperature(atmosphere.temperature_k, atmosphere.mach)
    
    assert result > atmosphere.temperature_k


@pytest.mark.parametrize('temperature,mach,gamma', [
    (0.0, 1.0, 1.4),
    (-10.0, 1.0, 1.4),
    (300.0, -1.0, 1.4),
    (300.0, 1.0, 1.0),
    (float('nan'), 1.0, 1.4),
    (300.0, float('inf'), 1.4),
])
def test_stagnation_temperature_rejects_invalid_inputs(temperature, mach, gamma):
    with pytest.raises(ValueError):
        stagnation_temperature(temperature, mach, gamma)


def test_laminar_recovery_factor():
    result = recovery_factor(0.71, 'laminar')
    assert result == pytest.approx(0.71 ** 0.5)


def test_turbulent_recovery_factor():
    result = recovery_factor(0.71, 'turbulent')
    assert result == pytest.approx(0.71 ** (1.0 / 3.0))


def test_adiabatic_wall_temperature_zero_mach():
    result = adiabatic_wall_temperature(ambient_temperature_k=300.0, mach=0.0, recovery=0.9)
    assert result == pytest.approx(300.0)


def test_adiabatic_wall_temperature_mach_two():
    result = adiabatic_wall_temperature(ambient_temperature_k=300.0, mach=2.0, recovery=0.9)
    assert result == pytest.approx(516.0)


def test_recovery_temperature_below_stagnation_temperature():
    ambient = 300.0
    mach = 2.0
    recovery = recovery_factor(0.71, 'turbulent')
    wall = adiabatic_wall_temperature(ambient, mach, recovery)
    stagnation = stagnation_temperature(ambient, mach)
    assert ambient < wall < stagnation


@pytest.mark.parametrize('prandtl,boundary_layer', [
    (0.0, 'laminar'),
    (-0.5, 'turbulent'),
    (float('nan'), 'laminar'),
    (0.71, 'invalid'),
])
def test_recovery_factor_invalid_inputs(prandtl, boundary_layer):
    with pytest.raises(ValueError):
        recovery_factor(prandtl, boundary_layer)


@pytest.mark.parametrize('ambient,mach,recovery,gamma', [
    (0.0, 1.0, 0.9, 1.4),
    (300.0, -1.0, 0.9, 1.4),
    (300.0, 1.0, -0.1, 1.4),
    (300.0, 1.0, 1.1, 1.4),
    (300.0, 1.0, 0.9, 1.0),
    (300.0, 1.0, float('nan'), 1.4),
])
def test_adiabatic_wall_temperature_invalid_inputs(ambient, mach, recovery, gamma):
    with pytest.raises(ValueError):
        adiabatic_wall_temperature(ambient, mach, recovery, gamma)


@pytest.mark.parametrize("h,fluid,surface,expected", [(50, 350, 300, 2500), (50, 280, 300, -1000), (50, 300, 300, 0), (0, 350, 300, 0)])
def test_convective_heat_flux(h, fluid, surface, expected):
    assert convective_heat_flux(h, fluid, surface) == pytest.approx(expected)


@pytest.mark.parametrize("flux,area,expected", [(2500, 2, 5000), (-1000, 2, -2000), (2500, 0, 0)])
def test_convective_heat_transfer_rate(flux, area, expected):
    assert convective_heat_transfer_rate(flux, area) == pytest.approx(expected)


@pytest.mark.parametrize('h,fluid,surface', [
    (-1.0, 300.0, 290.0),
    (float('nan'), 300.0, 290.0),
    (50.0, 0.0, 290.0),
    (50.0, 300.0, -10.0),
    (50.0, float('inf'), 290.0),
    (50.0, 300.0, float('nan')),
])
def test_convective_heat_flux_invalid_inputs(h, fluid, surface):
    with pytest.raises(ValueError):
        convective_heat_flux(h, fluid, surface)


@pytest.mark.parametrize('heat_flux,area', [
    (float('nan'), 2.0),
    (float('inf'), 2.0),
    (2500.0, -1.0),
    (2500.0, float('nan')),
])
def test_convective_heat_transfer_rate_invalid_inputs(heat_flux, area):
    with pytest.raises(ValueError):
        convective_heat_transfer_rate(heat_flux, area)


def test_thermal_references_at_zero_speed():
    atmosphere = calculate_atmosphere(altitude_m=0.0, speed_mps=0.0)
    result = calculate_thermal_references(atmosphere)
    assert result['stagnation_temperature_k'] == pytest.approx(atmosphere.temperature_k)
    assert result['adiabatic_wall_reference_k'] == pytest.approx(atmosphere.temperature_k)


def test_thermal_references_at_positive_speed():
    atmosphere = calculate_atmosphere(altitude_m=1000.0, speed_mps=200.0)
    result = calculate_thermal_references(atmosphere)
    assert atmosphere.temperature_k < result['adiabatic_wall_reference_k'] < result['stagnation_temperature_k']
