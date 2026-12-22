"""Reproducible, camera-independent checks of loads and symmetry."""
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.spatial import ConvexHull

from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings, run_test
from formulas.prescribed_solver import PrescribedCpSolver
from formulas.pressure import dynamic_pressure, pressure_from_cp

def hull(points, name):
    points = np.asarray(points, float)
    faces = ConvexHull(points).simplices.copy()
    mesh = MeshModel(points, faces)
    flip = ((mesh.face_centroids - points.mean(axis=0)) * mesh.face_normals).sum(axis=1) < 0
    faces[flip] = faces[flip, ::-1]

    return MeshModel(points, faces, name, True)

def block(size):
    return hull(np.array(list(product((-0.5, 0.5), repeat=3))) * size, "block")

def channel(width=0.045, axis=2):
    size = np.array([1., 1., 1.])
    size[axis] = 0.15
    part = block(size)
    offset = np.eye(3)[axis] * (size[axis] + width) * 0.5

    return MeshModel(np.vstack((part.vertices - offset, part.vertices + offset)), np.vstack((part.faces, part.faces + len(part.vertices))), "channel", True)

def naca0012():
    # Symmetric closed trailing edge, unit chord, aspect ratio six.
    x = (1 - np.cos(np.linspace(0, np.pi, 65))) / 2
    z = 0.6 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    z[[0, -1]] = 0
    xx, zz = np.r_[x, x[-2:0:-1]], np.r_[z, -z[-2:0:-1]]
    rings = [np.column_stack((xx, np.full_like(xx, y), zz)) for y in (-3., 3.)]

    return hull(np.vstack(rings), "NACA 0012")

def main():
    solver = PrescribedCpSolver()

    def solve(model, speed=30, **kwargs):
        settings = TestSettings(speed=speed, model_length=model.length, mesh_detail=len(model.faces), **kwargs)
        result = run_test(solver, model, settings, lambda *_: None)
        s = result.summary
        print(f"{model.name}  {settings.angle_of_attack:+g}°  {speed:g} m/s  " f"Cl {s['cl']:.6f}  Cd {s['cd']:.6f}  gap {s['initial_gap_cells']} -> {s['gap_cells']}", flush=True)
        
        return result

    if dynamic_pressure(1.225, 0) != 0:
        raise AssertionError("Nonzero pressure at rest")
    
    np.testing.assert_array_equal(pressure_from_cp([1., -2.], 101325., 1.225, 0), [101325., 101325.])
    wing = naca0012()

    neg, pos, zero = (solve(wing, angle_of_attack=a) for a in (-5, 5, 0))
    if pos.summary["cl"] <= 0 or neg.summary["cl"] >= 0:
        raise AssertionError("Incorrect sign of lift")
    
    np.testing.assert_allclose(zero.summary["cl"], 0, atol=0.01)
    np.testing.assert_allclose(pos.summary["cl"], -neg.summary["cl"], atol=0.015)

    for speed, altitude in ((30, 0), (60, 0), (30, 5000)):
        r = solve(wing, speed, altitude=altitude, angle_of_attack=5)
        factor = (speed / 30)**2 * r.atmosphere.density_kg_m3 / pos.atmosphere.density_kg_m3

        for key in ("lift_n", "drag_n"):
            np.testing.assert_allclose(r.summary[key], factor * pos.summary[key], rtol=5e-4)

    plate = block((0.025, 1., 1.))

    # Uniform unit pressure jump applied to the upstream face gives Cd = 1.
    cp = np.maximum(-plate.face_normals[:, 0], 0)
    settings = TestSettings(model_length=1, speed=30)

    for length in (1, 2):
        r = run_test(PrescribedCpSolver(cp, length**2), plate, replace(settings, model_length=length), lambda *_: None)
        np.testing.assert_allclose(r.summary["cd"], 1, atol=1e-10)
        np.testing.assert_allclose(r.summary["drag_n"], r.summary["dynamic_pressure_pa"] * length**2)

    # Separate the pressure integration check from the actual bluff-body solve.
    print("Normal plate, potential and short viscous snapshot")
    for viscous in (False, True):
        r = solve(plate, viscous=viscous)
        np.testing.assert_allclose(r.summary["cl"], 0, atol=0.01)

    solve(channel())
    print("Reference checks passed.")

if __name__ == "__main__":
    main()
