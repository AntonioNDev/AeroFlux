"""Numerical checks for the coupled pressure and velocity fields."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from scipy.io import loadmat
from scipy.spatial import ConvexHull

from formulas.atmosphere import calculate_atmosphere
from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings as Settings, run_test
from formulas.potential import FlowField, solve_field
from formulas.prescribed_solver import PrescribedCpSolver
from formulas.streamlines import _surface_loads
from formulas.viscous import advance, air_viscosity
from rendering.export import write_run
from ui.app import App, PRESETS, STRENGTH

def quiet(*args):
    pass

def sphere():
    k = np.arange(1350) + 0.5
    z = 1 - 2 * k / len(k)
    radius = np.sqrt(1 - z**2)
    vertices = np.column_stack((radius * np.cos(2.4 * k), radius * np.sin(2.4 * k), z))
    faces = ConvexHull(vertices).simplices.copy()
    mesh = MeshModel(vertices, faces)
    inside = (mesh.face_normals * mesh.face_centroids).sum(axis=1) < 0
    faces[inside] = faces[inside, ::-1]
    return MeshModel(vertices, faces)


def vortex_error(n):
    atmosphere = calculate_atmosphere(0, 1)
    speed = air_viscosity(atmosphere.temperature_k) / (atmosphere.density_kg_m3 * 0.1)
    h = np.pi / n
    faces = np.arange(n + 1) * h
    cells = (np.arange(n) + 0.5) * h
    u = np.sin(faces[:, None]) * np.cos(cells)
    v = -np.cos(cells[:, None]) * np.sin(faces)
    initial = (np.repeat(u[:, :, None], 4, 2), np.repeat(v[:, :, None], 4, 2), np.zeros((n, n, 5)))
    flux = tuple(a.astype(np.float32) for a in initial)
    field = FlowField(np.zeros(3), np.full(3, h), np.zeros((n, n, 4), bool), flux, 0, 0)
    _, _, stats, _ = advance(field, speed, atmosphere, quiet, 0.3, cs=0, closed=True)
    exact = initial[0] * np.exp(-2 * 0.1 * 0.3)

    return np.linalg.norm(flux[0] - exact) / np.linalg.norm(exact), stats["max_cell_imbalance"]


class TestFlowPhysics(unittest.TestCase):
    def test_taylor_green_decay(self):
        coarse, _ = vortex_error(12)
        fine, imbalance = vortex_error(24)
        self.assertLess(fine, 0.006)
        self.assertLess(fine, 0.65 * coarse)
        self.assertLess(imbalance, 1e-5)

    def test_sphere_surface_pressure(self):
        m = sphere()
        exact = 1 - 2.25 * (1 - m.face_normals[:, 0]**2)
        errors = []

        for shape in [(64, 36, 48), (128, 72, 96)]:
            field = solve_field(m.vertices, m.faces, quiet, shape)
            cp, _, unresolved = _surface_loads(field, m.face_centroids, m.face_normals, None, None)
            self.assertEqual(unresolved, 0)
            errors.append(np.sqrt(np.average((cp - exact)**2, weights=m.face_areas)))

        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[1], 0.25)

    def test_cylinder_midspan_pressure(self):
        angle = np.arange(96) * np.pi / 48
        rings = [np.column_stack((np.cos(angle), np.full(96, y), np.sin(angle))) for y in (-9, 9)]
        points = np.vstack(rings)
        faces = ConvexHull(points).simplices
        normals = np.column_stack((np.cos(angle + np.pi / 96), np.zeros(96), np.sin(angle + np.pi / 96)))
        exact = 1 - 4 * (1 - normals[:, 0]**2)
        errors = []

        for shape in [(64, 36, 48), (128, 72, 96)]:
            field = solve_field(points, faces, quiet, shape)
            cp, _, unresolved = _surface_loads(field, normals, normals, None, None)
            self.assertEqual(unresolved, 0)
            errors.append(np.sqrt(np.mean((cp - exact)**2)))

        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[1], 0.45)

    def test_uniform_flow_preserves_momentum(self):
        shape = (24, 12, 16)
        flux = (np.ones((25, 12, 16), "f"), np.zeros((24, 13, 16), "f"), np.zeros((24, 12, 17), "f"))
        field = FlowField(np.zeros(3), np.full(3, 0.1), np.zeros(shape, bool), flux, 0, 0)
        cp, _, stats, _ = advance(field, 30, calculate_atmosphere(0, 30), quiet, 0.6)
        np.testing.assert_allclose(cp, 0, atol=1e-5)

        for i, velocity in enumerate(field.velocity):
            np.testing.assert_allclose(velocity, float(i == 0), atol=1e-6)

        self.assertAlmostEqual(stats["wake_peak_axial_rms_mps"], 0, places=5)

    def test_viscous_projection_and_wake(self):
        m = sphere()
        field = solve_field(m.vertices, m.faces, quiet, (40, 24, 32))
        state = calculate_atmosphere(0, 40)
        cp, nu, stats, history = advance(field, 40, state, quiet, 0.6)

        self.assertTrue(np.isfinite(cp).all())
        self.assertTrue(np.all(nu > 0))
        self.assertGreater(stats["peak_eddy_viscosity_m2_s"], 0)
        self.assertLess(stats["max_cell_imbalance"], 0.005)
        self.assertLess(stats["wake_min_axial_mps"], 40)

        times, axial = history
        self.assertEqual(axial.shape, (len(times), 24, 32))
        self.assertAlmostEqual(times[-1], 0.6 / 40)

        for axis, flux in enumerate(field.velocity):
            walls = np.diff(field.solid, axis=axis)
            interior = np.moveaxis(np.moveaxis(flux, axis, 0)[1:-1], 0, axis)
            self.assertTrue(np.all(interior[walls] == 0))

    @patch("formulas.streamlines.VISCOUS_SHAPE", (40, 24, 32))
    @patch("formulas.potential.wing_elements", side_effect=AssertionError)
    def test_viscous_run_export(self, detect):
        m = sphere()
        settings = Settings(mesh_detail=len(m.faces), speed=40, viscous=True)
        r = run_test(PrescribedCpSolver(), m, settings, quiet)

        with TemporaryDirectory() as root:
            folder = write_run(r, root)
            data = loadmat(folder / "run.mat", simplify_cells=True)

        self.assertIn("Smagorinsky", data["provenance"]["notice"])
        self.assertIn("Mach ≤ 0.30", data["provenance"]["notice"])
        self.assertEqual(len(r.wake["time_s"]), r.summary["time_steps"])
        self.assertTrue(np.all(np.diff(r.wake["time_s"]) > 0))

        detect.assert_not_called()

        self.assertEqual(r.summary["kutta_elements"], 0)
        self.assertLessEqual(r.summary["peak_cfl"], 0.30001)
        self.assertLess(r.summary["flux_mismatch"], 1e-4)
        self.assertGreater(r.summary["wake_paths"], 0)

        clock = r.wake["tracer_times_s"]
        tracks = r.wake["tracer_positions_m"]

        self.assertTrue(np.all(np.diff(clock) > 0))
        self.assertEqual(tracks.shape, (r.summary["wake_paths"], len(clock), 3))
        self.assertAlmostEqual(clock[-1], r.summary["flow_time_s"])
        self.assertGreater(np.ptp(tracks, axis=1).max(), 0.05)

        for key in ("axial_mps", "time_s", "positions_m", "tracer_positions_m", "tracer_times_s"):
            np.testing.assert_array_equal(data["wake"][key], r.wake[key])

        np.testing.assert_array_equal(data["shear_pa"], r.shear_pa)
        drag = r.summary["pressure_drag_n"] + r.summary["shear_drag_n"]
        self.assertAlmostEqual(drag, r.summary["drag_n"])

    @patch("formulas.streamlines.SHAPE", (40, 24, 32))
    def test_reused_flow_recalculates_loads_and_paths(self):
        model = sphere()
        solver = PrescribedCpSolver()
        settings = Settings(mesh_detail=len(model.faces), speed=40)
        first = run_test(solver, model, settings, quiet)
        changed = replace(settings, speed=80, altitude=2000, thermal_weight=1.4, line_count=9)
        second = run_test(solver, model, changed, quiet)
        fresh = run_test(PrescribedCpSolver(), model, changed, quiet)

        self.assertFalse(first.summary["flow_cache_hit"])
        self.assertTrue(second.summary["flow_cache_hit"])
        self.assertNotEqual(first.streamlines.shape, second.streamlines.shape)

        for name in ("pressure", "cp", "streamlines", "streamline_times_s", "wall_temperature"):
            np.testing.assert_array_equal(getattr(second, name), getattr(fresh, name))

        self.assertEqual(second.summary["drag_n"], fresh.summary["drag_n"])

        for pose in (replace(settings, angle_of_attack=3), replace(settings, model_length=2), settings):
            self.assertFalse(run_test(solver, model, pose, quiet).summary["flow_cache_hit"])

    @patch("formulas.streamlines.VISCOUS_SHAPE", (32, 20, 24))
    def test_viscous_cache_depends_on_speed_and_altitude(self):
        model = sphere()
        solver = PrescribedCpSolver()
        settings = Settings(mesh_detail=len(model.faces), speed=40, viscous=True)
        initial = run_test(solver, model, settings, quiet)

        with TemporaryDirectory() as root, patch("rendering.export.write_json", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                write_run(initial, root)

            self.assertFalse(list(Path(root).iterdir()))

        tracks = initial.wake["tracer_positions_m"].copy()
        initial.wake["tracer_positions_m"].fill(np.nan)
        initial.wake["axial_mps"].fill(np.nan)
        replay = run_test(solver, model, replace(settings, turbulence=2), quiet)

        self.assertTrue(replay.summary["flow_cache_hit"])
        self.assertTrue(np.isfinite(replay.wake["axial_mps"]).all())

        np.testing.assert_array_equal(replay.wake["tracer_positions_m"], tracks)
        for changed in (replace(settings, speed=45), replace(settings, altitude=1000)):
            self.assertFalse(run_test(solver, model, changed, quiet).summary["flow_cache_hit"])

    def test_drs_preset_respects_imported_length(self):
        app = Mock()
        app.rows = {spec.key: Mock() for spec in STRENGTH}
        app.preset.get.return_value = "DRS test"
        app.model = Mock(length=1.96, flap_indices=None)
        App._apply_preset(app)
        app.length.set.assert_not_called()
        app.model.flap_indices = np.array([1, 2, 3])
        App._apply_preset(app)
        app.rows["speed"].set.assert_called_with(40)
        app.length.set.assert_called_once_with("1.96")

    def test_speed_limit_follows_altitude(self):
        app = Mock()
        app.rows = {"altitude": Mock(), "speed": Mock()}
        
        for preset in PRESETS.values():
            app.rows["altitude"].get.return_value = preset.get("altitude", 0)
            app.rows["speed"].get.return_value = preset.get("speed", 70)
            self.assertTrue(App._check_speed(app))

        for altitude, limit in [(0, 102), (11000, 88), (20000, 88)]:
            app.rows["altitude"].get.return_value = altitude
            app.rows["speed"].get.return_value = limit
            self.assertTrue(App._check_speed(app))
            app.rows["speed"].get.return_value = limit + 1
            self.assertFalse(App._check_speed(app))
            self.assertIn(f"≤ {limit} m/s", app.range_label.set.call_args.args[0])

    def test_no_compressible_or_unknown_flap_solution(self):
        m = sphere()
        with self.assertRaisesRegex(ValueError, "Mach"):
            run_test(PrescribedCpSolver(), m, Settings(speed=190, mesh_detail=len(m.faces)), quiet)
        with self.assertRaisesRegex(ValueError, "hinge"):
            run_test(PrescribedCpSolver(), m, Settings(drs_opening=3), quiet)

    def test_close_cancels_callbacks_once(self):
        app = Mock(_closing=False, _poll_after="poll", _progress_after="progress")
        App._close(app)
        App._close(app)
        app.after_cancel.assert_any_call("poll")
        app.after_cancel.assert_any_call("progress")
        app.scene.close.assert_called_once()
        app.pool.shutdown.assert_called_once()
        app.destroy.assert_called_once()
