"""Regression checks for the Cp path and the interactive Matplotlib scene."""

import unittest
from unittest.mock import Mock, patch

import numpy as np
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from mpl_toolkits.mplot3d import proj3d
from scipy.spatial import ConvexHull

from formulas.diagnostics import analyze_mesh
from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings as Settings, run_test
from formulas.prescribed_solver import PrescribedCpSolver
from formulas.potential import solve_field
from formulas.streamlines import _velocity
from rendering.scene import SceneView
from ui.theme import COLORS


def box(size=(1, 1, 1)):
    corners = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
    ])
    faces = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
             [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
             [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7]]
    return MeshModel(corners * np.asarray(size) / 2, faces)


def solve(mesh, **kwargs):
    return run_test(PrescribedCpSolver(), mesh, Settings(**kwargs), lambda *_: None)


class TestSurfaceFlow(unittest.TestCase):
    def test_pressure_coupling_and_heat_estimate(self):
        r = solve(box(), angle_of_attack=8, sideslip=-12, thermal_weight=1.8)
        a, s = r.atmosphere, r.settings
        facing = np.maximum(0, -r.model.face_normals @ s.wind)
        
        self.assertLess(r.cp.min(), 0)
        self.assertLessEqual(r.cp.max(), 1)
        np.testing.assert_allclose(r.pressure, a.pressure_pa + 0.5 * a.density_kg_m3 * s.speed**2 * r.cp)
        heat = 0.85 * s.thermal_weight * a.temperature_k * 0.2 * a.mach**2
        np.testing.assert_allclose(r.wall_temperature, a.temperature_k + heat * (0.25 + 0.75 * facing))

        self.assertEqual(r.summary["max_temp_k"], r.wall_temperature.max())

        supplied = PrescribedCpSolver(r.cp, r.summary["reference_area_m2"])
        verified = supplied.run(r.model, s, lambda *_: None)

        for key in ("cd", "cl", "cy", "lift_n", "drag_n"):
            self.assertEqual(verified.summary[key], r.summary[key])

    def test_shared_field_and_travel_times(self):
        slow = solve(box(), speed=40, turbulence=0)
        fast = solve(box(), speed=80, turbulence=2)
        lines = slow.streamlines
        self.assertEqual(len(lines), slow.settings.line_count**2)
        np.testing.assert_allclose(lines, fast.streamlines, atol=1e-8)
        np.testing.assert_allclose(slow.streamline_times_s, 2 * fast.streamline_times_s)
        self.assertTrue(np.all(np.diff(slow.streamline_times_s, axis=1) > 0))
        self.assertGreater(np.ptp(slow.streamline_times_s[:, -1]), 1e-4)
        for axis in (1, 2):
            self.assertGreater(np.ptp(lines[:, :, axis], axis=1).max(), 0.1)
        slope = np.diff(lines[:, :5, 1:], axis=1) / np.diff(lines[:, :5, :1], axis=1)
        self.assertLess(np.max(np.abs(slope)), 0.05)

    def test_sphere_velocity_and_mass_balance(self):
        k = np.arange(640) + 0.5
        z = 1 - 2 * k / len(k)
        radius = np.sqrt(1 - z**2)
        vertices = np.column_stack((radius * np.cos(2.4 * k), radius * np.sin(2.4 * k), z))
        field = solve_field(vertices, ConvexHull(vertices).simplices, lambda *_: None)
        probes = np.array([[-2, 0, 0], [0, 2, 0], [0, 0, 2]])
        velocity = _velocity(field, (probes - field.origin) / field.spacing) * field.spacing
        np.testing.assert_allclose(velocity[:, 0], [1 - 1/8, 1 + 1/16, 1 + 1/16], atol=0.05)
        np.testing.assert_allclose(velocity[:, 1:], 0, atol=0.005)
        divergence = np.zeros_like(field.solid, dtype=float)
        for axis, flux in enumerate(field.velocity):
            divergence += np.diff(flux, axis=axis) / field.spacing[axis]
            interior = np.moveaxis(flux, axis, 0)[1:-1]
            walls = np.diff(np.moveaxis(field.solid, axis, 0), axis=0)
            self.assertTrue(np.all(interior[walls] == 0))
        self.assertLess(field.residual, 0.001)
        self.assertLess(abs(divergence[~field.solid]).max() * min(field.spacing), 0.001)

    def test_segments_clear_solid_including_thin_and_tilted_boxes(self):
        for size in [(1, 1, 1), (1, 3, 0.06), (0.001, 1, 1)]:
            for angle, yaw in [(0, 0), (15, -12), (90, 0), (0, 90)]:
                with self.subTest(size=size, angle=angle, yaw=yaw):
                    r = solve(box(size), angle_of_attack=angle, sideslip=yaw)
                    lines = r.streamlines
                    self.assertGreater(len(lines), 0)
                    delta = np.diff(lines, axis=1)

                    self.assertTrue(np.isfinite(lines).all())
                    self.assertTrue(np.all(delta @ r.settings.wind > 0))

                    # Segment-box intersection
                    start = lines[:, :-1]
                    lo, hi = r.model.bounds
                    still = np.abs(delta) < 1e-14
                    outside = still & ((start < lo) | (start > hi))
                    a, b = (r.model.bounds[:, None, None] - start) / np.where(still, 1, delta)
                    enter = np.where(still, -np.inf, np.minimum(a, b)).max(axis=2)
                    leave = np.where(still, np.inf, np.maximum(a, b)).min(axis=2)
                    hit = np.maximum(enter, 0) <= np.minimum(leave, 1)

                    self.assertFalse(np.any(hit & ~outside.any(axis=2)))

    def test_topology_matches_detailed_checks(self):
        mesh = MeshModel([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1],
                          [3, 0, 0], [4, 0, 0], [3, 1, 0]],
                         [[0, 1, 2], [1, 0, 3], [0, 1, 4], [1, 2, 4], [5, 6, 7]])
        report = analyze_mesh(mesh)
        edges = mesh.analyze_edges()

        self.assertEqual(report.connected_components, len(mesh.connected_components()))
        self.assertEqual(report.boundary_edges, len(edges["boundary_edges"]))
        self.assertEqual(report.non_manifold_edges, len(edges["non_manifold_edges"]))
        self.assertEqual(report.inconsistent_edges, mesh.analyze_winding()["count"])


class AggCanvas(FigureCanvasAgg):
    def __init__(self, figure, master):
        super().__init__(figure)

    def get_tk_widget(self):
        return Mock()

    def draw_idle(self):
        pass  # Tests explicitly draw after each camera change.

class TestViewport(unittest.TestCase):
    def setUp(self):
        with patch("rendering.scene.ttk.Frame.__init__", return_value=None), \
                patch("rendering.scene.FigureCanvasTkAgg", AggCanvas):
            self.view = SceneView(None, COLORS)

    def assert_fits(self, points):
        ax = self.view.ax
        self.view.canvas.draw()

        x, y, _ = proj3d.proj_transform(*points.T, ax.M)
        xy = ax.transData.transform(np.column_stack([x, y]))

        self.assertTrue(np.all(xy > ax.bbox.min))
        self.assertTrue(np.all(xy < ax.bbox.max))

    def test_import_and_fit_reset_zoom(self):
        v = self.view
        v._zoom = 5
        v.show_model(box())

        for name in ("iso", "top", "side", "front"):
            v.view(name)
            self.assert_fits(v.mesh.vertices)

        v.show_result(solve(box()), autoplay=False)
        v._zoom = 5
        v.fit("flow")

        self.assert_fits(v.result.streamlines.reshape(-1, 3))

        v.fit()
        self.assert_fits(v.mesh.vertices)

    def test_drag_preserves_playback_mesh_and_hidden_line_mask(self):
        v = self.view
        v.after = Mock(return_value="running")
        v.after_cancel = Mock()

        result = solve(box())
        original = result.streamlines.copy()

        v.show_result(result)
        before = v.head.get_segments()
        self.assertGreater(len(before), len(result.streamlines))
        v._elapsed = v._duration / 12
        v._apply_frame()
        v.canvas.draw()
        self.assertFalse(np.allclose(before[0], v.head.get_segments()[0], equal_nan=True))

        surface = v._poly
        self.assertEqual(len(surface.get_transforms()), len(result.model.faces))
        x, y = v.ax.bbox.get_points().mean(axis=0)

        for event, dx in [("button_press_event", 0), ("motion_notify_event", 20),
                          ("button_release_event", 20)]:
            mouse = MouseEvent(event, v.canvas, x + dx, y, button=1)
            v.canvas.callbacks.process(event, mouse)
            v.canvas.draw()

            self.assertEqual(v._timer, "running")
            self.assertIs(surface, v._poly)
            self.assertTrue(v.smoke_artist.get_visible())

        v.after_cancel.assert_not_called()
        self.assertTrue(np.isnan(v.tail.flow.points[:, :, 0]).any())
        np.testing.assert_array_equal(result.streamlines, original)
