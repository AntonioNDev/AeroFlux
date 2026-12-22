"""Alpha release gates that can run with unittest or pytest."""
from dataclasses import replace
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.io import loadmat

from formulas.diagnostics import _gap_widths, assessment
from formulas.drs import DRS_FILE
from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings as Settings, run_test, validate_result
from formulas.prescribed_solver import PrescribedCpSolver
from formulas.readiness import validate_settings
from formulas.streamlines import _clear_paths, prepare_plans
from rendering.experiments import compare, export_comparison
from rendering.export import export_file, write_run
from tools.reference_cases import block, channel
from ui.app import App
from ui.worker import JobCancelled, JobPool

def quiet(*_):
    pass

def solve(model, settings=Settings(), solver=None):
    return run_test(solver or PrescribedCpSolver(), model, settings, quiet)

class TestGridPlanner(unittest.TestCase):
    def test_single_isolated_voxel_cannot_trigger_refinement(self):
        solid = np.zeros((12, 8, 5), bool)
        solid[3:5, 1:7, 2] = True
        solid[6, 2, 2] = True

        self.assertEqual(_gap_widths(solid), (1, 0))

        solid[6, 2:6, 2] = True
        self.assertEqual(_gap_widths(solid), (4, 1))

    def test_generic_pressure_channel_all_axes(self):
        for axis, width in enumerate((0.065, 0.045, 0.045)):
            with self.subTest(axis=axis):
                part = channel(width, axis)
                original = part.vertices.copy()
                plan, = prepare_plans([part], Settings(), quiet, None)
                s = plan.stats

                self.assertEqual(s["initial_gap_cells"], 2)
                self.assertGreaterEqual(s["gap_cells"], 4)
                self.assertFalse(s["gap_target_missed"])
                self.assertLessEqual(s["grid_cells"], s["cell_budget"])

                np.testing.assert_array_equal(part.vertices, original)

    def test_budget_keeps_base_and_warning(self):
        model = channel()
        plan, = prepare_plans([model], Settings(memory_mib=300), quiet, None)

        self.assertTrue(plan.stats["memory_limited"])
        self.assertFalse(plan.stats["grid_refined"])
        self.assertTrue(plan.stats["gap_target_missed"])

        with patch("formulas.refinement.build_grid", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "MiB"):
                solve(model, Settings(memory_mib=128))

    def test_merged_components_are_not_called_clear(self):
        plan, = prepare_plans([channel(0.01)], Settings(), quiet, None)
        self.assertEqual(plan.stats["merged_components"], 1)
        self.assertTrue(plan.stats["gap_target_missed"])
        self.assertEqual(assessment(plan.stats), "Significant limitations")

    def test_fixed_and_locked_cache_keys(self):
        solver = PrescribedCpSolver()
        model = channel()
        fixed = Settings(grid_quality="Fixed")
        first = solve(model, fixed, solver)

        self.assertFalse(first.summary["grid_refined"])
        locked = Settings(grid_lock="128x72x120")
        other = solve(model, locked, solver)

        self.assertTrue(other.summary["grid_locked"])
        self.assertFalse(other.summary["flow_cache_hit"])
        self.assertEqual(other.summary["grid_nz"], 120)

        repeat = solve(model, replace(locked, speed=40), solver)
        self.assertTrue(repeat.summary["flow_cache_hit"])

        solver.flow_cache.clear()
        self.assertFalse(solver.flow_cache._fields or solver.flow_cache._plans)

    def test_bad_requests_are_rejected(self):
        for change in [dict(memory_mib=True), dict(memory_mib=9999), dict(grid_quality="unknown"),
                       dict(grid_lock="128x72x999"), dict(grid_lock="0x0x0"), dict(grid_lock="oops"),
                       dict(line_count=100000), dict(grid_lock="96x32x72")]:
            
            self.assertFalse(validate_settings(Settings(**change)).can_run)

    def test_drs_plan_clears_closed_one_cell_crossings(self):
        from formulas.mesh_cache import prepare_geometry
        m = MeshModel.from_file(DRS_FILE)
        pair = [prepare_geometry(m, 1.96, len(m.faces), opening) for opening in (0, 12)]
        closed, selected = prepare_plans(pair, Settings(viscous=True), quiet, None)

        self.assertGreater(closed.stats["initial_one_cell"], 0)
        self.assertEqual(closed.stats["narrow_gaps"], 0)
        self.assertTrue(closed.stats["gap_target_missed"])
        self.assertTrue(closed.stats["shared_grid"])
        self.assertEqual(closed.shape, selected.shape)

        np.testing.assert_array_equal(closed.grid[0], selected.grid[0])
        np.testing.assert_array_equal(closed.grid[1], selected.grid[1])

    def test_large_display_failure_is_controlled(self):
        from rendering.scene_data import build_display_geometry
       
        huge = SimpleNamespace(faces=range(500000), simplified=Mock(side_effect=RuntimeError("unavailable")))
        with self.assertRaisesRegex(ValueError, "preview"):
            build_display_geometry(huge)

    def test_segment_checks_include_boundaries(self):
        solid = np.zeros((10, 3, 3), bool)
        solid[5, 1, 1] = True

        paths = np.array([[[1, 1, 1], [9, 1, 1]], [[1, 2, 2], [9, 2, 2]], [[-1, 1, 1], [0, 1, 1]], [[0, 0, 0], [np.nan, 1, 1]]])
        np.testing.assert_array_equal(_clear_paths(solid, paths), [False, True, False, False])


class TestExperiments(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = solve(block((1, 1, 1)), Settings(speed=30))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_roundtrip(self):
        result = self.result
        data = write_run(result, self.root)
        saved = json.loads((data / "summary.json").read_text())
        mat = loadmat(data / "run.mat", simplify_cells=True)

        self.assertEqual(saved["provenance"], mat["provenance"])
        self.assertEqual(mat["summary"]["grid_cells"], result.summary["grid_cells"])
        self.assertEqual(saved["provenance"]["geometry_id"], result.geometry_id)

        np.testing.assert_array_equal(mat["cp"], result.cp)
        np.testing.assert_array_equal(mat["sample_speed_mps"], result.sample_speed_mps)
        export_file(result, self.root / "result.CSV")

        with (self.root / "result.CSV").open() as file:
            rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), len(result.model.faces))
        self.assertEqual(rows[0]["grid_quality"], "Balanced")

        np.testing.assert_allclose([float(row["sample_speed_mps"]) for row in rows], result.sample_speed_mps, rtol=5e-6)

    def test_speed_field_scales_without_touching_previous_result(self):
        m = block((1, 1, 1))
        solver = PrescribedCpSolver()
        a = solve(m, Settings(speed=20), solver)
        b = solve(m, Settings(speed=40), solver)

        self.assertTrue(b.summary["flow_cache_hit"])
        np.testing.assert_allclose(b.sample_speed_mps, 2 * a.sample_speed_mps)

        self.assertEqual(b.summary["peak_sample_speed_mps"], b.sample_speed_mps.max())
        self.assertGreater(np.ptp(b.sample_speed_mps), 0)

    def test_comparison_negative_and_zero(self):
        a, b = self.root / "A.json", self.root / "B.json"
        r = self.result

        export_file(replace(r, summary=dict(r.summary, lift_n=-100, drag_n=0)), a)
        export_file(replace(r, summary=dict(r.summary, lift_n=-80, drag_n=10, grid_nz=240)), b)
        report = compare(a, b)

        self.assertTrue(any("grid" in warning for warning in report["warnings"]))
        rows = {row["metric"]: row for row in report["metrics"]}
        self.assertEqual(rows["Lift (N)"]["percent"], 20)
        self.assertEqual(rows["Downforce (N)"]["percent"], -20)
        self.assertIsNone(rows["Drag (N)"]["percent"])

        for ext in ("json", "csv"):
            export_comparison(report, self.root / f"comparison.{ext}")

        self.assertEqual(report, json.loads((self.root / "comparison.json").read_text()))
        with (self.root / "comparison.csv").open() as file:
            self.assertEqual(len(list(csv.DictReader(file))), len(rows))

    def test_malformed_snapshot(self):
        bad = self.root / "malformed.json"
        for raw in ("[]", "{}", '{"summary":null}', "bad data"):
            bad.write_text(raw)
            with self.assertRaises(ValueError):
                compare(bad, bad)

    def test_cancel_before_commit_leaves_no_incomplete_folder(self):
        with self.assertRaises(JobCancelled):
            write_run(self.result, self.root, checkpoint=Mock(side_effect=JobCancelled))
        self.assertEqual(list(self.root.iterdir()), [])

    def test_manual_save_failure_preserves_target(self):
        target = self.root / "record.csv"
        target.write_text("original")

        with patch("rendering.export.write_csv", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                export_file(self.result, target)

        self.assertEqual(target.read_text(), "original")
        self.assertEqual(list(self.root.iterdir()), [target])

    def test_all_writers_reject_invalid_results(self):
        bad = replace(self.result, cp=np.full_like(self.result.cp, np.nan))

        for ext in ("json", "csv", "mat"):
            with self.assertRaises(ValueError):
                export_file(bad, self.root / f"bad.{ext}")

        with self.assertRaisesRegex(ValueError, "times"):
            validate_result(replace(self.result, streamline_times_s=np.empty((1, 1))))

        with self.assertRaises(TypeError):
            validate_result(replace(self.result, summary={"invalid": np.zeros(3)}))

        self.assertFalse(list(self.root.iterdir()))

    def test_freshness_and_cancellation(self):
        app = SimpleNamespace(_active={"run": 2}, _cancelling=False, pool=Mock(), _refresh=Mock(), status=Mock(), result=self.result)
        
        for change in (dict(memory_mib=512), dict(grid_lock="128x72x96"), dict(grid_quality="Fast")):
            app._current_settings = lambda: replace(self.result.settings, **change)
            self.assertFalse(App._results_are_current(app))

        App.cancel_run(app)
        App.cancel_run(app)
        app.pool.cancel.assert_called_once_with("run")
        self.assertTrue(app._cancelling)

    def test_completed_flags_are_released(self):
        from time import monotonic, sleep

        pool = JobPool()
        self.addCleanup(pool.shutdown)

        for i in range(12):
            pool.submit("save", lambda ctx: 1, supersede=False)

        end, seen = monotonic() + 5, []
        while len(seen) < 12 and monotonic() < end:
            seen.extend(pool.drain())
            sleep(0.005)
            
        self.assertEqual([e.type for e in seen], ["done"] * 12)
        self.assertFalse(pool._cancels.get("save"))
