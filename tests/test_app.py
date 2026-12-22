import numpy as np
import pytest

from dataclasses import replace
from formulas.pipeline import TestSettings as Settings
from rendering.scene import animation_frame, field_normalization
from types import SimpleNamespace
from ui.app import App, mesh_detail_spec
from ui.worker import Event, JobPool
from ui.widgets import SliderRow
from unittest.mock import Mock
from threading import Event as ThreadEvent


# Stale results and export protection
@pytest.mark.parametrize('key,value', [
    ('speed', 630),
    ('altitude', 10000),
    ('angle_of_attack', 10),
    ('sideslip', 5),
    ('turbulence', 1.5),
    ('thermal_weight', 2),
    ('model_length', 8),
    ('mesh_detail', 2000),
    ('line_count', 10),
    ('grid_quality', 'Precision'), ('memory_mib', 512), ('grid_lock', '128x72x96'),
    ('drs_opening', 3.0), ('viscous', True), ('compare_drs', True),
])
def test_freshness_all_settings(key, value):
    initial = Settings()
    app = SimpleNamespace(result=SimpleNamespace(settings=initial), _current_settings=lambda: replace(initial, **{key: value}))
    assert not App._results_are_current(app)
    app._current_settings = lambda: initial
    assert App._results_are_current(app)

def test_invalid_and_missing_results():
    def invalid():
        raise ValueError('length')
    app = SimpleNamespace(result=SimpleNamespace(settings=Settings()), _current_settings=invalid)
    assert not App._results_are_current(app)
    app.result = None
    assert not App._results_are_current(app)

@pytest.mark.parametrize('active,current', [({}, False), ({'run': 1}, True), ({'load': 1}, True)])
def test_export_guard(active, current, monkeypatch):
    app = SimpleNamespace(_active=active, _results_are_current=lambda: current, result=object(), status=Mock())
    app._can_export = lambda: App._can_export(app)
    dialog = Mock(side_effect=AssertionError('dialog must not open'))
    monkeypatch.setattr('ui.app.filedialog.asksaveasfilename', dialog)
    App.save_data(app)
    dialog.assert_not_called()

def test_disabled_space_does_not_play():
    app = SimpleNamespace(play_btn=Mock(), scene=Mock())
    app.play_btn.instate.return_value = True
    App._space(app, SimpleNamespace(widget=object()))
    app.scene.toggle.assert_not_called()

def test_completion_error_does_not_stop_polling():
    app = SimpleNamespace(
        pool=Mock(), _active={"run": 1, "save": 2}, _polling=True,
        _finished=Mock(side_effect=RuntimeError("render error")),
        _recover_completion=Mock(), _report_job_error=Mock(),
        _refresh=Mock(), after=Mock(), _poll=Mock(),
    )
    app.pool.drain.return_value = [Event("done", "run", 1, None)]
    App._poll(app)
    app._recover_completion.assert_called_once_with("run")
    app._report_job_error.assert_called_once()
    app._refresh.assert_called_once()
    app.after.assert_called_once()
    delay, callback = app.after.call_args.args
    assert delay > 0 and callback == app._poll
    assert app._polling and app._active == {"save": 2}

# Rendering data and playback boundaries
@pytest.mark.parametrize('value', [0.0, 294.0, 101325.0, -0.5])
def test_uniform_field(value):
    norm = field_normalization(np.full(10, value))
    assert norm(value) == pytest.approx(0.5)

def test_nonuniform_field_preserves_values():
    values = np.array([0.0, 1e-12])
    norm = field_normalization(values)
    assert norm.vmin == values[0]
    assert norm.vmax == values[1]
    np.testing.assert_array_equal(norm(values), [0.0, 1.0])
    np.testing.assert_array_equal(values, [0.0, 1e-12])

@pytest.mark.parametrize('elapsed,index', [(-1, 0), (0, 0), (1, 40), (2, 80), (4, 160), (9, 160)])
def test_animation_uses_elapsed_time(elapsed, index):
    assert animation_frame(elapsed, 160) == index

@pytest.mark.parametrize("count", [12, 199, 1200, 5350, 23196, 24000, 24001])
def test_mesh_detail_tracks_imported_geometry(count):
    spec = mesh_detail_spec(count)
    row = SimpleNamespace(spec=spec)

    assert spec.default == (count if count <= 24000 else 5000)
    assert spec.low <= spec.default <= spec.high == count
    assert SliderRow._snap(row, count) == count
    assert SliderRow._snap(row, count + 100) == count

def test_worker_pool_shutdown():
    started = ThreadEvent()
    pool = JobPool(workers=2)

    def job(ctx):
        started.set()
        ctx.progress(0.5)

    try:
        pool.submit("run", job)
        assert started.wait(2)
    finally:
        pool.shutdown()

    assert not any(thread.is_alive() for thread in pool._threads)

    pool.shutdown()

    with pytest.raises(RuntimeError):
        pool.submit("run", job)

def test_display_geometry_and_fields_do_not_modify_solver_results(monkeypatch):
    import trimesh
    from formulas.mesh import MeshModel
    from formulas.prescribed_solver import PrescribedCpSolver
    from formulas.pipeline import run_test
    from rendering.scene_data import build_display_data, build_display_geometry

    source = trimesh.creation.icosphere(subdivisions=2)
    mesh = MeshModel(source.vertices, source.faces)
    result = run_test(PrescribedCpSolver(), mesh, Settings(mesh_detail=320), lambda *_: None)
    original_pressure = result.pressure.copy()
    original_faces = result.model.faces.copy()

    # The display mesh intentionally has different topology.
    reduced = trimesh.creation.icosphere(subdivisions=1)
    display_mesh = MeshModel(reduced.vertices, reduced.faces)
    monkeypatch.setattr(MeshModel, "simplified", lambda self, limit: display_mesh)
    geometry = build_display_geometry(result.model, face_limit=80)
    display = build_display_data(result, geometry)

    assert geometry.reduced
    assert len(geometry.mesh.faces) == 80
    assert len(display.field_colors["pressure"]) == 80
    assert display.normalizations["pressure"].vmin == float(original_pressure.min())
    assert display.normalizations["pressure"].vmax == float(original_pressure.max())
    np.testing.assert_array_equal(result.pressure, original_pressure)
    np.testing.assert_array_equal(result.model.faces, original_faces)
    assert result.mesh_counts["actual_faces"] == 320


def test_display_geometry_can_be_drawn_by_matplotlib():
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from formulas.mesh import MeshModel
    from formulas.pipeline import run_test
    from formulas.prescribed_solver import PrescribedCpSolver
    from rendering.scene_data import build_display_data, build_display_geometry

    mesh = MeshModel.demo()
    result = run_test(PrescribedCpSolver(), mesh, Settings(mesh_detail=288), lambda *_: None)
    display = build_display_data(result, build_display_geometry(result.model))
    fig = Figure(figsize=(3.5, 3), dpi=80)
    canvas = FigureCanvasAgg(fig)
    axes = fig.add_subplot(projection="3d")
    geometry = display.geometry.mesh
    collection = Poly3DCollection(geometry.vertices[geometry.faces])
    collection.set_facecolor(display.field_colors["pressure"])
    axes.add_collection3d(collection)
    axes.auto_scale_xyz(*geometry.vertices.T)
    canvas.draw()
    assert canvas.buffer_rgba().shape == (240, 280, 4)


def test_space_shortcut_ignores_editable_fields():
    from tkinter import ttk
    app = SimpleNamespace(play_btn=Mock(), scene=Mock())
    app.play_btn.instate.return_value = False
    App._space(app, SimpleNamespace(widget=object()))
    app.scene.toggle.assert_called_once()


def test_display_mesh_cache_reuses_geometry(monkeypatch):
    from formulas.mesh import MeshModel
    from rendering import scene_data

    source = MeshModel.demo()
    cache = scene_data.DisplayMeshCache(max_entries=1)
    calls = []
    original = scene_data.build_display_geometry

    def build(mesh):
        calls.append(mesh)
        return original(mesh)

    monkeypatch.setattr(scene_data, "build_display_geometry", build)
    first = cache.get(source)
    assert cache.get(source) is first
    assert len(calls) == 1

    cache.get(MeshModel.demo())
    cache.get(source)
    assert len(calls) == 3
