import numpy as np
import pytest
from formulas.diagnostics import analyze_mesh
from formulas.mesh import MeshModel


# Mesh construction and validation

@pytest.fixture
def triangle():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2]], dtype=int)
    return (vertices, faces)


@pytest.fixture
def tetrahedron():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=int)
    return (vertices, faces)


def test_valid_triangle_geometry(triangle):
    vertices, faces = triangle
    mesh = MeshModel(vertices, faces)
    assert mesh.validate() == []
    assert mesh.face_areas[0] == pytest.approx(0.5)
    np.testing.assert_allclose(mesh.face_centroids[0], [1 / 3, 1 / 3, 0])
    np.testing.assert_allclose(mesh.face_normals[0], [0, 0, 1])


def test_valid_closed_tetrahedron(tetrahedron):
    mesh = MeshModel(*tetrahedron)
    assert mesh.validate() == []
    assert mesh.is_watertight
    assert len(mesh.face_areas) == 4
    np.testing.assert_allclose(np.linalg.norm(mesh.face_normals, axis=1), 1.0)


@pytest.mark.parametrize('vertices,faces,match', [
    ([], [[0, 1, 2]], '[Vv]ertices'),
    ([[0, 0, 0]], [], '[Ff]aces'),
    ([[0, 0], [1, 0], [0, 1]], [[0, 1, 2]], '[Vv]ertices'),
    ([0, 1, 2], [[0, 1, 2]], '[Vv]ertices'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [0, 1, 2], '[Ff]aces'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2, 0]], '[Ff]aces'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 99]], '[Ff]ace'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[-1, 1, 2]], '[Ff]ace'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0.0, 1.5, 2.0]], '[Ff]ace'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [['0', '1', '2']], '[Ff]ace'),
    ([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 1]], 'degenerate'),
    ([[0, 0, 0], [1, 0, 0], [2, 0, 0]], [[0, 1, 2]], 'degenerate'),
    ([[0, 0, 0], [0, 0, 0], [0, 0, 0]], [[0, 1, 2]], 'zero spatial extent'),
])
def test_invalid_mesh_is_rejected(vertices, faces, match):
    with pytest.raises(ValueError, match=match):
        MeshModel(vertices, faces)


@pytest.mark.parametrize('bad_value', [np.nan, np.inf, -np.inf])
def test_nonfinite_coordinates_rejected(triangle, bad_value):
    vertices, faces = triangle
    vertices[0, 0] = bad_value
    with pytest.raises(ValueError, match='NaN or infinite'):
        MeshModel(vertices, faces)


def test_tiny_valid_triangle_is_scale_invariant(triangle):
    vertices, faces = triangle
    mesh = MeshModel(vertices * 1e-06, faces)
    assert mesh.validate() == []
    assert mesh.face_areas[0] == pytest.approx(5e-13)


def test_bounds_extent_and_length(triangle):
    mesh = MeshModel(*triangle)
    np.testing.assert_allclose(mesh.bounds, [[0, 0, 0], [1, 1, 0]])
    np.testing.assert_allclose(mesh.extent, [1, 1, 0])
    assert mesh.length == pytest.approx(1)


# Edges, winding and triangle quality

def test_two_triangles_share_one_edge():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    mesh = MeshModel(vertices, faces)
    result = mesh.analyze_edges()
    assert result['total_edges'] == 5
    assert len(result['boundary_edges']) == 4
    assert len(result['interior_edges']) == 1
    assert len(result['non_manifold_edges']) == 0


def test_consistent_winding():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    mesh = MeshModel(vertices, faces)
    result = mesh.analyze_winding()
    assert result['count'] == 0
    assert result['inconsistent_edges'] == []


def test_inconsistent_winding():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
    faces = np.array([[0, 1, 2], [0, 3, 2]])
    mesh = MeshModel(vertices, faces)
    result = mesh.analyze_winding()
    assert result['count'] == 1
    assert result['inconsistent_edges'] == [(0, 2)]


def test_equilateral_triangle_quality():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, np.sqrt(3) / 2, 0.0]])
    mesh = MeshModel(vertices, [[0, 1, 2]])
    result = mesh.analyze_quality()
    assert np.isclose(result['min_angle'], 60.0)
    assert np.isclose(result['max_aspect_ratio'], 1.0)
    assert result['poor_quality_count'] == 0


def test_right_triangle_quality():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    mesh = MeshModel(vertices, [[0, 1, 2]])
    result = mesh.analyze_quality()
    assert np.isclose(result['min_angle'], 45.0)
    assert np.isclose(result['max_aspect_ratio'], np.sqrt(2))


def test_skinny_triangle_quality():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.001, 0.0]])
    mesh = MeshModel(vertices, [[0, 1, 2]])
    result = mesh.analyze_quality()
    assert result['min_angle'] < 10.0
    assert result['poor_quality_count'] == 1

# Disconnected surfaces
def test_disconnected_components():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 0, 0], [6, 0, 0], [5, 1, 0]])
    faces = np.array([[0, 1, 2], [3, 4, 5]])
    mesh = MeshModel(vertices, faces)
    components = mesh.connected_components()
    assert len(components) == 2
    assert {frozenset(c) for c in components} == {frozenset({0}), frozenset({1})}

# Diagnostic reports
def test_closed_mesh_diagnostics():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    model = MeshModel(vertices, faces)
    report = analyze_mesh(model)
    assert report.vertices == 4
    assert report.faces == 4
    assert report.connected_components == 1
    assert report.boundary_edges == 0
    assert report.non_manifold_edges == 0
    assert report.inconsistent_edges == 0
    assert report.poor_quality_faces == 0
    assert report.warnings == []

def test_open_mesh_diagnostics():
    vertices = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=float)
    faces = np.array([[0, 1, 2]])
    model = MeshModel(vertices, faces)
    report = analyze_mesh(model)

    assert report.boundary_edges == 3
    assert len(report.warnings) == 1
    assert 'boundary' in report.warnings[0].lower()

def test_poor_quality_mesh_diagnostics():
    vertices = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 0.001, 0.0]])
    faces = np.array([[0, 1, 2]])
    model = MeshModel(vertices, faces)
    report = analyze_mesh(model)

    assert report.poor_quality_faces == 1
    assert report.minimum_angle < 10.0
    assert any(('quality' in warning.lower() or 'angle' in warning.lower() for warning in report.warnings))

def test_nonmanifold_edge():
    mesh = MeshModel([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]], [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    
    assert len(mesh.analyze_edges()["non_manifold_edges"]) == 1
    assert analyze_mesh(mesh).non_manifold_edges == 1

@pytest.mark.parametrize("filename,components", [("wing.stl", 1), ("square.stl", 1), ("circle.stl", 1), ("formula_drs.stl", 2)])
def test_bundled_sample_geometry_loads(filename, components):
    from pathlib import Path
    from ui.app import SAMPLE_MESHES

    root = Path(__file__).parents[1] / "assets" / "meshes"
    assert set(SAMPLE_MESHES.values()) == {p.name for p in root.rglob("*.stl")}

    model = MeshModel.from_file(root / "STL" / filename)
    report = analyze_mesh(model)

    assert model.is_watertight
    assert report.connected_components == components
    assert not report.warnings

def test_open_drs_slot_carries_flow():
    from pathlib import Path
    from formulas.pipeline import TestSettings
    from formulas.streamlines import mesh_streamlines

    path = Path(__file__).parents[1] / "assets/meshes/STL/formula_drs.stl"
    mesh = MeshModel.from_file(path)
    lines, times, stats = mesh_streamlines(mesh, TestSettings(speed=70), lambda *_: None)

    assert stats["flow_paths"] == len(lines) > 0
    assert np.all(np.diff(times, axis=1) > 0)

    x, y, z = lines.transpose(2, 0, 1)
    slot = (abs(x - 0.66) < 0.01) & (abs(y) < 0.9) & (z > 0.13) & (z < 0.195)
    assert slot.any(axis=1).sum() >= 3

def test_drs_loads_share_area_and_respond_to_opening():
    from formulas.drs import DRS_FILE
    from formulas.mesh_cache import MeshCache
    from formulas.pipeline import TestSettings, run_test
    from formulas.prescribed_solver import PrescribedCpSolver

    mesh = MeshModel.from_file(DRS_FILE)
    original = mesh.vertices.copy()
    cache = MeshCache()
    settings = TestSettings(speed=70, model_length=1.96, mesh_detail=len(mesh.faces), compare_drs=True)
    result = run_test(PrescribedCpSolver(), mesh, settings, lambda *_: None, prepared_cache=cache)
    closed = result.closed_result
   
    assert cache.misses == 2
    assert closed.model is not result.model
    np.testing.assert_array_equal(mesh.vertices, original)

    assert result.summary["reference_area_m2"] == closed.summary["reference_area_m2"]
    assert result.summary["kutta_elements"] == closed.summary["kutta_elements"] == 2
    assert result.summary["kutta_residual"] < 1e-5
    assert result.summary["delta_drag_n"] < 0
    assert result.summary["delta_lift_n"] > 0

    main = ~np.isin(mesh.faces, mesh.flap_indices).any(axis=1)
    np.testing.assert_array_equal(result.model.face_centroids[main], closed.model.face_centroids[main])
    assert not np.allclose(result.pressure[main], closed.pressure[main])

@pytest.mark.parametrize("format", ["stl", "obj", "ply", "off"])
def test_imports_use_the_same_geometry(tmp_path, format):
    import trimesh

    path = tmp_path / f"formula_drs.{format}"
    trimesh.creation.box(extents=(2, 3, 4)).export(path)
    mesh = MeshModel.from_file(path)

    assert mesh.flap_indices is None
    assert mesh.is_watertight
    assert not mesh.diagnostics.warnings
    assert mesh.projected_area == pytest.approx(12)

    np.testing.assert_allclose(mesh.extent, [2, 3, 4])

def test_empty_and_unsupported_files(tmp_path):
    path = tmp_path / "empty.stl"
    path.touch()

    with pytest.raises(ValueError, match="empty"):
        MeshModel.from_file(path)
    with pytest.raises(ValueError, match="Unsupported"):
        MeshModel.from_file(tmp_path / "model.txt")
    with pytest.raises(FileNotFoundError):
        MeshModel.from_file(tmp_path / "missing.obj")

def test_copy_of_open_drs_has_no_hinge_and_identical_flow(tmp_path):
    from formulas.drs import DRS_FILE
    from formulas.pipeline import TestSettings, run_test
    from formulas.prescribed_solver import PrescribedCpSolver

    path = tmp_path / DRS_FILE.name
    path.write_bytes(DRS_FILE.read_bytes())
    demo = MeshModel.from_file(DRS_FILE)
    imported = MeshModel.from_file(path)

    assert demo.flap_indices is not None and imported.flap_indices is None

    settings = TestSettings(model_length=1.96, mesh_detail=len(demo.faces))
    a = run_test(PrescribedCpSolver(), demo, settings, lambda *_: None)
    b = run_test(PrescribedCpSolver(), imported, settings, lambda *_: None)

    for key in ("cp", "pressure", "streamlines", "streamline_times_s"):
        np.testing.assert_allclose(getattr(a, key), getattr(b, key))

    assert a.summary["reference_area_m2"] == b.summary["reference_area_m2"]

def test_real_large_mesh_reduction_preserves_source():
    import trimesh

    source = trimesh.creation.icosphere(subdivisions=6)
    mesh = MeshModel(source.vertices, source.faces)
    points = mesh.vertices.copy()
    reduced = mesh.simplified(5000)

    assert len(mesh.faces) > 24000
    assert 0 < len(reduced.faces) <= 5000
    assert np.all(np.isfinite(reduced.face_normals))
    
    np.testing.assert_array_equal(mesh.vertices, points)
