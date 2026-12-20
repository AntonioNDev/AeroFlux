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
    mesh = MeshModel([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1]],
                     [[0, 1, 2], [1, 0, 3], [0, 1, 4]])
    assert len(mesh.analyze_edges()["non_manifold_edges"]) == 1
    assert analyze_mesh(mesh).non_manifold_edges == 1


@pytest.mark.parametrize("filename,expected_faces", [
    ("sphere_d1m.stl", 1280),
    ("cube_1m.stl", 3072),
    ("rocket_ogive.stl", 5350),
    ("reentry_capsule.stl", 6344),
    ("ahmed_style_25deg.stl", 5590),
    ("naca0012_wing.stl", 23196),
])
def test_bundled_sample_geometry_loads(filename, expected_faces):
    from pathlib import Path
    root = Path(__file__).parents[1] / "assets" / "meshes"
    for extension in ("STL", "PLY"):
        path = root / extension / filename.replace(".stl", f".{extension.lower()}")
        model = MeshModel.from_file(path)
        assert len(model.faces) == expected_faces
        assert np.isfinite(model.vertices).all()
        assert model.length > 0
