import csv
import json

import numpy as np
import pytest
import trimesh
from scipy.io import loadmat

from formulas.provenance import result_provenance
from rendering.export import export_file
from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings as Settings, run_test
from formulas.placeholder import PlaceholderSolver

# Export provenance and numerical round trips
def test_export_preserves_data_and_provenance(preview, tmp_path):
    metadata = result_provenance(preview)

    for ext in ("json", "csv", "mat"):
        export_file(preview, tmp_path / f"run.{ext}")

    data = json.loads((tmp_path / "run.json").read_text())
    assert data["provenance"] == metadata
    assert data["summary"] == preview.summary

    with (tmp_path / "run.csv").open() as file:
        rows = list(csv.DictReader(file))

    assert len(rows) == len(preview.model.faces)
    assert all(row["solver"] == "Placeholder" and row["validation_status"] == "unvalidated_preview" for row in rows)
    
    # CSV uses six significant digits; MAT retains full precision.
    for column, values in [("pressure_pa", preview.pressure), ("cp", preview.cp), ("wall_temperature_k", preview.wall_temperature)]:
        np.testing.assert_allclose([float(row[column]) for row in rows], values, rtol=5e-6, atol=1e-12)
    
    mat = loadmat(tmp_path / "run.mat", simplify_cells=True)
    
    assert mat["provenance"] == metadata
    for field in ("pressure", "cp", "wall_temperature", "streamlines"):
        np.testing.assert_array_equal(mat[field], getattr(preview, field))
    
    np.testing.assert_array_equal(mat["faces"], preview.model.faces + 1)
    np.testing.assert_array_equal(mat["vertices"], preview.model.vertices)

def test_unsupported_export_format(preview, tmp_path):
    with pytest.raises(ValueError, match="Cannot export"):
        export_file(preview, tmp_path / "run.invalid")

@pytest.mark.parametrize("target", [320, 201])
def test_mesh_counts_follow_prepared_geometry(tmp_path, monkeypatch, target):
    sphere = trimesh.creation.icosphere(subdivisions=2)
    model = MeshModel(sphere.vertices, sphere.faces)

    if target == 201:
        # Verify metadata independently of the external decimator.
        monkeypatch.setattr(
            trimesh.Trimesh,
            "simplify_quadric_decimation",
            lambda self, face_count: trimesh.creation.icosphere(subdivisions=1),
        )

    result = run_test(PlaceholderSolver(), model, Settings(mesh_detail=target), lambda *_: None)
    counts = result.mesh_counts

    assert counts == {
        "original_faces": 320,
        "target_faces": target,
        "actual_faces": len(result.model.faces),
    }

    assert 0 < counts["actual_faces"] <= target

    for ext in ("json", "csv", "mat"):
        export_file(result, tmp_path / f"counts.{ext}")

    assert json.loads((tmp_path / "counts.json").read_text())["mesh_counts"] == counts
    assert loadmat(tmp_path / "counts.mat", simplify_cells=True)["mesh_counts"] == counts

    with (tmp_path / "counts.csv").open() as file:
        assert all(all(int(row[key]) == value for key, value in counts.items()) for row in csv.DictReader(file))

    assert len(model.faces) == 320
    assert counts["actual_faces"] == (320 if target == 320 else 80)

def test_repeat_run_does_not_overwrite_previous_output(tmp_path):
    from formulas.mesh import MeshModel
    from formulas.placeholder import PlaceholderSolver
    from formulas.pipeline import run_test
    from rendering.export import write_run

    mesh = MeshModel.demo()
    result = run_test(PlaceholderSolver(), mesh, Settings(mesh_detail=288), lambda *_: None)
    first = write_run(result, tmp_path)
    second = write_run(result, tmp_path)

    assert first != second
    for folder in (first, second):
        assert (folder / "run.mat").is_file()
        assert (folder / "summary.json").is_file()
