import csv
import json
import numpy as np
import pytest
from formulas.provenance import result_provenance
from rendering.export import export_file
from scipy.io import loadmat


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
