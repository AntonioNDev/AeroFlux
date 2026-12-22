"""Run the six recorded experiments through the application pipeline as CSV."""
import argparse
import csv
import sys
from dataclasses import replace
from tempfile import TemporaryDirectory

import numpy as np
from scipy.io import loadmat

from formulas.drs import DRS_FILE
from formulas.mesh import MeshModel
from formulas.mesh_cache import MeshCache
from formulas.pipeline import TestSettings, run_test
from formulas.prescribed_solver import PrescribedCpSolver
from formulas.refinement import TARGETS, grid_name
from rendering.export import write_run

COLUMNS = ("grid_nx", "grid_ny", "grid_nz", "initial_one_cell", "narrow_gaps", "gap_cells",
           "drag_n", "lift_n", "cd", "cl", "max_cell_imbalance", "peak_mach", "elapsed_s")

def experiments(quality, viscous=True):
    source = MeshModel.from_file(DRS_FILE)
    solver = PrescribedCpSolver()
    cache = MeshCache()
    base = TestSettings(speed=30, model_length=1.96, mesh_detail=len(source.faces), grid_quality=quality, viscous=viscous, drs_opening=0)

    def solve(**changes):
        return run_test(solver, source, replace(base, **changes), lambda *_: None, prepared_cache=cache)

    b = solve(drs_opening=12, compare_drs=True)
    a = b.closed_result
    base = replace(base, grid_lock=grid_name(a.summary))
    yield "A", a
    yield "B", b

    c = solve(drs_opening=6, compare_drs=True)
    for key in ("drag_n", "lift_n", "grid_nx", "grid_ny", "grid_nz"):
        np.testing.assert_allclose(c.closed_result.summary[key], a.summary[key], rtol=2e-4)

    yield "C", c
    yield "D", solve(speed=45)
    yield "F", solve(angle_of_attack=-5)
    yield "G", solve(angle_of_attack=5)

def check(rows, viscous):
    if len({grid_name(row) for row in rows.values()}) != 1:
        raise AssertionError("Experiment grids do not match")
    
    for key in ("drag_n", "lift_n"):
        values = {name: abs(row[key]) for name, row in rows.items()}

        if not values["B"] < values["C"] < values["A"]:
            raise AssertionError(f"Unexpected opening trend in {key}")
        
        np.testing.assert_allclose(values["D"] / values["A"], 2.25, rtol=0.03 if viscous else 1e-4)
        if not values["G"] < values["A"] < values["F"]:
            raise AssertionError(f"Unexpected incidence trend in {key}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality", choices=TARGETS, default="Balanced")
    parser.add_argument("--potential", action="store_true")

    args = parser.parse_args()

    writer = csv.writer(sys.stdout)
    writer.writerow(["case", "mode", "quality", "speed_mps", "aoa_deg", "opening_deg", *COLUMNS])
    rows = {}

    with TemporaryDirectory() as root:
        for name, result in experiments(args.quality, not args.potential):
            s = result.settings
            rows[name] = result.summary
            writer.writerow([name, "viscous" if s.viscous else "potential", s.grid_quality, s.speed, s.angle_of_attack, s.drs_opening, *[result.summary[k] for k in COLUMNS]])
            sys.stdout.flush()
            path = write_run(result, root)
            saved = loadmat(path / "run.mat", simplify_cells=True)
            np.testing.assert_array_equal(saved["cp"], result.cp)

            if s.viscous:
                np.testing.assert_array_equal(saved["wake"]["axial_mps"], result.wake["axial_mps"])

    check(rows, not args.potential)

if __name__ == "__main__":
    main()
