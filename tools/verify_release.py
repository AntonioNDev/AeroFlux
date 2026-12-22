"""Run full-mesh examples or an angle sweep and print CSV results."""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

from formulas.mesh import MeshModel
from formulas.pipeline import TestSettings, run_test
from formulas.prescribed_solver import PrescribedCpSolver
from formulas.provenance import result_provenance
from formulas.refinement import TARGETS, grid_name

EXAMPLES = Path(__file__).resolve().parents[1] / "assets/meshes/STL"
ANGLES = (-10, -5, 0, 5, 10, 15, 20, 25, 30)
LOADS = ("reference_area_m2", "cl", "cd", "lift_n", "drag_n")
CHECKS = ("grid_nx", "grid_ny", "grid_nz", "initial_one_cell", "narrow_gaps", "gap_cells", "gap_target_missed", "max_cell_imbalance", "flux_mismatch", "peak_mach", "flow_paths", "unresolved_faces")
WAKE = ("wake_min_axial_mps", "wake_peak_axial_rms_mps", "wake_paths", "flow_time_s")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("meshes", nargs="*", type=Path, help="Paths to meshes in metres")
    parser.add_argument("--speed", type=float, default=40, help="Freestream speed in m/s")
    parser.add_argument("--viscous", action="store_true", help="Integrate the transient wake")
    parser.add_argument("--sweep", action="store_true", help="Sweep the wing or supplied meshes from -10 to 30 degrees")
    parser.add_argument("--quality", choices=TARGETS, default="Balanced")
    parser.add_argument("--memory-mib", type=int, default=1024)
    parser.add_argument("--grid", default="auto", help="Lock dimensions, e.g. 128x72x96")
   
    args = parser.parse_args()
    examples = [EXAMPLES / "wing.stl"] if args.sweep else sorted(EXAMPLES.glob("*.stl"))
    keys = LOADS + CHECKS + (WAKE if args.viscous else ())
   
    writer = csv.writer(sys.stdout)
    writer.writerow(["mesh", "mode", "speed_mps", "angle_deg", "drs_deg", *keys, "quality_flags"])
   
    mode = "viscous" if args.viscous else "potential"
    options = TestSettings(grid_quality=args.quality, memory_mib=args.memory_mib, grid_lock=args.grid, speed=args.speed, viscous=args.viscous, line_count=14 if args.sweep else 7)
    
    failed = False
    for path in args.meshes or examples:
        try:
            mesh = MeshModel.from_file(path)
            solver = PrescribedCpSolver()
            drs = mesh.flap_indices is not None
            settings = replace(options, model_length=mesh.length, mesh_detail=len(mesh.faces), compare_drs=drs)
           
            for angle in ANGLES if args.sweep else (0,):
                pose = replace(settings, angle_of_attack=angle)
                result = run_test(solver, mesh, pose, lambda *_: None)
                
                if args.sweep and settings.grid_lock == "auto":
                    settings = replace(settings, grid_lock=grid_name(result.summary))

                for run in (result.closed_result, result) if drs else (result,):
                    metadata = result_provenance(run)
                    opening = run.settings.drs_opening if drs else ""
                    values = [run.summary[key] for key in keys]
                    writer.writerow([path.name, mode, args.speed, angle, opening, *values, metadata["quality_flags"]])
                    sys.stdout.flush()
        
        except (OSError, ValueError, RuntimeError, ImportError) as error:
            print(f"{path.name} · {error}", file=sys.stderr)
            failed = True

    return int(failed)

if __name__ == "__main__":
    sys.exit(main())
