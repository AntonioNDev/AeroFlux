"""Headless end-to-end timing of the desktop worker, caches and export."""
import argparse
import json
import numpy as np

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

from formulas.drs import DRS_FILE
from formulas.mesh import MeshModel
from formulas.mesh_cache import MeshCache
from formulas.pipeline import TestSettings
from formulas.prescribed_solver import PrescribedCpSolver
from rendering.export import write_run
from rendering.scene_data import DisplayMeshCache
from ui.app import App
from ui.worker import JobPool


def benchmark(root, viscous, repeats):
    model = MeshModel.from_file(DRS_FILE)

    settings = TestSettings(speed=30, viscous=viscous, model_length=1.96, mesh_detail=len(model.faces), compare_drs=True)
    app = SimpleNamespace(solver=PrescribedCpSolver(), mesh_cache=MeshCache(), display_cache=DisplayMeshCache(), advisor=None)
    pool = JobPool()

    def execute(cancel=False):
        start = perf_counter()
        stop = None
        ticket = pool.submit("run", lambda ctx: App._run_job(app, ctx, model, settings))

        while perf_counter() - start < 600:
            for event in pool.drain():
                if event.ticket != ticket:
                    raise AssertionError("Stale job event")
                
                if event.type == "progress":
                    if cancel and stop is None and event.payload[0] > (0.33 if viscous else 0.12):
                        stop = perf_counter()
                        pool.cancel("run")
                    continue

                if event.type == "error":
                    raise event.payload[0]
                
                if cancel:
                    if event.type != "cancelled" or stop is None or list(root.iterdir()):
                        raise AssertionError("Cancelled job committed output")
                    return perf_counter() - stop
                
                result, folder, display = event.payload
                summary = json.loads((folder / "summary.json").read_text())
                if summary["summary"]["drag_n"] != result.summary["drag_n"]:
                    raise AssertionError("Exported drag differs from solver result")
                
                if len(display.field_colors["sample_speed_mps"]) != len(display.geometry.mesh.faces):
                    raise AssertionError("Speed display does not match viewport")
                
                return perf_counter() - start, result
            sleep(0.002)

        raise TimeoutError("Worker timed out")

    def save(result, **options):
        return write_run(result, root, **options)

    try:
        with patch("ui.app.write_run", save):
            latency = execute(cancel=True)
            cold, initial = execute()
            warm = []

            for _ in range(repeats):
                elapsed, current = execute()
                for before, after in ((initial, current), (initial.closed_result, current.closed_result)):
                    if not after.summary["flow_cache_hit"]:
                        raise AssertionError("Expected a cache hit")
                    
                    for key in ("cp", "pressure", "streamlines", "sample_speed_mps"):
                        np.testing.assert_array_equal(getattr(before, key), getattr(after, key))

                warm.append(elapsed)
                
            print(f"Cancel {latency*1000:.1f} ms | paired run {cold:.3f} s | " f"cached median {median(warm):.3f} s over {repeats} runs")
    
    finally:
        pool.shutdown()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viscous", action="store_true")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    if not 1 <= args.repeats <= 50:
        parser.error("Choose 1–50 cached repetitions")
    with TemporaryDirectory() as root:
        benchmark(Path(root), args.viscous, args.repeats)

if __name__ == "__main__":
    main()
