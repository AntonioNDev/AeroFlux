"""Quick CPU rendering baseline. Run with: python -m tools.benchmark_render"""

from pathlib import Path
from statistics import median
from time import perf_counter

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from formulas.mesh import MeshModel
from rendering.scene_settings import DISPLAY_FACES


def measure(mesh, face_ids):
    figure = Figure(figsize=(8, 6), dpi=110)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot(projection="3d")
    polygons = mesh.vertices[mesh.faces[face_ids]]
    axes.add_collection3d(Poly3DCollection(polygons, linewidths=0))
    axes.auto_scale_xyz(*mesh.vertices.T)

    elapsed = []
    for angle in (-58, -50, -42):
        axes.view_init(elev=24, azim=angle)
        start = perf_counter()
        canvas.draw()
        elapsed.append((perf_counter() - start) * 1000)
    return median(elapsed)


def main():
    file = Path(__file__).resolve().parents[1] / "assets/meshes/STL/naca0012_wing.stl"
    mesh = MeshModel.from_file(file)
    count = len(mesh.faces)
    print(f"Wing: {count:,} faces | Matplotlib Agg CPU render, 880×660 pixels")
    print("The reduced-face timing is an approximate draw-cost baseline, not the visual LOD itself.")

    # Sampling here isolates Matplotlib drawing cost; the application uses mesh
    # decimation and face-to-face colour mapping instead of disconnected faces.
    import numpy as np
    sampled = np.linspace(0, count - 1, min(count, DISPLAY_FACES), dtype=int)
    reduced_ms = measure(mesh, sampled)
    full_ms = measure(mesh, np.arange(count))
    print(f"{len(sampled):,} display faces: {reduced_ms:.1f} ms / draw")
    print(f"{count:,} full faces:    {full_ms:.1f} ms / draw")
    print(f"Relative draw cost: {full_ms / reduced_ms:.1f}×")
    print("Actual macOS/Tk performance depends on window size and GPU/CPU.")


if __name__ == "__main__":
    main()
