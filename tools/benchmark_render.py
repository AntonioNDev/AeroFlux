"""Compare camera redraws on identical meshes with python -m tools.benchmark_render."""

from pathlib import Path
from statistics import median
from time import perf_counter

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from formulas.mesh import MeshModel
from rendering.projection import MeshCollection
from rendering.scene_data import build_display_geometry, plain_colors


def measure(mesh, batched):
    figure = Figure(figsize=(8, 6), dpi=110)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_subplot(projection="3d")
    axes.set_axis_off()
    colors = plain_colors(mesh)

    if batched:
        surface = MeshCollection(mesh)
        surface.paint(colors)
        axes.add_collection(surface, autolim=False)

    else:
        surface = Poly3DCollection(mesh.vertices[mesh.faces], linewidths=0, edgecolors="none")
        surface.set_facecolor(colors)
        axes.add_collection3d(surface)

    axes.auto_scale_xyz(*mesh.vertices.T)
    canvas.draw()

    elapsed = []

    for angle in range(-58, -37, 4):
        axes.view_init(elev=24, azim=angle)
        start = perf_counter()
        canvas.draw()
        elapsed.append((perf_counter() - start) * 1000)

    return median(elapsed)


def main():
    file = Path(__file__).resolve().parents[1] / "assets/meshes/STL/wing.stl"
    mesh = MeshModel.from_file(file)
    display = build_display_geometry(mesh)
    print("Tapered wing | Agg CPU, 880×660 | median camera redraw without flow or Tk")

    for geometry in ([display.mesh, mesh] if display.reduced else [mesh]):
        stock = measure(geometry, False)
        batched = measure(geometry, True)
        print(f"{len(geometry.faces):,} faces | Poly3DCollection {stock:.1f} ms | "
              f"batched {batched:.1f} ms | {stock / batched:.1f}×")

if __name__ == "__main__":
    main()
