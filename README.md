# AeroFlux — Public Alpha

**A flexible aerothermal wind-tunnel preview for imported 3D geometry.** Load a wing, capsule, vehicle, rocket, or your own STL / OBJ / PLY / OFF mesh; configure flight conditions; inspect coloured surface fields and illustrative airflow; export the numerical results.

> **Scientific scope:** The default solver is a **heuristic preview**, not a validated CFD solver. Surface pressure, pressure coefficient, wall temperature, forces, and streamlines must **not** be used for design approval, safety decisions, or engineering performance claims. The airflow follows an approximate spherical flow model, **not** the imported object's actual flow field. Atmospheric reference values use the existing ISA calculation. `PrescribedCpSolver` exists for supplied-Cp verification but is not presented as a predictive solver in the GUI. No new solver has been added for this alpha.

## Run

AeroFlux uses Python 3.13, Tkinter, NumPy, SciPy, Matplotlib, trimesh, and `fast-simplification` (installed by the Conda environment file).

```sh
conda env create -f requirements.yaml
conda activate AeroFlux
python main.py
```

If you already have an `AeroFlux` Conda environment, update it with:

```sh
conda env update -f requirements.yaml --prune
```

`fast-simplification` is required when a requested simulation or preview resolution is below the imported face count. Run the application from the project root.

## Start here

1. In **File → Example meshes**, choose a sphere, NACA 0012 wing, ogive rocket, capsule, cube, or Ahmed-style vehicle. You can also import your own mesh. The original STL/PLY examples are in `assets/meshes`.
2. Set the physical model length, airspeed, altitude, and flight orientation. Choose a preset or adjust the sliders.
3. Under **Mesh & flow quality**, choose Performance (1,200 target faces), Balanced (5,000), Full resolution, or Custom. **Actual faces** may differ slightly from the requested target after decimation.
4. Select **Start test**. Review geometry warnings before continuing. Outputs are saved automatically under `output/`.
5. Use the coloured-field selector for pressure, Cp, or estimated wall temperature. **Fit model** frames the geometry; **Fit flow** shows the complete illustrative streamline region. Rotate, zoom and pan in the viewport. **Smoke trails** is an optional visual effect, not additional physics.
6. Export current results as CSV, JSON, MATLAB `.mat`, or a PNG screenshot. Stale results cannot be exported without rerunning the simulation.

### What changed for the Public Alpha

- A bounded mesh cache reuses scaling and decimation when only flight conditions change. Both solvers continue to execute normally; calculated physical results are **never cached**.
- Matplotlib receives a **display-only mesh** capped at 1,800 faces when simplification is available. Original solver arrays, actual face counts and exports retain the requested prepared simulation resolution. Display colours on reduced geometry are mapped from the nearest original face centroid; this is **visual resampling, not a new solution**.
- Visualisation preparation runs in an existing worker, with reuse of the display mesh when the prepared mesh has not changed. The two-worker job pool remains unchanged.
- Camera framing uses the geometry by default instead of automatically zooming out to include the whole flow domain. Explicit Fit model / Fit flow controls restore either view.
- Airflow playback remains time-based, with optional translucent smoke-style trails. The solver's trajectories are not modified.
- Six bundled example meshes are accessible from the File menu; repeated runs now get distinct output directories, even when executed in the same second.

## Verification

```sh
python -m pytest -q
python -m tools.benchmark_render
```

The first command runs the numerical, geometry, export, UI-state, cache and headless rendering tests. The second prints a **CPU draw-cost comparison**, not an actual application FPS measurement. Actual interactivity depends on platform, window size, renderer and face count. The GUI uses Matplotlib/Tkinter and has **not** been migrated to a GPU 3D engine.

## Known limitations

- **macOS native fullscreen exit:** A segmentation fault has been reported after running a simulation and closing directly from native fullscreen. It has not been conclusively attributed to macOS, Tkinter, Matplotlib or the AeroFlux lifecycle. For the initial alpha, **leave native fullscreen before closing**. This is **unresolved**, not a certified workaround or confirmed platform-only bug.
- Large original meshes may take time to import, diagnose or simplify. If `fast-simplification` cannot reduce an unusual mesh **for viewport display only**, the app falls back to displaying the full prepared mesh; that will be slower.
- Visual streamlines are illustrative, including the smoke overlay. Their apparent motion, proximity to an object's surface, and colouring do not establish CFD accuracy.
- No native macOS fullscreen regression or MATLAB Engine integration run was available in the release build environment. Test those locally before publishing.

## Project layout

| Folder | Contents |
| --- | --- |
| `formulas/` | Geometry validation, reference atmosphere, existing solvers, pipeline and bounded prepared-mesh cache |
| `rendering/` | Matplotlib viewport, display-only LOD, exports and existing MATLAB interface |
| `ui/` | Tkinter application, controls, theme and reusable worker pool |
| `assets/meshes/` | Six STL and six PLY examples |
| `tests/` | Automated checks without separate test modules for every feature |
| `tools/` | Optional CPU renderer benchmark |
| `output/` | Automatically generated run files; ignored by Git |

Keyboard: Cmd/Ctrl+O imports, Cmd/Ctrl+S exports, Cmd/Ctrl+R restarts, F5 starts, Space toggles playback when a text field is not active.

This is a **public preview and feedback release**, not a validated aerodynamics product.
