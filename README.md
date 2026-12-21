# AeroFlux — Public Alpha

AeroFlux is an experimental desktop wind tunnel for low-speed flow. Import an STL, OBJ, PLY or OFF model, inspect pressure and streamlines, and compare loads at different rear-wing openings.

The solver computes pressure and flow together. Choose steady potential flow for a quick look or enable a short viscous simulation with a Smagorinsky turbulence model. Results are sensitive to the grid and have no wind-tunnel validation. Use them for exploration and numerical experiments.

## Run

AeroFlux uses Python 3.13, Tkinter, NumPy, SciPy, Matplotlib and trimesh. From the project root, run

```sh
conda env create -f requirements.yaml
conda activate AeroFlux
python main.py
```

To update an existing environment, run `conda env update -f requirements.yaml --prune`. The environment includes `fast-simplification` for mesh reduction.

## Try a rear-wing comparison

1. Open **File → Example meshes → Formula · Adjustable DRS**. The other examples are a tapered wing, a circular cylinder and a square prism. **Demo** loads the wing.
2. Choose **DRS test** and set the model length to **1.96 m**. This sets the span. Check for **70 m/s**, sea level, zero angle of attack and zero sideslip.
3. In **Mesh & flow quality**, choose **Full resolution**, set **DRS opening** to **12°** and check **Compare with closed DRS**.
4. Start the test. On systems with at least four logical CPUs, the app can solve the two positions concurrently using its existing workers. The viewport shows the selected position. The Advisor reports changes in drag and downforce relative to closed.
5. Select **Side** and **Cp** to inspect the slot. **Fit model** and **Fit flow** reset zoom. Rotate the view to distinguish paths that overlap in projection.
6. Repeat with **Viscous flow · Smagorinsky** enabled. This costs considerably more CPU time. Inspect the wake measurements in the Advisor and the time history in the saved MAT files.

Only the bundled DRS model has a defined hinge. The flap rotates about an assumed axis near 75% of its chord. The 0° reference retains a small slot. The 12° setting is the original open geometry. These are separate fixed poses with a common computational domain, scale and reference area. Flap motion during actuation is outside the model.

## Reading a result

- **Operating range.** Both modes require positive airspeed and freestream Mach ≤ 0.30. The status bar shows the whole-number speed limit for the current ISA altitude. Start is blocked above it. Local acceleration around a wing can still make compressibility important.
- **Potential flow.** A wind-aligned 128 × 72 × 96 staggered grid represents the solid. The solver enforces zero normal flux at its walls. For suitable tapered trailing edges it solves one span-averaged Kutta condition per element with an assumed elliptic span distribution and straight wake sheets. Other shapes start with zero circulation. Near-surface tangential velocity gives `Cp = 1 − (Ut/U∞)²`. This mode omits separation and skin friction. Grid error can dominate drag.
- **Viscous flow.** A 96 × 32 × 72 staggered grid starts from the potential solution. A transient incompressible Navier–Stokes step transports momentum with blended upwind fluxes, Sutherland viscosity and a [Smagorinsky eddy viscosity](https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.1944.pdf#page=15) with Cs = 0.15. The solver adjusts the time step, reflects tangential velocity at solid walls and projects face fluxes to reduce divergence. Pressure is relative to the mean inlet pressure. Modeled wall shear comes from the near-wall tangential velocity gradient.
- **Forces.** Pressure uses `p = p∞ + ½ρU∞² Cp`. The solver integrates pressure over the triangles and includes estimated shear in viscous mode. Downforce equals negative lift. Comparison deltas are selected minus closed. Reference area is the sum of the upward projected areas for detected wings, fixed at the open pose for DRS. Other shapes use the upstream projection, falling back to surface area for a vanishing projection. Check `reference_area_m2` before comparing coefficients. Reynolds number uses the model's longest dimension.
- **Motion.** Every streamline follows the same velocity field. The animation loops highlights using local travel times from the final snapshot. It does not replay the time evolution of the wake. Blocked or stalled seeds are retried nearby and omitted if they still fail. Through paths miss closed recirculation regions. **Smoke trails** and **Trail length** only affect playback. The legacy `turbulence` setting stores trail length.
- **Temperature.** Wall temperature remains an incidence-based estimate with an adjustable heat weight. The app has no heat transport solver. Supplying Cp and reference area directly from Python selects a separate force-integration check with ambient temperature and no computed flow.
- **Geometry.** The app starts at full resolution through 24,000 faces and Balanced above that. A face budget changes the prepared mesh. The flow grid stays fixed within each mode. The display can reduce very large prepared meshes, and numeric exports keep the prepared geometry. Rotating the view preserves geometry and playback.

### Repeating a test

The solver keeps the two most recent flow fields in memory. Changing seed density, trail length or heat weight reuses a matching field. The app recalculates paths, travel times and loads. Potential flow also reuses its normalized field across airspeeds and altitudes. Viscous runs recompute when either changes. Changing the prepared geometry, orientation or flow mode requires a matching field or a fresh solve.

The Advisor and the exported `flow_cache_hit` flag identify reuse for each position. The comparison time measures both positions together. To benchmark a fresh solve, restart the application before testing. The timer excludes rendering and file output.

## Saved data

Each run creates a folder under `output/` containing `run.mat` and `summary.json`. A paired test adds `closed.mat` and `closed.json`. The selected summary includes the baseline and signed deltas. You can also save per-face CSV data and PNG screenshots. Rerun after changing inputs.

MAT files include `streamline_times_s` and, for viscous runs, `shear_pa` and a wake plane at about 85% of the domain length. Use `wake.positions_m` for the model coordinates and `wake.axial_mps` for axial velocity indexed by time and two plane coordinates. Samples use the nonuniform times in `wake.time_s`. The reported peak RMS fluctuation is the largest time-weighted standard deviation on this plane over the second half of the run. It includes startup effects and should not be interpreted as a converged turbulence intensity.

## Numerical checks

```sh
python -m pytest -q
python -m tools.benchmark_render
```

The tests check mass balance, wall flux, pressure, streamline clearance, DRS geometry, exports and playback. The optional benchmark times camera redraws with Matplotlib Agg.

| Reference case | Coarse | Intermediate | Fine |
| --- | ---: | ---: | ---: |
| [Potential flow around a sphere](https://stern.lab.uiowa.edu/sites/stern.lab.uiowa.edu/files/2024-12/Chapter%203%20%289.1%29_final_final_def.pdf#page=36), area-weighted Cp RMSE | 0.358 | 0.227 | 0.178 |
| [Decaying Taylor–Green vortex](https://people.sc.fsu.edu/~jburkardt/m_src/navier_stokes_2d_exact/navier_stokes_2d_exact.html), relative L2 velocity error in x | 0.913% | 0.472% | 0.239% |

The sphere case uses a 1,350-vertex hull and grids of 64 × 36 × 48, 128 × 72 × 96 and 192 × 108 × 144. The vortex uses 12², 24² and 48² cells extruded over four layers, dimensionless viscosity 0.1 and time 0.3 with the subgrid model off. The automated checks cover the first two levels. These cases test the numerical methods in isolation.

**DRS grid sensitivity.** In the 70 m/s example, the closed potential-flow drag coefficient was 0.186, 0.145 and 0.171 on grids of 96 × 54 × 72, 128 × 72 × 96 and 160 × 90 × 120. Opening the flap reduced computed drag and downforce on all three grids. The magnitudes have not converged. Do not use these coefficients to claim a real car's performance.

## Known limitations

- The viscous calculation covers a short startup interval. Coarse, stepped walls cannot resolve realistic boundary layers, and numerical diffusion affects the wake. Loads are instantaneous. No turbulence or wing measurements have been used to calibrate the model.
- Small gaps can close on the grid. Open surfaces can leak. Section detection can fail for unusual shapes or orientations. Inspect geometry warnings, unresolved faces and the number of detected lifting elements.
- Import, diagnosis and simplification can be slow on large models. The viewport falls back to the full prepared mesh if display reduction fails. Depth masking is approximate.
- A native macOS fullscreen exit crash was reported. The app now cancels pending callbacks during shutdown. Native fullscreen exit and MATLAB Engine integration still need platform testing. Leave fullscreen before closing as a precaution.

## Project layout

| Folder | Contents |
| --- | --- |
| `formulas/` | Geometry, atmosphere, flow, loads and simulation pipeline |
| `rendering/` | Matplotlib viewport, exports and MATLAB interface |
| `ui/` | Tkinter controls, theme and worker pool |
| `assets/meshes/` | Four STL examples |
| `tests/` | Regression and numerical checks |
| `tools/` | Optional CPU rendering benchmark |
| `output/` | Generated run files ignored by Git |

Use Cmd/Ctrl+O to import, Cmd/Ctrl+S to export, Cmd/Ctrl+R to restart, F5 to start a test and Space to toggle playback outside text fields.
