# AeroFlux

[![AeroFlux Alpha checks](https://github.com/AntonioNDev/AeroFlux/actions/workflows/alpha.yml/badge.svg?branch=master)](https://github.com/AntonioNDev/AeroFlux/actions/workflows/alpha.yml)
![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Release](https://img.shields.io/badge/Release-Alpha%202-orange)

AeroFlux is a desktop wind tunnel for low-speed airflow around 3D models. Load a triangular mesh, set the airspeed and angle of attack, then inspect where the air accelerates, how pressure varies across the surface and how those pressures add up to lift and drag.

**1.0.0-alpha.2** · Python 3.13 · [Install](#installation) · [Run the demo](#run-the-drs-comparison) · [Results](#results) · [Architecture](#architecture) · [CI](#continuous-integration) · [Tests](#tests) · [Beta](#beta-roadmap) · [MIT](LICENSE)

![AeroFlux compares a closed rear wing with a 12° flap opening at 30 m/s. The surface shows pressure coefficient and the moving traces show the flow around both elements.](readme-assets/drs-comparison.gif)

*At 30 m/s, opening the rear flap by 12° reduced computed drag by **28.5%** and downforce by **30.1%**. The two runs share a grid and a pressure coefficient colour scale.*

> [!IMPORTANT]
> The narrowest detected part of the closed slot spans only two cells on this grid. Use the alpha to explore trends and test numerical assumptions. The loads have no matched wind-tunnel validation, and the short wake simulation cannot establish stall or sustained turbulence.

## Installation

Use a desktop with Git and Conda. The [environment file](requirements.yaml) installs Python 3.13, Tk, the numerical libraries, mesh tools and pytest. Matplotlib draws the 3D view. MATLAB is optional.

```bash
git clone https://github.com/AntonioNDev/AeroFlux.git
cd AeroFlux
conda env create -f requirements.yaml
conda activate AeroFlux
python main.py
```

If the environment already exists, run `conda env update -f requirements.yaml` in the repository root, then activate it and start the app.

## Run the DRS comparison

The bundled rear wing has two elements. Its drag reduction system (DRS) rotates the rear flap about a hinge near 75% of the flap chord. AeroFlux solves each position separately. The closed position still leaves a narrow slot.

1. Open **File → Example meshes → Formula · Adjustable DRS** and select the **DRS test** preset.
2. Change **Airspeed** from the preset’s 40 m/s to **30 m/s**. Check that the length is **1.96 m**, altitude is **0 m**, and angle of attack and sideslip are both **0°**.
3. Expand **Mesh & flow quality**. Select **Full resolution** for the surface, **Balanced** for the flow grid and **7** seeds per side. Leave **Lock last grid** off.
4. Enable **Viscous flow · Smagorinsky**, set **DRS opening** to **12°** and select **Compare with closed DRS**. Click **Start test** or press **F5**.
5. Select **Side** and **Cp** to inspect the slot. Rotate the view to separate overlapping paths. Read **Advisor** for warnings about both positions.

**Blue lines** trace the final velocity field. **Amber particles** follow the changing wake during the viscous solve. The viewer fits both histories into a playback loop. Use the saved timestamps to measure travel time. **Trail length** changes the animation only.

### Import your own geometry

Choose **File → Import model** and open an STL, OBJ, PLY or OFF file. Set **Length** to the longest side of the original bounding box in metres. At zero incidence and sideslip, air travels along **+X**, the span runs along **Y** and **+Z** points up. Check for open edges and inconsistent normals before solving.

The tapered wing, cylinder and square prism under **Example meshes** use the same flow pipeline. Only the bundled DRS wing defines a hinge. Inlet speed must be positive and inlet Mach must stay at or below **0.30**. The status bar shows the speed limit at the selected altitude.

## Results

The [six-case regression](tools/drs_regression.py) uses all 12,704 rear-wing triangles, sea-level air, zero sideslip and a reference area of 2.0188 m². The viscous runs below share **96 × 32 × 108** cells. Downforce is negative lift, so a reported lift of −1,145.5 N appears here as 1,145.5 N of downforce.

| Case | Airspeed | Angle of attack | Flap | Drag (N) | Downforce (N) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| A · Closed | 30 m/s | 0° | 0° | 235.1 | 1,145.5 |
| C · Half open | 30 m/s | 0° | 6° | 195.7 | 970.2 |
| B · Open | 30 m/s | 0° | 12° | 168.2 | 800.6 |
| D · Higher speed | 45 m/s | 0° | 0° | 529.0 | 2,577.4 |
| F · Negative incidence | 30 m/s | −5° | 0° | 431.3 | 1,545.6 |
| G · Positive incidence | 30 m/s | +5° | 0° | 122.8 | 787.0 |

Opening the flap halfway already removes **39.4 N of drag** and **175.3 N of downforce** relative to A. Raising airspeed from 30 to 45 m/s with the flap closed multiplies both loads by about 2.25, consistent with the change in dynamic pressure.

### Why the slot matters

**Target faces** sets the triangle budget for the wing. **Flow grid** controls the cells that represent the air. Adding triangles alone cannot put more fluid cells between the two elements.

![The same section of the closed wing on three solver grids. One, two and five fluid cells fit at the highlighted location on Fixed, Balanced and Precision respectively.](readme-assets/slot-grid.png)

*The cyan outline follows the original surface at a section 0.81 m from midspan. Each panel shows the same physical region. The highlighted column passes through the slot.*

Balanced removes the 28 one-cell crossings detected on the Fixed grid, but the narrowest supported gap still falls short of its four-cell target. Switching to Precision changes closed-wing drag from **235.1 N to 219.3 N**, another **6.7%**. The drag estimate remains sensitive to grid resolution.

For an angle sweep, run the most restrictive case first and enable **Lock last grid**. This holds the cell counts constant. Check the exported spacing too, since rotating the inflow can change the dimensions of the wind-aligned domain.

## Architecture

![Tk sends work through a job queue to two workers. The workers prepare the mesh, solve the flow, build display arrays and save files. Tk receives events and renders results.](readme-assets/runtime.png)

[The desktop app](ui/app.py) submits jobs to a [two-thread pool](ui/worker.py). The [simulation pipeline](formulas/pipeline.py) prepares both DRS positions against a common domain and reference area. On systems with at least four available logical CPUs, the two positions can run concurrently.

The [grid planner](formulas/refinement.py) checks candidate grids for narrow passages and merged components before solving. It increases cell counts along affected axes across the whole domain, within the selected memory budget. Only the chosen grid goes through the flow solver.

![Both modes use a wind-aligned grid. Potential flow estimates pressure from tangential speed. Viscous flow evolves momentum and pressure, records wake tracks and estimates shear. Both feed the surface and streamline calculations.](readme-assets/flow-models.png)

The [field cache](formulas/streamlines.py) lets a repeat run change seed density or heat load without another flow solve. Potential mode can also reuse a normalized field at a different valid speed or altitude. Viscous mode recomputes the field when either changes. The [viewport](rendering/scene.py) can switch surface colours and replay paths without rerunning the test.

## From airflow to forces

[Atmospheric conditions](formulas/atmosphere.py) determine density $\rho$, ambient pressure $p_\infty$ and sound speed. The inlet speed $U_\infty$ sets dynamic pressure $q_\infty$. For triangle $i$, the pressure coefficient gives absolute pressure in pascals.

$$
q_\infty = \frac{1}{2}\rho U_\infty^2, \qquad
p_i = p_\infty + q_\infty C_{p,i}
$$

At sea level and 30 m/s, $q_\infty$ is about 551 Pa. A blue patch with $C_p=-0.5$ on the demo wing therefore sits about 276 Pa below ambient pressure.

**[Potential flow](formulas/potential.py)** uses the tangential speed $U_{t,i}$ sampled just outside each face. A sharp trailing edge that passes the geometry checks can carry circulation. The model omits skin friction and separated wakes, so its drag estimate needs particular care.

$$
C_{p,i} = 1 - \left(\frac{U_{t,i}}{U_\infty}\right)^2
$$

**[Viscous flow](formulas/viscous.py)** advances momentum on a staggered grid and corrects pressure to enforce incompressibility. It samples pressure from the corrected field and estimates wall shear. The Smagorinsky model adds eddy viscosity $\nu_t$ according to the local strain rate magnitude $|S|$ and cell dimensions.

$$
\nu_t = (C_s\Delta)^2 |S|, \qquad
\Delta = (\Delta x\,\Delta y\,\Delta z)^{1/3}, \qquad C_s = 0.15
$$

**[Force integration](formulas/forces.py)** sums the pressure and shear contributions over the prepared mesh. Each triangle has area $A_i$ and outward unit normal $\mathbf n_i$. The shear stress vector $\boldsymbol{\tau}_i$ is zero in potential mode.

$$
\mathbf F = \sum_i A_i \left[-(p_i-p_\infty)\mathbf n_i + \boldsymbol{\tau}_i\right]
$$

Projecting the total force along the airflow gives drag $D$. Projecting it onto the perpendicular lift axis gives lift $L$.

$$
C_D = \frac{D}{q_\infty A_{\mathrm{ref}}}, \qquad
C_L = \frac{L}{q_\infty A_{\mathrm{ref}}}
$$

AeroFlux uses the largest one-sided projected area along a model axis, computed on the original scaled surface. Overlapping projections count separately. Check `reference_area_m2` before comparing coefficients with a source that uses frontal or wing planform area.

<details>
<summary><strong>How to read the Speed and Estimated wall temperature views</strong></summary>

**Speed** shows airspeed in m/s at fluid samples just outside the surface. The potential-flow pressure formula above uses only the tangential component.

![A desktop recording of the open rear wing with estimated wall temperature on the surface and streamlines moving around the flap.](readme-assets/wall-temperature.gif)

*Open-flap viewport from the original Test B recording. The warmer leading edges face the incoming air.*

The [temperature estimate](formulas/prescribed_solver.py) uses ambient temperature, inlet Mach number and the face orientation. With heat-load multiplier $w$ and unit wind direction $\hat{\mathbf u}$, the displayed temperature in kelvin is

$$
T_{w,i} = T_\infty \left[1 + 0.17\,w M_\infty^2
\left(0.25 + 0.75\max(0,-\mathbf n_i\cdot\hat{\mathbf u})\right)\right].
$$

This estimate does not solve heat transport through the air or the material. Changing **Heat load** leaves the aerodynamic forces unchanged.

</details>

## Saved runs

Each completed desktop test creates a timestamped directory under `output/`. Open it with **File → Open output folder**.

| File | Contents |
| --- | --- |
| `summary.json` | Inputs, forces, coefficients, grid dimensions, spacing and quality flags |
| `run.mat` | Prepared mesh, face fields, streamlines, travel times and available wake histories |
| `closed.json` and `closed.mat` | Closed-flap baseline for a paired comparison |

Choose **File → Compare saved runs**. Select `closed.json` first and `summary.json` second to calculate open minus closed. **Save data** also exports per-face CSV and PNG views. The [field guide](docs/verification.md#saved-fields) lists units, array layouts and timestamps.

## Continuous Integration

AeroFlux uses GitHub Actions to verify changes across Linux and macOS.
The workflow runs on every push, pull request and manual invocation.

Each runner creates an isolated Python 3.13 environment using Conda
and installs the dependencies defined in `requirements.yaml`.

![AeroFlux continuous integration workflow](readme-assets/alpha-workflow.png)

### Verification pipeline

| Check | Ubuntu | macOS |
|---|:---:|:---:|
| Python environment setup | ✓ | ✓ |
| Automated pytest suite | ✓ | ✓ |
| Bundled mesh verification | ✓ | ✓ |
| Numerical reference cases | ✓ | ✓ |
| Potential-flow DRS regression | ✓ | ✓ |
| Desktop application smoke test | ✓ | ✓ |
| Viscous-flow DRS regression | ✓ | — |

The workflow evaluates numerical consistency, geometry processing,
aerodynamic force integration, application behaviour and data export.

The DRS regression suite checks six predefined operating conditions.
It verifies flap-opening trends, speed scaling, incidence response,
shared grid dimensions and the integrity of exported MATLAB data.

Desktop tests exercise model loading, simulation cancellation,
paired comparisons, visualization, export and application shutdown.

### Execution environment

- Python 3.13 with Conda
- Ubuntu and macOS runners
- Read-only repository permissions
- Independent platform execution with fail-fast disabled
- Single-threaded BLAS and OpenMP execution
- 35-minute timeout per job

Passing these checks establishes numerical and software consistency
under the tested conditions. Experimental aerodynamic validation
remains part of the Beta roadmap.

[View workflow configuration](.github/workflows/alpha.yml) ·
[View execution history](https://github.com/AntonioNDev/AeroFlux/actions/workflows/alpha.yml)

## Tests

Run these commands from the repository root with the environment active.

```bash
python -m pytest -q
python -m tools.verify_release
python -m tools.reference_cases
```

The release check runs the four bundled models. The reference cases check lift symmetry, pressure integration and scaling. For example, the symmetric NACA 0012 case gives lift coefficients of approximately **−0.640, 0 and +0.640** at −5°, 0° and +5°.

To reproduce the results table and compare the two flow modes, run

```bash
python -m tools.drs_regression > drs-viscous.csv
python -m tools.drs_regression --potential > drs-potential.csv
```

The scripts check the flap and incidence trends, speed scaling, shared grid dimensions and saved MAT data. The viscous run can take several minutes. The CSV stores signed `lift_n`. Negate that column to reproduce the downforce values above.

| Additional command | What it checks |
| --- | --- |
| `python -m tools.desktop_smoke` | Loading, cancellation, paired runs, export and shutdown. Requires a display. |
| `python -m tools.benchmark_render` | Camera redraw time for the mesh renderer |
| `python -m tools.benchmark_session` | First and cached paired runs, including automatic saves |

See the [Alpha 2 verification report](docs/alpha2.md), [solver methodology](docs/verification.md), [GitHub Actions workflow](.github/workflows/alpha.yml) and [change log](CHANGELOG.md).

## Beta roadmap

The first two proposed beta priorities address the limits visible in the rear-wing experiment.

- **Resolve narrow slots locally.** Refine cells near the flap and trailing edges, then repeat the grid study to measure how much the loads still change.
- **Extend wake sampling.** Separate startup from the averaging interval and report how mean loads and wake fluctuations change as the run gets longer.
- **Compare against measurements.** Match geometry, Reynolds number, incidence and reference area to published experiments. Report pressure and force errors for each case.
- **Define hinges on imported models.** Let users select a moving component, set its pivot and sweep the angle while keeping a common baseline.

## License

AeroFlux is distributed under the [MIT License](LICENSE). Copyright © 2026 Antonio Nikoloski.
