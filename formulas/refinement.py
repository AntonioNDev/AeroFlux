"""Bounded uniform grids. Try occupancy masks before spending time on a solve."""

import re
from dataclasses import dataclass
from math import prod

from .diagnostics import grid_resolution
from .potential import build_grid

TARGETS = {"Fixed": 2, "Fast": 2, "Balanced": 4, "Precision": 6}
MIB = 1024 ** 2

def cell_limit(base, settings):
    # Viscous cost also grows with the number of time steps.
    factor = {"Fixed": 1, "Fast": 1.25, "Balanced": 1.5 if settings.viscous else 2, "Precision": 2.5}
    return int(prod(base) * factor[settings.grid_quality])

def grid_name(summary):
    return "x".join(str(summary[f"grid_n{d}"]) for d in "xyz")

def locked_shape(settings, base):
    if isinstance(settings.grid_lock, str) and settings.grid_lock == "auto":
        return None
    if not isinstance(settings.grid_lock, str) or not re.fullmatch(r"\d{1,3}x\d{1,3}x\d{1,3}", settings.grid_lock):
        raise ValueError("Grid lock must be auto or three cell counts such as 128x72x96.")
    
    shape = tuple(map(int, settings.grid_lock.split("x")))
    if prod(shape) > cell_limit(base, settings) or any(n < b or n % 2 for n, b in zip(shape, base)):
        raise ValueError("Locked grid is incompatible with this mode or quality. Unlock the grid or restore the original settings.")
    
    return shape


def estimate_mib(cells, settings, faces, poses=1):
    """Planning allowance including paired jobs, temporary arrays and history."""
    per_cell = 320 if settings.viscous else 224
    per_pose = cells * per_cell + faces * 768 + settings.line_count**2 * 65536

    return 96 + (poses * per_pose + MIB - 1) // MIB

@dataclass
class GridPlan:
    shape: tuple
    stats: dict
    grid: tuple | None = None

def _candidates(base, reports, target, limit):
    axes = {i for r in reports for i, dim in enumerate("xyz") if 0 < r[f"gap_{dim}_cells"] < target}

    if not axes and not any(r["merged_components"] for r in reports):
        return
    
    if any(r["merged_components"] for r in reports):
        axes = set(range(3))

    factors = (1.125, 1.25, 1.5, 2, 2.5)
    if len(axes) > 1:
        factors = (1.0625, *factors)

    for factor in factors:
        shape = tuple(2 * round(n * factor / 2) if i in axes else n for i, n in enumerate(base))

        if prod(shape) > limit:
            break

        yield shape


def _quality(report, target):
    widths = tuple(min(report[f"gap_{d}_cells"] or target, target) for d in "xyz")
    return -report["merged_components"], min(widths), sum(widths)


def plan_grids(cases, base, settings, progress):
    """Assess one model or a group that must share the same grid shape."""
    target = TARGETS[settings.grid_quality]
    limit = cell_limit(base, settings)
    faces = max(len(f) for _, f, _ in cases)

    def memory(shape):
        return estimate_mib(prod(shape), settings, faces, len(cases))

    if memory(base) > settings.memory_mib:
        raise ValueError(f"Base solve needs an estimated {memory(base)} MiB. ""Reduce mesh detail, disable comparison or raise the memory budget.")

    def assess(shape):
        message = "Checking flow grid " + " × ".join(map(str, shape))
        plans = []

        for vertices, triangles, domain in cases:
            grid = build_grid(vertices, triangles, lambda *_: progress(0.07, message), shape, domain, lifting=not settings.viscous)
            _, h, solid, _ = grid
            report = grid_resolution(vertices, triangles, solid=solid, spacing=h)
            plans.append(GridPlan(shape, report, grid))

        return plans

    locked = locked_shape(settings, base)
    if locked and memory(locked) > settings.memory_mib:
        raise ValueError(f"Locked solve needs an estimated {memory(locked)} MiB. Unlock the grid or increase the budget.")
    
    best = assess(base)
    initial = [p.stats.copy() for p in best]
    max_score = (0, target, 3 * target)
    attempts = 0
    memory_limited = False

    if locked and locked != base:
        best = assess(locked)
        attempts = 1

    for shape in (() if locked else _candidates(base, initial, target, limit)):
        if memory(shape) > settings.memory_mib:
            memory_limited = True
            break

        attempts += 1
        trial = assess(shape)
        old = [_quality(p.stats, target) for p in best]
        new = [_quality(p.stats, target) for p in trial]

        # Require a non-decreasing score and lifting-element count on each pose.
        clears_pinholes = any(b.stats["narrow_gaps"] and not a.stats["narrow_gaps"] for a, b in zip(trial, best))
        lost_gap = any(b.stats[f"gap_{d}_cells"] and not a.stats[f"gap_{d}_cells"] for a, b in zip(trial, best) for d in "xyz")
        
        if (not lost_gap and (new != old or clears_pinholes) and all(a >= b for a, b in zip(new, old))
                and all(not a.stats["narrow_gaps"] or b.stats["narrow_gaps"] for a, b in zip(trial, best))
                and all(len(a.grid[3]) >= len(b.grid[3]) for a, b in zip(trial, best))):
            
            best = trial
            if all(score == max_score for score in new):
                break

    for plan, before in zip(best, initial):
        plan.stats.update(base_cells=prod(base), grid_cells=prod(plan.shape),
                          cell_budget=limit, estimated_mib=memory(plan.shape),
                          target_gap_cells=target, initial_one_cell=before["narrow_gaps"],
                          initial_gap_cells=before["gap_cells"], initial_merged=before["merged_components"],
                          grid_refined=plan.shape != base, grid_trials=attempts, grid_locked=bool(locked),
                          memory_limited=memory_limited, shared_grid=len(cases) > 1,
                          gap_target_missed=_quality(plan.stats, target) != max_score)
    return best
