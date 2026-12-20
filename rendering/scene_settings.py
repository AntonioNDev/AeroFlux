"""Small rendering helpers shared by the worker and the Tk viewport."""

import numpy as np
from matplotlib.colors import Normalize

DISPLAY_FACES = 1800  # Static display budget; simulation mesh is kept intact.
DRAG_FACES = 700  # Maximum triangles while the camera is being moved.
DRAG_MIN_FACES = 600  # Below this, switching geometry rarely helps.
FPS = 30
DURATION = 4.0
HEAD = 16
USE_BLITTING = True
LIGHT = np.array([0.4, -0.5, 0.8]) / np.linalg.norm([0.4, -0.5, 0.8])
FIELDS = {
    "pressure": ("Pressure", "Pa", "viridis"),
    "cp": ("Pressure coefficient", "", "coolwarm"),
    "wall_temperature": ("Wall temperature", "K", "plasma"),
}


def field_normalization(values):
    lo, hi = float(np.min(values)), float(np.max(values))
    if lo == hi:
        padding = max(abs(lo) * 1e-6, 1e-9)
        return Normalize(vmin=lo - padding, vmax=hi + padding)
    return Normalize(vmin=lo, vmax=hi)
