"""Small rendering helpers shared by the worker and the Tk viewport."""

import numpy as np
from matplotlib.colors import Normalize

DISPLAY_FACES = 24000
FPS = 60
DURATION = 4.0
USE_BLITTING = True
LIGHT = np.array([0.4, -0.5, 0.8]) / np.linalg.norm([0.4, -0.5, 0.8])
FIELDS = {
    "pressure": ("Pressure", "Pa", "viridis"),
    "cp": ("Pressure coefficient", "dimensionless", "coolwarm"),
    "sample_speed_mps": ("Near-surface airspeed", "m/s", "cividis"),
    "wall_temperature": ("Estimated wall temperature", "K", "plasma"),
}

def field_normalization(values):
    lo, hi = float(np.min(values)), float(np.max(values))
    
    if lo == hi:
        padding = max(abs(lo) * 1e-6, 1e-9)
        return Normalize(vmin=lo - padding, vmax=hi + padding)
    
    return Normalize(vmin=lo, vmax=hi)
