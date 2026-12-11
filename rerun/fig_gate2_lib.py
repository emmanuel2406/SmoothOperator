"""Shared helper: refined onset of a maximum over a log-spaced onset grid."""
import math
import numpy as np


def peak(r, v):
    """onset of the maximum of v over log r, refined by a parabola through the top point and its neighbours"""
    r, v = np.asarray(r, float), np.asarray(v, float); ok = ~np.isnan(v); r, v = r[ok], v[ok]
    j = int(v.argmax())
    if j == 0 or j == len(v) - 1: return float(r[j]), float(v[j])
    x = np.log(r[j - 1:j + 2]); c = np.polyfit(x, v[j - 1:j + 2], 2)
    if c[0] >= 0: return float(r[j]), float(v[j])
    xs = float(np.clip(-c[1] / (2 * c[0]), x[0], x[2]))
    return math.exp(xs), float(np.polyval(c, xs))
