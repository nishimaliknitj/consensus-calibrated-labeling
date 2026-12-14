"""Exact D4 correspondences for an anchor-free dense head (paper, Sec. III-E).

A transform T of the dihedral group D4 (rotations by multiples of 90 degrees,
optionally preceded by a horizontal flip) maps grid cell u to pi_T(u) and permutes
the four box sides (l, t, r, b) by sigma_T, so the predictions of x and T(x) can be
compared cell by cell without matching.
"""
from __future__ import annotations

import numpy as np

SIDES = ("l", "t", "r", "b")
# outward direction of each side in (col, row) image coordinates (row grows downwards)
_DIR = {"l": (-1, 0), "t": (0, -1), "r": (1, 0), "b": (0, 1)}


def matrix(k: int, flip: bool) -> np.ndarray:
    """2x2 matrix acting on (col, row) offsets: optional horizontal flip, then k clockwise quarter turns."""
    f = np.array([[-1, 0], [0, 1]]) if flip else np.eye(2, dtype=int)
    r = np.array([[0, -1], [1, 0]])  # clockwise 90 degrees on screen (col, row)
    return np.linalg.matrix_power(r, k % 4) @ f


def all_transforms():
    """The eight elements of D4 as (k, flip)."""
    return [(k, f) for f in (False, True) for k in range(4)]


def cell_map(u, grid: int, k: int, flip: bool):
    """pi_T(u) for cell u = (col, row) on a grid x grid level."""
    c = (grid - 1) / 2.0
    v = matrix(k, flip) @ (np.asarray(u, float) - c) + c
    return tuple(int(round(x)) for x in v)


def side_perm(k: int, flip: bool):
    """sigma_T as a dict: side s of the original box becomes side sigma_T(s) after T."""
    m = matrix(k, flip)
    out = {}
    for s, d in _DIR.items():
        nd = tuple(int(x) for x in m @ np.array(d))
        out[s] = next(t for t, dd in _DIR.items() if dd == nd)
    return out


def transform_image(img: np.ndarray, k: int, flip: bool) -> np.ndarray:
    """Apply the same T to an (H, W, ...) array so that tests can check the correspondences."""
    out = img[:, ::-1] if flip else img
    return np.rot90(out, k=-k, axes=(0, 1))  # negative k = clockwise
