"""Consensus-calibrated automatic object labeling (reference implementation)."""
from .consensus import THETA_BOUNDS, THETA_DEFAULT, fuse, unflip, view_weight
from .d4 import all_transforms, cell_map, side_perm, transform_image
from .metrics import match, prf1, size_bin
from .pso import pso

__version__ = "1.0.0"
