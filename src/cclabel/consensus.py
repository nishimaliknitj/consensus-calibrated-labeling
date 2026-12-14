"""Consensus labeling: weighted boxes fusion over teachers x views with an
agreement score and separate head/tail thresholds (paper, Sec. III-C).

theta = (w1, w2, w3, w960, kappa, tau_head, tau_tail)
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

THETA_DEFAULT = (1.0, 1.0, 1.0, 1.0, 0.55, 0.20, 0.20)
THETA_BOUNDS = ((0.0, 1.0), (0.0, 1.0), (0.0, 1.0), (0.0, 1.0),
                (0.40, 0.70), (0.05, 0.50), (0.02, 0.50))
MIN_VIEW_WEIGHT = 0.05

# view key: (teacher_index, input_size, flipped)
ViewKey = Tuple[int, int, bool]
ViewPred = Tuple[np.ndarray, np.ndarray, np.ndarray]  # boxes xyxy px, scores, classes


def view_weight(theta, teacher: int, size: int) -> float:
    """w_v = w_k * (w960 if the view is the 960-px view else 1)."""
    return float(theta[teacher]) * (1.0 if size == 640 else float(theta[3]))


def unflip(boxes: np.ndarray, width: float) -> np.ndarray:
    """Map boxes predicted on a horizontally flipped image back: (x1,y1,x2,y2) -> (W-x2, y1, W-x1, y2)."""
    if len(boxes) == 0:
        return boxes
    return np.stack([width - boxes[:, 2], boxes[:, 1], width - boxes[:, 0], boxes[:, 3]], 1)


def fuse(views: Dict[ViewKey, ViewPred], theta, tail_mask: np.ndarray, image_size: int = 640):
    """Fuse the candidate sets of all views of one image into automatic labels.

    views     : {(teacher, size, flipped): (boxes_xyxy_px, scores, classes)} in the coordinates of the
                original image (flipped views already mapped back with `unflip`).
    theta     : 7 parameters (see module docstring).
    tail_mask : bool array, tail_mask[c] is True for a tail (rare) class.
    Returns boxes (N,4) px, agreement scores (N,), classes (N,).
    """
    from ensemble_boxes import weighted_boxes_fusion

    bl, sl, cl, wl = [], [], [], []
    for (t, s, _f), (b, sc, c) in views.items():
        w = view_weight(theta, t, s)
        if w < MIN_VIEW_WEIGHT:
            continue
        bl.append(np.clip(np.asarray(b, float) / image_size, 0, 1).tolist())
        sl.append(np.asarray(sc, float).tolist())
        cl.append(np.asarray(c, int).tolist())
        wl.append(w)
    if not wl or sum(len(x) for x in bl) == 0:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int)
    b, s, c = weighted_boxes_fusion(bl, sl, cl, weights=wl, iou_thr=float(theta[4]),
                                    skip_box_thr=0.0, conf_type="avg")
    b, s, c = np.asarray(b) * image_size, np.asarray(s), np.asarray(c).astype(int)
    keep = s >= np.where(np.asarray(tail_mask)[c], theta[6], theta[5])
    return b[keep], s[keep], c[keep]
