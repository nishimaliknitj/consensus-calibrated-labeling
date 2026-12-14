"""Label-quality metrics: class-aware one-to-one greedy matching at IoU >= 0.5,
and the size bins of the scale analysis (paper, Sec. IV-B)."""
from __future__ import annotations

import numpy as np


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0]); iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2]); iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(pred_boxes, pred_cls, gt_boxes, gt_cls, thr: float = 0.5):
    """Return (tp per prediction, hit per ground-truth box)."""
    pb, gb = np.asarray(pred_boxes, float).reshape(-1, 4), np.asarray(gt_boxes, float).reshape(-1, 4)
    pc, gc = np.asarray(pred_cls, int), np.asarray(gt_cls, int)
    tp = np.zeros(len(pb), bool); hit = np.zeros(len(gb), bool)
    if len(pb) and len(gb):
        iou = iou_matrix(pb, gb)
        iou[pc[:, None] != gc[None, :]] = 0
        for i in np.argsort(-iou.max(1)):
            j = np.where(~hit & (iou[i] >= thr))[0]
            if len(j):
                j = j[np.argmax(iou[i, j])]; hit[j] = True; tp[i] = True
    return tp, hit


def prf1(n_tp: int, n_pred: int, n_gt: int):
    p = n_tp / n_pred if n_pred else 0.0
    r = n_tp / n_gt if n_gt else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


SIZE_BINS = (("tiny", 0, 16), ("small", 16, 32), ("medium", 32, 96), ("large", 96, float("inf")))


def size_bin(w: float, h: float) -> str:
    """s = sqrt(w h) in pixels at the 640 x 640 detector input; half-open bins."""
    s = (w * h) ** 0.5
    return next(name for name, lo, hi in SIZE_BINS if lo <= s < hi)
