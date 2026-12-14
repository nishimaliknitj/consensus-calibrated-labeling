"""Toy example: 12 views agree on one car; one view alone sees a shadow. Consensus keeps the car only."""
import numpy as np

from cclabel import THETA_DEFAULT, fuse

car = np.array([[100, 100, 140, 130]], float)
views = {(t, s, f): (car + np.random.default_rng(t * 10 + f).normal(0, 1.5, car.shape), np.array([0.8]), np.array([0]))
         for t in range(3) for s in (640, 960) for f in (0, 1)}
b, sc, c = views[(0, 640, 0)]
views[(0, 640, 0)] = (np.vstack([b, [[400, 400, 420, 420]]]), np.array([0.8, 0.3]), np.array([0, 0]))

boxes, scores, classes = fuse(views, THETA_DEFAULT, tail_mask=np.array([False]))
print("kept boxes:", np.round(boxes, 1).tolist(), "agreement:", np.round(scores, 2).tolist())
