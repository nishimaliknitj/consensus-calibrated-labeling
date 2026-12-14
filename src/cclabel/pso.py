"""Particle swarm optimisation of the 7 consensus parameters (paper, Sec. III-D).

Search in the normalised cube [0, 1]^d, decode linearly to the bounds.
Defaults: omega 0.7, c1 = c2 = 1.5, v_max 0.2, 10 particles x 10 iterations
(one particle starts at the default theta) = 110 fitness evaluations.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

import numpy as np


def decode(z, bounds):
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    return lo + np.clip(z, 0, 1) * (hi - lo)


def encode(theta, bounds):
    lo = np.array([b[0] for b in bounds]); hi = np.array([b[1] for b in bounds])
    return (np.asarray(theta, float) - lo) / (hi - lo)


def pso(fitness: Callable[[np.ndarray], float], bounds: Sequence[Tuple[float, float]],
        x0: Optional[Sequence[float]] = None, n_particles: int = 10, n_iter: int = 10,
        omega: float = 0.7, c1: float = 1.5, c2: float = 1.5, v_max: float = 0.2, seed: int = 0):
    """Maximise `fitness(theta)`. Returns (best_theta, best_value, history of best values)."""
    rng = np.random.default_rng(seed)
    d = len(bounds)
    z = rng.random((n_particles, d))
    if x0 is not None:
        z[0] = np.clip(encode(x0, bounds), 0, 1)
    v = rng.uniform(-v_max, v_max, (n_particles, d))
    f = np.array([fitness(decode(zi, bounds)) for zi in z])
    pbest, pval = z.copy(), f.copy()
    g = int(np.argmax(pval)); gbest, gval = pbest[g].copy(), float(pval[g])
    hist = [gval]
    for _ in range(n_iter):
        r1, r2 = rng.random((n_particles, d)), rng.random((n_particles, d))
        v = np.clip(omega * v + c1 * r1 * (pbest - z) + c2 * r2 * (gbest - z), -v_max, v_max)
        z = np.clip(z + v, 0, 1)
        f = np.array([fitness(decode(zi, bounds)) for zi in z])
        better = f > pval
        pbest[better], pval[better] = z[better], f[better]
        g = int(np.argmax(pval))
        if pval[g] > gval:
            gbest, gval = pbest[g].copy(), float(pval[g])
        hist.append(gval)
    return decode(gbest, bounds), gval, hist
