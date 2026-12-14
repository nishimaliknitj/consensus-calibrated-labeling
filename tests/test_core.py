import importlib.util

import numpy as np
import pytest

from cclabel import d4, metrics
from cclabel.consensus import THETA_BOUNDS, THETA_DEFAULT, unflip, view_weight
from cclabel.pso import decode, encode, pso


@pytest.mark.parametrize("k,flip", d4.all_transforms())
def test_cell_map_matches_image_transform(k, flip):
    g = 5
    grid = np.arange(g * g).reshape(g, g)  # grid[row, col]
    out = d4.transform_image(grid, k, flip)
    for row in range(g):
        for col in range(g):
            c2, r2 = d4.cell_map((col, row), g, k, flip)
            assert out[r2, c2] == grid[row, col]


@pytest.mark.parametrize("k,flip", d4.all_transforms())
def test_side_perm_is_permutation(k, flip):
    p = d4.side_perm(k, flip)
    assert sorted(p.values()) == sorted(d4.SIDES)


def test_side_perm_quarter_turn():
    assert d4.side_perm(1, False) == {"l": "t", "t": "r", "r": "b", "b": "l"}
    assert d4.side_perm(0, True) == {"l": "r", "t": "t", "r": "l", "b": "b"}


def test_unflip_roundtrip():
    b = np.array([[10.0, 5.0, 50.0, 40.0]])
    assert np.allclose(unflip(unflip(b, 640), 640), b)
    assert np.allclose(unflip(b, 640), [[590.0, 5.0, 630.0, 40.0]])


def test_view_weight():
    t = (0.5, 1.0, 1.0, 0.2, 0.55, 0.2, 0.2)
    assert view_weight(t, 0, 640) == 0.5
    assert view_weight(t, 0, 960) == pytest.approx(0.1)


def test_match_and_f1():
    gt = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    pred = np.array([[0, 0, 10, 10], [20, 20, 30, 30], [50, 50, 60, 60]], float)
    tp, hit = metrics.match(pred, [0, 1, 0], gt, [0, 0])
    assert tp.tolist() == [True, False, False] and hit.tolist() == [True, False]
    p, r, f1 = metrics.prf1(tp.sum(), len(pred), len(gt))
    assert (p, r) == (pytest.approx(1 / 3), 0.5) and f1 == pytest.approx(0.4)


def test_size_bins():
    assert metrics.size_bin(15, 15) == "tiny"
    assert metrics.size_bin(16, 16) == "small"
    assert metrics.size_bin(32, 32) == "medium"
    assert metrics.size_bin(96, 96) == "large"


def test_pso_finds_optimum():
    target = np.array([0.3, 0.6, 0.9, 0.5, 0.55, 0.25, 0.1])
    best, val, hist = pso(lambda th: -np.sum((th - target) ** 2), THETA_BOUNDS, x0=THETA_DEFAULT,
                          n_particles=20, n_iter=60, seed=1)
    assert val > -0.01 and hist == sorted(hist)
    assert np.allclose(decode(encode(THETA_DEFAULT, THETA_BOUNDS), THETA_BOUNDS), THETA_DEFAULT)


@pytest.mark.skipif(importlib.util.find_spec("ensemble_boxes") is None, reason="ensemble-boxes not installed")
def test_fuse_keeps_agreed_box_and_drops_single_view_box():
    from cclabel.consensus import fuse
    car = np.array([[100, 100, 140, 130]], float)
    views = {(t, s, f): (car + t, np.array([0.8]), np.array([0])) for t in range(3) for s in (640, 960) for f in (0, 1)}
    views[(0, 640, 0)] = (np.vstack([car, [[400, 400, 420, 420]]]), np.array([0.8, 0.3]), np.array([0, 0]))
    b, s, c = fuse(views, THETA_DEFAULT, tail_mask=np.array([False]))
    assert len(b) == 1 and abs(b[0, 0] - 101) < 2
