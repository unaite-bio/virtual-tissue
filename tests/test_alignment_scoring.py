"""The per-spot statistics the concordance scorers rest on (scripts/alignment_scoring.py)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from alignment_scoring import SPOT_RADIUS_UM, gi_star, kernel_panck, pval, ring, smoothed_peak

PITCH = 100.0  # Visium centre-to-centre distance, um


def hex_spots(rows=14, cols=14):
    r, c = np.mgrid[0:rows, 0:cols]
    return np.c_[
        c.ravel() * PITCH + (r.ravel() % 2) * PITCH / 2, r.ravel() * PITCH * np.sqrt(3) / 2
    ]


def test_gi_star_marks_a_cluster_and_nothing_far_from_it():
    spots = hex_spots()
    centre = spots[np.argmin(np.linalg.norm(spots - spots.mean(0), axis=1))]
    dist = np.linalg.norm(spots - centre, axis=1)
    cluster = dist <= PITCH + 1  # a spot and its 6 neighbours
    nbr = cKDTree(spots).query(spots, k=7)[1]
    hot = gi_star(cluster.astype(float), nbr) > 1.96
    assert hot[cluster].all()
    # Gi* sums over self + 6 neighbours, so a spot touching the cluster can be hot; beyond that, none
    assert not hot[dist > 2 * PITCH + 1].any()


def test_gi_star_matches_a_hand_computed_value():
    # n = 5, weights on self + 1 neighbour (W = 2); mean 0.2, S = sqrt(0.2 - 0.04) = 0.4,
    # denominator 0.4 * sqrt((5*2 - 2**2) / 4) = 0.4 * sqrt(1.5)
    v = np.array([1.0, 0, 0, 0, 0])
    nbr = np.array([[0, 1], [1, 0], [2, 3], [3, 4], [4, 3]])
    z = gi_star(v, nbr)
    assert z[0] == pytest.approx((1 - 0.4) / (0.4 * np.sqrt(1.5)))
    assert z[2] == pytest.approx((0 - 0.4) / (0.4 * np.sqrt(1.5)))


def test_gi_star_is_zero_mean_for_a_random_field():
    spots = hex_spots(30, 30)
    nbr = cKDTree(spots).query(spots, k=7)[1]
    z = gi_star(np.random.default_rng(0).normal(size=len(spots)), nbr)
    assert abs(z.mean()) < 0.1 and 0.8 < z.std() < 1.2


def test_kernel_panck_spot_with_no_cells_nearby_scores_the_slide_wide_fraction():
    rng = np.random.default_rng(0)
    cells = rng.uniform(0, 500, size=(400, 2))
    pos = rng.random(400) < 0.3
    far = np.array([[5000.0, 5000.0]])  # beyond the 3-sigma cut-off of every cell
    assert kernel_panck(cells, far, pos)[0] == pytest.approx(pos.mean())


def test_kernel_panck_with_fewer_cells_in_range_than_k():
    # 3 positive cells near the spot, 97 negative cells far away: the query returns 17 missing
    # neighbours (index n), which must carry no weight rather than read another cell
    near = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 20.0]])
    cells = np.r_[near, np.full((97, 2), 10_000.0)]
    pos = np.r_[np.ones(3, bool), np.zeros(97, bool)]
    w = np.exp(-0.5 * (np.linalg.norm(near, axis=1) / SPOT_RADIUS_UM) ** 2)
    expected = (w.sum() + pos.mean()) / (w.sum() + 1)
    assert kernel_panck(cells, np.zeros((1, 2)), pos)[0] == pytest.approx(expected)


def test_ring_lists_every_direction_at_every_distance():
    shifts = ring([500, 750, 1000], 16)
    assert len(shifts) == 48
    assert [d for d, _, _ in shifts[:16]] == [500] * 16
    assert np.allclose([np.hypot(*s) for d, _, s in shifts], [d for d, _, _ in shifts])


def test_pval_counts_nan_nulls_as_exceeding():
    assert pval(0.5, [0.1, 0.2, 0.3]) == pytest.approx(1 / 4)
    assert pval(0.5, [0.1, 0.5, np.nan]) == pytest.approx(3 / 4)


def test_smoothed_peak_finds_the_bump_and_adds_the_column():
    surf = pd.DataFrame(
        [{"dx": dx, "dy": dy} for dx in range(-100, 101, 25) for dy in range(-100, 101, 25)]
    )
    surf["score"] = np.exp(-((surf.dx - 50) ** 2 + surf.dy**2) / (2 * 40**2))
    peak = smoothed_peak(surf, "score")
    assert (peak.dx, peak.dy) == (50, 0) and "score_smoothed" in surf
