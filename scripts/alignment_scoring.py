"""Alignment QC: CODEX PanCK+ signal vs pathologist carcinoma/lymphocyte spot labels.

Two versions of the AUC are returned side by side:

legacy (``AUC_ge3``)
    PanCK+ fraction of cells within 27.5 um of each spot; only spots with >= 3 cells are scored.
    The scored spot set depends on the transform, so methods are not scored on the same spots.

fixed-set (``AUC_fixed``)
    1. Fixed spot set: every carcinoma / lymphocyte spot passed in, decided before any transform.
    2. Every spot gets a score: Gaussian-weighted PanCK+ fraction of its k nearest cells
       (sigma = spot radius, cut off at 3 sigma), shrunk towards the slide-wide PanCK+ rate with
       the weight of one cell at the spot centre. A spot with no cells nearby scores the
       slide-wide rate (uninformative) instead of being dropped.
    3. Coverage: fraction of the fixed spots with >= 3 cells within the spot radius, reported
       next to the AUC so a transform cannot lose spots silently.

Also the shared pieces of the concordance scorers (score_edge*.py): the shift ring, the null
p-value, the smoothed shift-curve peak and the Gi* hotspot score.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

SPOT_RADIUS_UM = 27.5
CARCINOMA, LYMPHOCYTE = "Invasive carcinoma", "Lymphocytes"


def kernel_panck(xy_um, spots_um, pan_pos, k=20, sigma=SPOT_RADIUS_UM, prior_weight=1.0):
    """Gaussian-weighted PanCK+ fraction per spot, shrunk to the slide-wide rate."""
    pan_pos = np.asarray(pan_pos, float)
    p0 = pan_pos.mean()
    d, i = cKDTree(xy_um).query(spots_um, k=k, distance_upper_bound=3 * sigma)
    found = np.isfinite(d)
    w = np.where(found, np.exp(-0.5 * (np.where(found, d, 0) / sigma) ** 2), 0.0)
    pos = np.where(found, pan_pos[np.minimum(i, len(pan_pos) - 1)], 0.0)
    return ((w * pos).sum(1) + prior_weight * p0) / (w.sum(1) + prior_weight)


def gi_star(v, nbr):
    """Getis-Ord Gi* z per spot with binary weights on the rows of `nbr` (self + k nearest)."""
    v = np.asarray(v, float)
    n, w = len(v), nbr.shape[1]
    s = np.sqrt((v**2).mean() - v.mean() ** 2)
    return (v[nbr].sum(1) - v.mean() * w) / (s * np.sqrt((n * w - w**2) / (n - 1)))


def ring(dists, k):
    """(distance, angle, (dx, dy)) for k equally spaced directions at each distance, distance-major."""
    th = np.arange(k) * 2 * np.pi / k
    return [(d, t, (d * np.cos(t), d * np.sin(t))) for d in dists for t in th]


def pval(observed, nulls):
    """One-sided (1 + #null >= observed) / (1 + n); a NaN null counts as >= (spec undefined_null)."""
    nulls = np.asarray(nulls, float)
    return (1 + np.sum(~(nulls < observed))) / (1 + len(nulls))


def smoothed_peak(surf, col, sigma=25.0):
    """Add surf[col + "_smoothed"], Gaussian-smoothed over the (dx, dy) shift grid; return its peak row."""
    v = surf[["dx", "dy"]].to_numpy()
    w = np.exp(-0.5 * (np.linalg.norm(v[:, None] - v[None], axis=2) / sigma) ** 2)
    surf[col + "_smoothed"] = w @ surf[col].to_numpy() / w.sum(1)
    return surf.iloc[int(np.argmax(surf[col + "_smoothed"].to_numpy()))]


def score_alignment(xy_um, spots_um, labels, pan_pos, hema_spot=None, min_cells=3):
    """Legacy and fixed-set AUCs for one placement of the CODEX cells (all in the same um frame)."""
    # imported here so the helpers above load without sklearn (CI's environment has none)
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels)
    pan_pos = np.asarray(pan_pos, bool)
    hits = cKDTree(xy_um).query_ball_point(spots_um, r=SPOT_RADIUS_UM)
    n = np.array([len(h) for h in hits])
    frac = np.array([pan_pos[h].mean() if len(h) else np.nan for h in hits])
    is_car, is_lym = labels == CARCINOMA, labels == LYMPHOCYTE
    fixed = is_car | is_lym

    # legacy: transform-dependent subset
    car, lym = is_car & (n >= min_cells), is_lym & (n >= min_cells)
    auc_ge3 = (
        roc_auc_score(np.r_[np.ones(car.sum()), np.zeros(lym.sum())], np.r_[frac[car], frac[lym]])
        if min(car.sum(), lym.sum()) >= 10
        else np.nan
    )

    # fixed-set: same spots for every transform, every spot scored
    kscore = kernel_panck(xy_um, spots_um, pan_pos)
    auc_fixed = roc_auc_score(is_car[fixed].astype(int), kscore[fixed])

    out = {
        "AUC_fixed": auc_fixed,
        "coverage": float((n[fixed] >= min_cells).mean()),
        "AUC_ge3": auc_ge3,
        "n_car_ge3": int(car.sum()),
        "n_lym_ge3": int(lym.sum()),
        "n_car_fixed": int(is_car.sum()),
        "n_lym_fixed": int(is_lym.sum()),
    }
    if hema_spot is not None:
        out["rho_haem"] = spearmanr(n, hema_spot).statistic
    return out, kscore
