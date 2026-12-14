#!/usr/bin/env python
"""Paired bootstrap of AUC_fixed differences between CODEX placements (report-only diagnostic).

Placements (from the comparison notebook's saved scoring state): rigid 204 deg outline fit, rigid 209 deg
NCC fit, SimpleITK affine + B-spline 4x4; plus the 4x4 placement translated by 25/50/100 um (AUC averaged
over 16 directions). Same fixed spot set (carcinoma vs lymphocyte) for all; each placement's per-spot
kernel PanCK+ score is computed once, then spots are resampled:
  iid    stratified by class (spots treated as independent; optimistic)
  block  300 um spatial blocks (keeps neighbouring spots together; honest about spatial correlation)

Usage: python scripts/bootstrap_auc.py [n_boot]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from alignment_scoring import CARCINOMA, LYMPHOCYTE, kernel_panck, score_alignment

N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
BLOCK_UM = 300
z = np.load(ROOT / "data/aligned_files/valis_mar21/scoring_state.npz")
spots, lab, pan = z["spots_p2"], z["lab"], z["pan_pos"]
to_um = lambda p: (p + [z["X0"], z["Y0"]]) * z["um_per_hires"]

place = {
    "rigid 204": to_um(z["cells_init"]),
    "rigid 209 (NCC)": z["ncc_xy_um"],
    "B-spline 4x4": to_um(z["sitk_best_px"]),
}
for name, xy in place.items():  # must reproduce the comparison notebook's numbers
    print(f"{name:16s} AUC_fixed {score_alignment(xy, spots, lab, pan)[0]['AUC_fixed']:.3f}")

keep = np.isin(lab, [CARCINOMA, LYMPHOCYTE])
y, sp = (lab[keep] == CARCINOMA), spots[keep]
S = {k: kernel_panck(v, sp, pan) for k, v in place.items()}
th = np.arange(16) * np.pi / 8
for d in [25, 50, 100]:
    S[f"4x4 shifted {d} um"] = np.stack(
        [kernel_panck(place["B-spline 4x4"] + d * np.c_[np.cos(t), np.sin(t)], sp, pan) for t in th]
    )


def auc(score, idx):
    """Mann-Whitney AUC on resampled spots; score may be (n,) or (k, n) (mean over rows)."""
    s = np.atleast_2d(score)[:, idx]
    pos = y[idx]
    r = np.apply_along_axis(rankdata, 1, s)
    n1, n0 = pos.sum(), (~pos).sum()
    return float(np.mean((r[:, pos].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)))


rng = np.random.default_rng(0)
ci, li = np.flatnonzero(y), np.flatnonzero(~y)
blk = np.floor(sp / BLOCK_UM).astype(int)
_, block_id = np.unique(blk, axis=0, return_inverse=True)
blocks = [np.flatnonzero(block_id.ravel() == b) for b in range(block_id.max() + 1)]


def draw(kind):
    if kind == "iid":
        return np.r_[rng.choice(ci, len(ci)), rng.choice(li, len(li))]
    while True:  # resample blocks until both classes are present
        idx = np.concatenate([blocks[b] for b in rng.integers(len(blocks), size=len(blocks))])
        if y[idx].any() and (~y[idx]).any():
            return idx


pairs = [
    ("B-spline 4x4", "rigid 209 (NCC)"),
    ("B-spline 4x4", "rigid 204"),
    ("rigid 209 (NCC)", "rigid 204"),
    ("B-spline 4x4", "4x4 shifted 25 um"),
    ("B-spline 4x4", "4x4 shifted 50 um"),
    ("B-spline 4x4", "4x4 shifted 100 um"),
]
full = np.arange(len(y))
rows = []
for kind in ["iid", "block"]:
    idxs = [draw(kind) for _ in range(N_BOOT)]
    for a, b in pairs:
        d = np.array([auc(S[a], i) - auc(S[b], i) for i in idxs])
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(
            {
                "bootstrap": kind,
                "comparison": f"{a} - {b}",
                "diff": auc(S[a], full) - auc(S[b], full),
                "ci_lo": lo,
                "ci_hi": hi,
                "p_le_0": (1 + (d <= 0).sum()) / (1 + N_BOOT),
            }
        )

out = pd.DataFrame(rows)
print(
    f"\n{len(ci)} carcinoma, {len(li)} lymphocyte spots; {len(blocks)} blocks of {BLOCK_UM} um; {N_BOOT} draws"
)
print(out.round(3).to_string(index=False))
dst = ROOT / "data/aligned_files/causer2023_store/S01_MAR21_piece2_bootstrap_auc.csv"
out.to_csv(dst, index=False)
print("wrote", dst)
