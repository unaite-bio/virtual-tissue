#!/usr/bin/env python
"""Bootstrap the residual global offset of the registered CODEX placement (report-only diagnostic).

For each metric, the score is computed on a 2D translation grid (-100..100 um, 10 um steps), smoothed
(Gaussian, sigma 25 um, as the spec's peak estimate) and its argmax taken as the offset estimate. Spots are
resampled in 300 um spatial blocks; the spread of argmax locations gives a confidence region for the offset.

Metrics:
  AUC        fixed-set carcinoma vs lymphocyte, kernel PanCK+ fraction (log1p PANCK > 1.2)
  edge2      macro Spearman, SpaCET vs CODEX type fractions (tumour_epithelium, lymphoid, myeloid)
  rna_prot   Spearman, spot protein vs RNA of the encoding genes (CP10k summed), per marker and macro over
             the primary tier. Spot protein = Gaussian-weighted mean log1p intensity of the 20 nearest cells
             (sigma 27.5 um, cut at 82.5 um) instead of rna_protein_concordance.py's 27.5 um ball mean, so
             every spot has a value at every shift.

Usage: python scripts/bootstrap_offset.py [n_boot]
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from alignment_scoring import CARCINOMA, LYMPHOCYTE, SPOT_RADIUS_UM

N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 500
BLOCK_UM, SIGMA = 300, SPOT_RADIUS_UM
spec = yaml.safe_load((ROOT / "configs/causer2023_concordance_spec.yaml").read_text())
STORE = ROOT / spec["store"]
comps = spec["compartments"]
PAIRS = {  # primary tier (spec / marker QC) + HLA-DR (the one shift-sensitive marker so far)
    "PANCK": ["KRT5", "KRT8", "KRT13", "KRT14", "KRT18"],
    "CD68": ["CD68"],
    "CD107a": ["LAMP1"],
    "CD45": ["PTPRC"],
    "KI67": ["MKI67"],
    "HLA-DR": ["HLA-DRA", "HLA-DRB1"],
}
PRIMARY = ["PANCK", "CD68", "CD107a", "CD45", "KI67"]

rna = ad.read_h5ad(STORE / "spot_rna.h5ad")
spots = rna.obsm["spatial"]
lab = rna.obs["pathologist_annotation"].astype(str).to_numpy()
cells = ad.read_h5ad(STORE / "cell_protein.h5ad")
xy = np.asarray(cells.obsm["spatial"])
L = np.log1p(np.asarray(cells.X, float))
var = list(cells.var_names)
types = pd.read_csv(f"{STORE}_codex_types.csv", index_col=0)["cell_type"].to_numpy()
props = pd.read_csv(f"{STORE}_spacet_props.csv", index_col=0).loc[rna.obs_names]

counts = rna.X.tocsc()
cp10k = counts.multiply(1e4 / np.asarray(counts.sum(1))).tocsc()
rna_of = {
    m: np.asarray(cp10k[:, rna.var_names.get_indexer(g)].sum(1)).ravel() for m, g in PAIRS.items()
}
G2 = spec["edges"]["edge2_visium_vs_codex"]["gating_compartments"]
deconv = {c: props[comps[c]["deconvolution"]].sum(1).to_numpy() for c in G2}

# Per-cell indicators / values whose kernel average per spot we need at each shift
feats = {"pan": (L[:, var.index("PANCK")] > 1.2).astype(float)}
feats |= {f"type_{c}": (types == c).astype(float) for c in G2}
feats |= {f"prot_{m}": L[:, var.index(m)] for m in PAIRS}

grid = np.array([(dx, dy) for dx in range(-100, 101, 10) for dy in range(-100, 101, 10)], float)
tree = cKDTree(xy)
V = {k: np.empty((len(grid), len(spots))) for k in feats}
for g, s in enumerate(grid):  # moving cells by +s == querying spots at -s
    d, i = tree.query(spots - s, k=20, distance_upper_bound=3 * SIGMA)
    ok = np.isfinite(d)
    w = np.where(ok, np.exp(-0.5 * (np.where(ok, d, 0) / SIGMA) ** 2), 0.0)
    i = np.minimum(i, len(xy) - 1)
    for k, f in feats.items():
        num = (w * np.where(ok, f[i], 0)).sum(1)
        if k.startswith("prot_"):  # plain weighted mean; spots with no cells get the slide mean
            V[k][g] = np.where(w.sum(1) > 0, num / np.maximum(w.sum(1), 1e-12), f.mean())
        else:  # kernel_panck: shrink to slide rate with weight of one cell
            V[k][g] = (num + f.mean()) / (w.sum(1) + 1)

is_car, is_lym = lab == CARCINOMA, lab == LYMPHOCYTE
W = np.exp(-0.5 * (np.linalg.norm(grid[:, None] - grid[None], axis=2) / 25) ** 2)
W /= W.sum(1, keepdims=True)


def spearman_rows(A, b):
    """Spearman of each row of A (shifts x spots) with vector b."""
    ra = rankdata(A, axis=1)
    rb = rankdata(b)
    ra -= ra.mean(1, keepdims=True)
    rb = rb - rb.mean()
    return (ra @ rb) / np.sqrt((ra**2).sum(1) * (rb**2).sum())


def auc_rows(A, pos, neg):
    """AUC (pos vs neg spots) of each row of A."""
    s = np.concatenate([A[:, pos], A[:, neg]], axis=1)
    r = rankdata(s, axis=1)
    n1, n0 = len(pos), len(neg)
    return (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def surfaces(idx):
    """Score surface over the shift grid for every metric, on resampled spot indices idx."""
    out = {}
    pos, neg = idx[is_car[idx]], idx[is_lym[idx]]
    out["AUC"] = auc_rows(V["pan"], pos, neg)
    out["edge2"] = np.mean(
        [spearman_rows(V[f"type_{c}"][:, idx], deconv[c][idx]) for c in G2], axis=0
    )
    rp = {m: spearman_rows(V[f"prot_{m}"][:, idx], rna_of[m][idx]) for m in PAIRS}
    out["rna_prot_primary"] = np.mean([rp[m] for m in PRIMARY], axis=0)
    out |= {f"rna_prot_{m}": rp[m] for m in PAIRS}
    return out


def peak(surface):
    return grid[np.argmax(W @ surface)]


full = np.arange(len(spots))
obs = surfaces(full)
zero = int(np.flatnonzero((grid == 0).all(1))[0])

blk = np.floor(spots / BLOCK_UM).astype(int)
_, bid = np.unique(blk, axis=0, return_inverse=True)
blocks = [np.flatnonzero(bid.ravel() == b) for b in range(bid.max() + 1)]
rng = np.random.default_rng(0)
peaks = {k: [] for k in obs}
for _ in range(N_BOOT):
    while True:
        idx = np.concatenate([blocks[b] for b in rng.integers(len(blocks), size=len(blocks))])
        if is_car[idx].any() and is_lym[idx].any():
            break
    for k, s in surfaces(idx).items():
        peaks[k].append(peak(s))

rows = []
for k, s in obs.items():
    p = np.array(peaks[k])
    r = np.linalg.norm(p, axis=1)
    sm = W @ s
    rows.append(
        {
            "metric": k,
            "score_at_0": s[zero],
            "smoothed_range": sm.max() - sm.min(),
            "peak_dx": peak(s)[0],
            "peak_dy": peak(s)[1],
            "offset_um": np.linalg.norm(peak(s)),
            "boot_offset_median": np.median(r),
            "boot_offset_95": np.percentile(r, 95),
            "frac_at_grid_edge": np.mean((np.abs(p) >= 100).any(1)),
        }
    )
res = pd.DataFrame(rows)
print(f"{len(blocks)} blocks of {BLOCK_UM} um, {N_BOOT} draws, grid +-100 um at 10 um\n")
print(res.round(3).to_string(index=False))
dst = STORE.parent / f"{STORE.name}_bootstrap_offset.csv"
res.to_csv(dst, index=False)
print("wrote", dst)
