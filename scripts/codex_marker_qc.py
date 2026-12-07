#!/usr/bin/env python
"""Protein-only QC of the CODEX markers in a store frame (no RNA used, so marker inclusion for the
RNA-protein concordance test can be decided before looking at concordance).

Per marker:
  tiling_x_null      within-tile intensity pattern (eta^2 of 10x10 tile-phase bins on the residual after
                     subtracting the mean of cells within 100 um) at the instrument tile step, divided by
                     the median over 30 random periods. ~1 = no tiling.
  spot_scale_signal  eta^2 of 55 um bins (how much of the variance is spatial at spot scale)
  ashman_D           separation of a 2-component GMM on log1p intensity (>2 = separated; a skewed
                     unimodal distribution can also score high, so weak evidence on its own)
  p99_p50            dynamic range on the raw scale
  nuc_minus_ring     median log1p(nucleus mean) - log1p(cytoplasm-ring mean) in the marker's top 5% cells
                     (membrane/cytoplasmic markers should be < 0, nuclear markers > 0)
  channel, cycle     from the qptiff metadata

CD20 diagnostics: what the brightest CD20 cells look like on PanCK / CD45 / HLA-DR / DAPI.

Usage: python scripts/codex_marker_qc.py [store_dir] [qptiff]
"""

import re
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import tifffile
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr
from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[1]
STORE = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else ROOT / "data/aligned_files/causer2023_store/S01_MAR21_piece2"
)
QPTIFF = (
    Path(sys.argv[2])
    if len(sys.argv) > 2
    else ROOT / "data/Causer_et_al_2023/CODEX_S01/Experiment_240522_Jaz(8_9).qptiff"
)

c = ad.read_h5ad(STORE / "cell_protein.h5ad")
M = list(c.var_names)
L = np.log1p(np.asarray(c.X, float))
nuc, ring = np.log1p(c.layers["nucleus_mean"]), np.log1p(c.layers["cytoplasm_mean"])
xy = c.obsm["spatial_codex_native_um"]  # native CODEX um: the tile grid lives in this frame

# --- instrument metadata: tile step and channel/cycle per marker
with tifffile.TiffFile(QPTIFF) as t:
    desc = t.pages[0].description
um_px = float(re.search(r"<Resolution_nm>(.*?)</Resolution_nm>", desc).group(1)) / 1000
tw, th = (
    int(re.search(f"<{k}>(.*?)</{k}>", desc).group(1)) for k in ("TileWidth_px", "TileHeight_px")
)
overlap = float(re.search(r"<TileOverlap>(.*?)</TileOverlap>", desc).group(1))
step_x, step_y = tw * um_px * (1 - overlap), th * um_px * (1 - overlap)
chan = {}
for cyc in re.findall(r"<Cycle>(.*?)</Cycle>", desc, re.DOTALL):
    k = re.search(r"<Index>(\d+)</Index>", cyc).group(1)
    for name, dye in re.findall(
        r"<MarkerName>(.*?)</MarkerName>.*?<DyeName>(.*?)</DyeName>", cyc, re.DOTALL
    ):
        if name not in ("Blank", "Empty", "DAPI"):
            chan[name.split("-BX")[0].split("-CX")[0]] = (dye.split()[-1], int(k))
chan["DAPI"] = ("DAPI", 0)
print(
    f"tile step {step_x:.0f} x {step_y:.0f} um ({tw}x{th} px, {um_px:.4f} um/px, overlap {overlap})"
)

# --- per-marker metrics
nb = cKDTree(xy).query_ball_point(xy, r=100)
rng = np.random.default_rng(0)
null_periods = [(rng.uniform(300, 700), rng.uniform(250, 550)) for _ in range(30)]


def resid(v):
    return v - np.array([v[h].mean() for h in nb])


def eta2_phase(r, px, py, k=10):
    bx = np.minimum(((xy[:, 0] % px) / px * k).astype(int), k - 1)
    by = np.minimum(((xy[:, 1] % py) / py * k).astype(int), k - 1)
    b = bx * k + by
    mu = np.bincount(b, r, k * k) / np.maximum(np.bincount(b, minlength=k * k), 1)
    return np.var(mu[b]) / np.var(r)


def eta2_bins(v, s):
    _, inv = np.unique(
        (xy[:, 0] // s).astype(int) * 100000 + (xy[:, 1] // s).astype(int), return_inverse=True
    )
    return np.var((np.bincount(inv, v) / np.bincount(inv))[inv]) / np.var(v)


rows = []
for j, m in enumerate(M):
    v = L[:, j]
    r = resid(v)
    e = eta2_phase(r, step_x, step_y)
    g = GaussianMixture(2, random_state=0).fit(v[:, None])
    mu, sd = g.means_.ravel(), np.sqrt(g.covariances_.ravel())
    raw = np.expm1(v)
    top = v > np.quantile(v, 0.95)
    rows.append(
        {
            "marker": m,
            "channel": chan[m][0],
            "cycle": chan[m][1],
            "tiling_x_null": e / np.median([eta2_phase(r, *p) for p in null_periods]),
            "spot_scale_signal": eta2_bins(v, 55),
            "ashman_D": np.sqrt(2) * abs(mu[0] - mu[1]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2),
            "p99_p50": np.percentile(raw, 99) / np.percentile(raw, 50),
            "nuc_minus_ring": np.median(nuc[top, j] - ring[top, j]),
        }
    )
res = pd.DataFrame(rows).set_index("marker")

# spot-scale (55 um bins) Spearman between markers
_, inv = np.unique(
    (xy[:, 0] // 55).astype(int) * 100000 + (xy[:, 1] // 55).astype(int), return_inverse=True
)
S = pd.DataFrame(
    np.array([np.bincount(inv, L[:, j]) / np.bincount(inv) for j in range(len(M))]).T, columns=M
)
corr = S.corr("spearman")

pd.set_option("display.width", 200)
print("\n", res.round(2).to_string())
print("\nspot-scale (55 um bins) Spearman between markers\n", corr.round(2).to_string())

# --- CD20 diagnostics
df = pd.DataFrame(L, columns=M)
pct = lambda s, mask: 100 * rankdata(s)[mask].mean() / len(s)
top = df.CD20 > df.CD20.quantile(0.95)
bcell = (
    (df.CD20 > df.CD20.quantile(0.9))
    & (df.CD45 > df.CD45.quantile(0.7))
    & (df["HLA-DR"] > df["HLA-DR"].quantile(0.7))
    & (df.PANCK < df.PANCK.quantile(0.3))
)
print("\nCD20 diagnostics (cell level)")
for b in ["PANCK", "DAPI", "CD45", "HLA-DR"]:
    print(f"  Spearman CD20~{b}: {spearmanr(df.CD20, df[b]).statistic:+.2f}")
print(
    f"  top 5% CD20 cells: {100 * (top & (df.PANCK > df.PANCK.median())).sum() / top.sum():.0f}% PanCK above median; "
    f"mean percentile CD45 {pct(df.CD45, top):.0f}, HLA-DR {pct(df['HLA-DR'], top):.0f}, DAPI {pct(df.DAPI, top):.0f}"
)
print(
    f"  B-cell-like (CD20 hi, CD45 hi, HLA-DR hi, PanCK lo): {bcell.sum()} cells ({100 * bcell.mean():.2f}%)"
)

out = STORE.parent / f"{STORE.name}_marker_qc.csv"
res.join(corr.add_prefix("rho_")).to_csv(out)
print("\nwrote", out)
