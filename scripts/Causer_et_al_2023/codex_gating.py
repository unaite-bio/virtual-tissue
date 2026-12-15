#!/usr/bin/env python
"""CODEX cell typing by gating, as fixed in configs/causer2023_concordance_spec.yaml (codex_typing).

Protein data only: no RNA, labels or cross-modal scores are read.

  threshold   per marker, 2-component Gaussian mixture on log1p(cell mean) over all cells; threshold =
              point between the two component means where the posterior of the high component is 0.5
  hierarchy   PanCK+ -> tumour_epithelium; CD68+ -> myeloid; CD45+ -> lymphoid; else stroma_other
  flags       KI67+ (proliferating, within tumour_epithelium: report only);
              CD3e+ (T cell, within lymphoid: exploratory, report only)

Writes <store>_codex_types.csv (one row per cell, same order as cell_protein.h5ad) and a figure.
Usage: python scripts/Causer_et_al_2023/codex_gating.py [spec.yaml]
"""

import sys
from pathlib import Path

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import yaml
from sklearn.mixture import GaussianMixture

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SPEC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs/causer2023_concordance_spec.yaml"
spec = yaml.safe_load(SPEC.read_text())
STORE = ROOT / spec["store"]
GATE = ["PANCK", "CD68", "CD45", "KI67", "CD3e"]  # last two: flags only

c = ad.read_h5ad(STORE / "cell_protein.h5ad")
M = list(c.var_names)
L = pd.DataFrame(np.log1p(np.asarray(c.X, float)), columns=M, index=c.obs_names)


def gmm_threshold(v):
    g = GaussianMixture(2, random_state=0, n_init=5).fit(v[:, None])
    lo, hi = np.argsort(g.means_.ravel())
    grid = np.linspace(g.means_[lo, 0], g.means_[hi, 0], 5001)
    post = g.predict_proba(grid[:, None])[:, hi]
    t = grid[np.argmin(np.abs(post - 0.5))]
    return (
        t,
        g.means_.ravel()[[lo, hi]],
        np.sqrt(g.covariances_.ravel()[[lo, hi]]),
        g.weights_[[lo, hi]],
    )


thr, fits = {}, {}
for m in GATE:
    t, mu, sd, w = gmm_threshold(L[m].to_numpy())
    thr[m], fits[m] = t, (mu, sd, w)
pos = pd.DataFrame({m: L[m] > thr[m] for m in GATE})

ctype = np.select(
    [pos.PANCK, pos.CD68, pos.CD45],
    ["tumour_epithelium", "myeloid", "lymphoid"],
    default="stroma_other",
)
out = pd.DataFrame(
    {
        "cell_type": ctype,
        "proliferating": pos.PANCK & pos.KI67,
        "t_cell_exploratory": (ctype == "lymphoid") & pos.CD3e,
        **{f"{m}_pos": pos[m] for m in GATE},
    },
    index=c.obs_names,
)

# --- report
print(f"spec {SPEC.name} v{spec['spec_version']} ({spec['status']}); {len(out):,} cells\n")
print("thresholds (log1p cell mean)          low mean  high mean  high weight  % cells positive")
for m in GATE:
    mu, sd, w = fits[m]
    print(
        f"  {m:6s} {thr[m]:6.3f}                         {mu[0]:6.2f}    {mu[1]:6.2f}      {w[1]:.2f}       {100 * pos[m].mean():5.1f}"
    )
print("\ncell types")
vc = out.cell_type.value_counts()
for k, v in vc.items():
    print(f"  {k:18s} {v:6d}  {100 * v / len(out):5.1f}%")
print(
    f"  proliferating tumour/epithelium: {out.proliferating.sum()} ({100 * out.proliferating.sum() / vc['tumour_epithelium']:.1f}% of tumour_epithelium)"
)
print(
    f"  exploratory T cells (CD3e+ lymphoid): {out.t_cell_exploratory.sum()} ({100 * out.t_cell_exploratory.sum() / vc.get('lymphoid', 1):.1f}% of lymphoid)"
)
print("\nlineage double-positives (resolved by hierarchy)")
for a, b in [("PANCK", "CD45"), ("PANCK", "CD68"), ("CD68", "CD45")]:
    both = (pos[a] & pos[b]).mean()
    exp = pos[a].mean() * pos[b].mean()
    print(f"  {a}+{b}+: {100 * both:5.1f}% of cells (independence {100 * exp:5.1f}%)")

dst = STORE.parent / f"{STORE.name}_codex_types.csv"
out.to_csv(dst)
print("\nwrote", dst)

# --- figure: histograms with thresholds + native-frame type map
fig = plt.figure(figsize=(20, 9))
for i, m in enumerate(GATE):
    ax = fig.add_subplot(2, 5, i + 1)
    ax.hist(L[m], bins=150, color="0.6")
    ax.axvline(thr[m], color="crimson")
    ax.set_title(f"{m}: thr {thr[m]:.2f}, {100 * pos[m].mean():.0f}% +")
    ax.set_xlabel("log1p(cell mean)")
ax = fig.add_subplot(2, 1, 2)
xy = c.obsm["spatial_codex_native_um"]
col = {
    "tumour_epithelium": "#a0522d",
    "lymphoid": "#7b4fa0",
    "myeloid": "#5aa05a",
    "stroma_other": "#d9d9d9",
}
for k in ["stroma_other", "tumour_epithelium", "myeloid", "lymphoid"]:
    s = out.cell_type.to_numpy() == k
    ax.scatter(xy[s, 0], xy[s, 1], s=0.4, c=col[k], label=f"{k} ({s.sum()})", rasterized=True)
ax.set_aspect("equal")
ax.invert_yaxis()
ax.legend(markerscale=15, loc="upper right")
ax.set_title("CODEX gated cell types (native CODEX frame, um)")
plt.tight_layout()
fig.savefig(STORE.parent / f"{STORE.name}_codex_types.png", dpi=70)
