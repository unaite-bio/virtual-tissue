#!/usr/bin/env python
"""Edge 2 of configs/causer2023_concordance_spec.yaml: Visium deconvolution (SpaCET) vs CODEX cell types,
on the registered frame (SimpleITK affine + B-spline 4x4). Primary alignment test.

Per gating compartment, Spearman rho between SpaCET fraction and CODEX type fraction per spot; macro mean.
Displacement null (CODEX moved 500-1000 um) and shift curve (0-200 um) with peak estimate and coverage.

Usage: python scripts/score_edge2.py [spec.yaml]
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from alignment_scoring import SPOT_RADIUS_UM, kernel_panck

SPEC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs/causer2023_concordance_spec.yaml"
spec = yaml.safe_load(SPEC.read_text())
assert spec["status"] == "frozen", "spec must be frozen before scoring"
STORE = ROOT / spec["store"]
e2 = spec["edges"]["edge2_visium_vs_codex"]
comps = spec["compartments"]
GATE = e2["gating_compartments"]
REPORT = [c for c in e2["report_only"] if c in comps]  # stroma_other

rna = ad.read_h5ad(STORE / "spot_rna.h5ad")
spots = rna.obsm["spatial"]
props = pd.read_csv(f"{STORE}_spacet_props.csv", index_col=0).loc[rna.obs_names]
cells = ad.read_h5ad(STORE / "cell_protein.h5ad", backed="r")
xy = np.asarray(cells.obsm["spatial"])
types = pd.read_csv(f"{STORE}_codex_types.csv", index_col=0)
assert (types.index == cells.obs_names).all(), "codex_types rows must match cell_protein order"

deconv = {c: props[comps[c]["deconvolution"]].sum(1).to_numpy() for c in GATE + REPORT}
is_type = {c: (types["cell_type"] == c).to_numpy() for c in GATE + REPORT}


def score(shift=(0.0, 0.0)):
    """Per-compartment Spearman rho with CODEX cells displaced by shift (um)."""
    moved = xy + np.asarray(shift)
    rho = {
        c: spearmanr(deconv[c], kernel_panck(moved, spots, is_type[c])).statistic
        for c in GATE + REPORT
    }
    rho["macro"] = np.mean([rho[c] for c in GATE])
    n = np.array([len(h) for h in cKDTree(moved).query_ball_point(spots, r=SPOT_RADIUS_UM)])
    rho["coverage"] = (n >= 3).mean()
    return rho


def ring(dists, k):
    th = np.arange(k) * 2 * np.pi / k
    return [(d, t, (d * np.cos(t), d * np.sin(t))) for d in dists for t in th]


obs = score()

nm = spec["null_model"]
nulls = np.array([score(s)["macro"] for _, _, s in ring(nm["distances_um"], nm["directions"])])
assert len(nulls) == nm["n_null"]
p = (1 + np.sum(~(nulls < obs["macro"]))) / (
    1 + len(nulls)
)  # NaN counted as >= observed (undefined_null)

sc_ = spec["shift_curve"]
grid = ring([d for d in sc_["distances_um"] if d > 0], sc_["directions"])
surf = pd.DataFrame(
    [{"distance_um": 0, "direction_deg": 0.0, "dx": 0.0, "dy": 0.0, **obs}]
    + [
        {"distance_um": d, "direction_deg": np.degrees(t), "dx": s[0], "dy": s[1], **score(s)}
        for d, t, s in grid
    ]
)
# Gaussian-smoothed (sigma 25 um) macro over the shift grid, then argmax
v = surf[["dx", "dy"]].to_numpy()
w = np.exp(-0.5 * (np.linalg.norm(v[:, None] - v[None], axis=2) / 25) ** 2)
surf["macro_smoothed"] = w @ surf["macro"].to_numpy() / w.sum(1)
peak = surf.loc[surf["macro_smoothed"].idxmax()]

thr = spec["pass_criteria"]["P3_min_effect"]["edge2"]
P1, P2, P3 = p < 0.05, peak.distance_um <= 50, obs["macro"] >= thr
res = pd.DataFrame(
    [
        {"compartment": c, "rho": obs[c], "gating": c not in REPORT}
        for c in GATE + REPORT + ["macro"]
    ]
)
res.loc[res.compartment == "macro", ["null_median", "null_max", "n_null_nan", "p"]] = [
    np.nanmedian(nulls),
    np.nanmax(nulls),
    int(np.isnan(nulls).sum()),
    p,
]

print(res.round(3).to_string(index=False))
print(f"coverage at zero shift: {obs['coverage']:.3f}")
print(
    f"shift-curve peak: {peak.distance_um:.0f} um at {peak.direction_deg:.0f} deg "
    f"(smoothed macro {peak.macro_smoothed:.3f} vs {surf.macro_smoothed.iloc[0]:.3f} at zero)"
)
print(surf.groupby("distance_um")[["macro", "coverage"]].mean().round(3).to_string())
print(
    f"\nedge 2: P1 beats null {P1} (p={p:.3f}); P2 peak <= 50 um {P2}; P3 rho >= {thr} {P3} "
    f"(rho={obs['macro']:.3f})"
)

res.to_csv(STORE.parent / f"{STORE.name}_edge2.csv", index=False)
surf.to_csv(STORE.parent / f"{STORE.name}_edge2_shift.csv", index=False)
print("wrote", STORE.parent / f"{STORE.name}_edge2.csv", "and _edge2_shift.csv")
