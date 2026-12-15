#!/usr/bin/env python
"""Edge 3 and the landmark test of configs/causer2023_concordance_spec.yaml (v0.2), on the registered frame.

edge 3    CODEX type fraction per spot vs pathologist labels, one-vs-rest Somers' D; necessary-not-sufficient
          (the labels selected the registration)
landmark  RNA macrophage-programme hotspot vs CODEX myeloid hotspot (Getis-Ord Gi*, 6 nearest spots, z > 1.96):
          centroid offset (bootstrap CI), Dice, enrichment = Somers' D of CODEX myeloid fraction in RNA-hotspot
          spots vs the rest; report_only
Both: displacement null (CODEX moved 500-1000 um) and shift curve (0-200 um).

Usage: python scripts/Causer_et_al_2023/score_edge3_landmark.py [spec.yaml]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment_scoring import (
    cells_per_spot,
    gi_star,
    kernel_panck,
    label_pool,
    load_frame,
    programme_score,
    pval,
    ring,
    smoothed_peak,
    somers_d,
)

f = load_frame(sys.argv[1] if len(sys.argv) > 1 else None)
spec, comps, rna, spots, xy, STORE = f.spec, f.comps, f.rna, f.spots, f.xy, f.store
e3 = spec["edges"]["edge3_codex_vs_labels"]
GATE, REPORT = e3["gating_compartments"], [c for c in e3["report_only"] if c in comps]
lm = spec["landmark"]
is_type = {c: f.types == c for c in [*GATE, *REPORT, "myeloid"]}
comp_of, pool = label_pool(comps, f.lab)  # same rule as edge 1

# Landmark: RNA side is fixed (no CODEX); same scoring settings as edge-1 programmes
nbr = cKDTree(spots).query(spots, k=7)[1]  # self + 6 nearest spots
rna_hot = gi_star(programme_score(rna, lm["rna_programme"], "mac"), nbr) > 1.96
assert rna_hot.sum() >= 10, "RNA macrophage hotspot too small to score"


def score(shift=(0.0, 0.0)):
    moved = xy + np.asarray(shift)
    frac = {c: kernel_panck(moved, spots, v) for c, v in is_type.items()}
    out = {c: somers_d(comp_of[pool] == c, frac[c][pool]) for c in GATE + REPORT}
    out["edge3_macro"] = np.mean([out[c] for c in GATE])
    codex_hot = gi_star(frac["myeloid"], nbr) > 1.96
    out["lm_enrichment"] = somers_d(rna_hot, frac["myeloid"])
    out["lm_dice"] = 2 * (codex_hot & rna_hot).sum() / max(codex_hot.sum() + rna_hot.sum(), 1)
    out["lm_codex_hot_n"] = int(codex_hot.sum())
    out["lm_offset_um"] = (
        np.linalg.norm(spots[codex_hot].mean(0) - spots[rna_hot].mean(0))
        if codex_hot.any()
        else np.nan
    )
    out["coverage"] = (cells_per_spot(moved, spots) >= 3).mean()
    out["_codex_hot"] = codex_hot
    return out


obs = score()
codex_hot = obs.pop("_codex_hot")

# Bootstrap CI of the centroid offset: resample each hotspot's spots
rng = np.random.default_rng(0)
A, B = spots[rna_hot], spots[codex_hot]
boot = (
    [
        np.linalg.norm(
            A[rng.integers(len(A), size=len(A))].mean(0)
            - B[rng.integers(len(B), size=len(B))].mean(0)
        )
        for _ in range(1000)
    ]
    if len(B)
    else [np.nan]
)
ci = np.nanpercentile(boot, [2.5, 97.5])

nm = spec["null_model"]
null = pd.DataFrame(
    [
        {k: v for k, v in score(s).items() if k != "_codex_hot"}
        for _, _, s in ring(nm["distances_um"], nm["directions"])
    ]
)
assert len(null) == nm["n_null"]

sc_ = spec["shift_curve"]
surf = pd.DataFrame(
    [{"distance_um": 0, "direction_deg": 0.0, "dx": 0.0, "dy": 0.0, **obs}]
    + [
        {
            "distance_um": d,
            "direction_deg": np.degrees(t),
            "dx": s[0],
            "dy": s[1],
            **{k: v for k, v in score(s).items() if k != "_codex_hot"},
        }
        for d, t, s in ring([d for d in sc_["distances_um"] if d > 0], sc_["directions"])
    ]
)
peaks = {col: smoothed_peak(surf, col) for col in ["edge3_macro", "lm_enrichment"]}

thr = spec["pass_criteria"]["P3_min_effect"]["edge3"]
p3 = pval(obs["edge3_macro"], null["edge3_macro"])
p_lm = pval(obs["lm_enrichment"], null["lm_enrichment"])
pk = peaks["edge3_macro"]
print(
    "edge 3 (Somers' D):",
    {c: round(obs[c], 3) for c in GATE + REPORT},
    f"macro {obs['edge3_macro']:.3f}",
)
print(
    f"  null median {null.edge3_macro.median():.3f}, max {null.edge3_macro.max():.3f}, p={p3:.3f}; "
    f"peak {pk.distance_um:.0f} um at {pk.direction_deg:.0f} deg"
)
print(f"  P1 {p3 < 0.05}; P2 {pk.distance_um <= 50}; P3 >= {thr} {obs['edge3_macro'] >= thr}")
pl = peaks["lm_enrichment"]
print(
    f"\nlandmark: RNA hotspot {rna_hot.sum()} spots, CODEX myeloid hotspot {obs['lm_codex_hot_n']} spots"
)
print(
    f"  enrichment D {obs['lm_enrichment']:.3f} (null median {null.lm_enrichment.median():.3f}, "
    f"max {null.lm_enrichment.max():.3f}, p={p_lm:.3f}); peak {pl.distance_um:.0f} um"
)
print(
    f"  Dice {obs['lm_dice']:.3f}; centroid offset {obs['lm_offset_um']:.0f} um (95% CI {ci[0]:.0f}-{ci[1]:.0f})"
)
print("\nshift curve (mean over directions):")
print(
    surf.groupby("distance_um")[["edge3_macro", "lm_enrichment", "lm_dice", "coverage"]]
    .mean()
    .round(3)
    .to_string()
)

out = STORE.parent / f"{STORE.name}_edge3_landmark"
surf.to_csv(f"{out}_shift.csv", index=False)
pd.Series(
    {
        **obs,
        "edge3_p": p3,
        "lm_enrichment_p": p_lm,
        "lm_offset_ci_lo": ci[0],
        "lm_offset_ci_hi": ci[1],
        "rna_hot_n": int(rna_hot.sum()),
    }
).to_csv(f"{out}.csv", header=["value"])
pd.DataFrame({"rna_hot": rna_hot, "codex_hot": codex_hot}, index=rna.obs_names).to_csv(
    f"{out}_hotspots.csv"
)
print("wrote", f"{out}.csv, _shift.csv, _hotspots.csv")
