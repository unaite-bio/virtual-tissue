#!/usr/bin/env python
"""Edge 2 of configs/causer2023_concordance_spec.yaml: Visium deconvolution (SpaCET) vs CODEX cell types,
on the registered frame (SimpleITK affine + B-spline 4x4). Primary alignment test.

Per gating compartment, Spearman rho between SpaCET fraction and CODEX type fraction per spot; macro mean.
Displacement null (CODEX moved 500-1000 um) and shift curve (0-200 um) with peak estimate and coverage.

Usage: python scripts/Causer_et_al_2023/score_edge2.py [spec.yaml]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment_scoring import (
    cells_per_spot,
    deconv,
    kernel_panck,
    load_frame,
    pval,
    ring,
    smoothed_peak,
)

f = load_frame(sys.argv[1] if len(sys.argv) > 1 else None)
spec, comps, spots, xy, STORE = f.spec, f.comps, f.spots, f.xy, f.store
e2 = spec["edges"]["edge2_visium_vs_codex"]
GATE = e2["gating_compartments"]
REPORT = [c for c in e2["report_only"] if c in comps]  # stroma_other

fractions = deconv(f, GATE + REPORT)
is_type = {c: f.types == c for c in GATE + REPORT}


def score(shift=(0.0, 0.0)):
    """Per-compartment Spearman rho with CODEX cells displaced by shift (um)."""
    moved = xy + np.asarray(shift)
    rho = {
        c: spearmanr(fractions[c], kernel_panck(moved, spots, is_type[c])).statistic
        for c in GATE + REPORT
    }
    rho["macro"] = np.mean([rho[c] for c in GATE])
    rho["coverage"] = (cells_per_spot(moved, spots) >= 3).mean()
    return rho


obs = score()

nm = spec["null_model"]
nulls = np.array([score(s)["macro"] for _, _, s in ring(nm["distances_um"], nm["directions"])])
assert len(nulls) == nm["n_null"]
p = pval(obs["macro"], nulls)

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
peak = smoothed_peak(surf, "macro")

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
