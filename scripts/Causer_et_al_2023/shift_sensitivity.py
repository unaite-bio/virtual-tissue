#!/usr/bin/env python
"""How the selection AUC and edges 2/3 respond when the registered CODEX cells are moved off the
SimpleITK + B-spline 4x4 placement. Report-only diagnostic (not in the frozen spec).

Moves: translations 0-200 um x 16 directions; rotations +-1..20 deg about the cell centroid.
Each move is reported with its median per-cell displacement (um) so both kinds share one scale.

Usage: python scripts/Causer_et_al_2023/shift_sensitivity.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment_scoring import (
    deconv,
    kernel_panck,
    label_pool,
    load_frame,
    pan_pos,
    score_alignment,
    somers_d,
)

f = load_frame()
spec, spots, lab, xy, types, STORE = f.spec, f.spots, f.lab, f.xy, f.types, f.store
pan = pan_pos(f.cells)  # same rule as the store QC

G2 = spec["edges"]["edge2_visium_vs_codex"]["gating_compartments"]
G3 = spec["edges"]["edge3_codex_vs_labels"]["gating_compartments"]
fractions = deconv(f, G2)
comp_of, pool = label_pool(f.comps, lab)


def scores(moved):
    m, _ = score_alignment(moved, spots, lab, pan)
    frac = {c: kernel_panck(moved, spots, types == c) for c in set(G2) | set(G3)}
    e2 = np.mean([spearmanr(fractions[c], frac[c]).statistic for c in G2])
    e3 = np.mean([somers_d(comp_of[pool] == c, frac[c][pool]) for c in G3])
    return {
        "AUC_fixed": m["AUC_fixed"],
        "AUC_ge3": m["AUC_ge3"],
        "coverage": m["coverage"],
        "edge2": e2,
        "edge3": e3,
    }


rows = [{"move": "none", "param": 0, "disp_um": 0.0, **scores(xy)}]
for d in [10, 25, 50, 75, 100, 150, 200]:
    for t in np.arange(16) * np.pi / 8:
        s = d * np.array([np.cos(t), np.sin(t)])
        rows.append({"move": "translate", "param": d, "disp_um": float(d), **scores(xy + s)})
c0 = xy.mean(0)
for a in [1, 2, 5, 10, 20]:
    for sgn in (1, -1):
        r = np.radians(sgn * a)
        R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        moved = (xy - c0) @ R.T + c0
        rows.append(
            {
                "move": "rotate",
                "param": sgn * a,
                "disp_um": float(np.median(np.linalg.norm(moved - xy, axis=1))),
                **scores(moved),
            }
        )

df = pd.DataFrame(rows)
cols = ["AUC_fixed", "AUC_ge3", "edge2", "edge3", "coverage"]
print("translations (mean over 16 directions; worst direction in brackets):")
t = df[df.move.isin(["none", "translate"])].groupby("param")
summary = t[cols].mean().round(3)
for c in ["AUC_fixed", "edge2", "edge3"]:
    summary[c] = [f"{m:.3f} ({w:.3f})" for m, w in zip(t[c].mean(), t[c].min())]
print(summary.to_string())
print("\nrotations about the cell centroid (median cell displacement):")
r = df[df.move == "rotate"].copy()
r["abs_deg"] = r.param.abs()
print(r.groupby("abs_deg")[["disp_um", *cols]].mean().round(3).to_string())
dst = STORE.parent / f"{STORE.name}_shift_sensitivity.csv"
df.to_csv(dst, index=False)
print("\nwrote", dst)
