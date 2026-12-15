#!/usr/bin/env python
"""Edge 1 of configs/causer2023_concordance_spec.yaml: Visium RNA vs pathologist labels (same section,
registration-free). Scores SpaCET compartment fractions (gating) and gene-programme scores (report_only)
with one-vs-rest Somers' D, plus the lattice displacement null for the macro score.

Usage: python scripts/Causer_et_al_2023/score_edge1.py [spec.yaml]
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment_scoring import deconv, label_pool, load_frame, programme_score, pval, ring, somers_d

f = load_frame(sys.argv[1] if len(sys.argv) > 1 else None, cells=False)
spec, comps, rna, lab, xy, STORE = f.spec, f.comps, f.rna, f.lab, f.spots, f.store
e1 = spec["edges"]["edge1_visium_vs_labels"]
GATE = e1["gating_compartments"]
props = f.props

# Continuous scores per compartment: SpaCET fractions and gene-programme scores
spacet = pd.DataFrame(deconv(f, GATE), index=rna.obs_names)
prog = pd.DataFrame(
    {n: programme_score(rna, g, n) for n, g in e1["gene_programme_scores"]["programmes"].items()},
    index=rna.obs_names,
)


def somers(score, labels):
    """Per-compartment one-vs-rest Somers' D over spots whose label maps to a compartment."""
    comp, m = label_pool(comps, labels)
    return {c: somers_d(comp[m] == c, score[c].to_numpy()[m]) for c in GATE}


def lattice_shift(shift):
    """Label each spot with the label of the spot nearest its displaced position (spec null_model)."""
    return lab[cKDTree(xy).query(xy + np.asarray(shift))[1]]


null = spec["null_model"]
rows = []
for src, scores in [("SpaCET", spacet), ("programme", prog)]:
    obs = somers(scores, lab)
    obs_macro = np.mean(list(obs.values()))
    nulls = np.array(
        [
            np.mean(list(somers(scores, lattice_shift(s)).values()))
            for _, _, s in ring(null["distances_um"], null["directions"])
        ]
    )
    assert len(nulls) == null["n_null"]
    # spec gap: a shift can leave a compartment with no labelled spots (NaN); report both readings
    ok = ~np.isnan(nulls)
    p_drop = pval(obs_macro, nulls[ok])
    p = pval(obs_macro, nulls)  # NaN counted as exceeding
    rows += [{"source": src, "compartment": c, "somers_d": v} for c, v in obs.items()]
    rows.append(
        {
            "source": src,
            "compartment": "macro",
            "somers_d": obs_macro,
            "null_median": np.median(nulls[ok]),
            "null_max": nulls[ok].max(),
            "n_null_nan": int((~ok).sum()),
            "p": p,
            "p_nan_dropped": p_drop,
        }
    )

# report_only: malignant vs normal epithelium (carcinoma vs Epithelium spots)
m = np.isin(lab, ["Invasive carcinoma", "Epithelium"])
car = lab[m] == "Invasive carcinoma"
rows.append(
    {
        "source": "SpaCET",
        "compartment": "Malignant: carcinoma vs epithelium",
        "somers_d": somers_d(car, props["Malignant"].to_numpy()[m]),
    }
)
rows.append(
    {
        "source": "programme",
        "compartment": "p_emt: carcinoma vs epithelium",
        "somers_d": somers_d(car, prog["p_emt"].to_numpy()[m]),
    }
)

out = pd.DataFrame(rows)
thr = spec["pass_criteria"]["P3_min_effect"]["edge1"]
gate = out[(out.source == "SpaCET") & (out.compartment == "macro")].iloc[0]
print(out.round(3).to_string(index=False))
print(
    f"\nedge 1 (SpaCET, gating): P1 beats null {gate.p < 0.05} (p={gate.p:.3f}, NaN nulls counted as exceeding; "
    f"{gate.p_nan_dropped:.3f} if dropped); "
    f"P3 >= {thr} {gate.somers_d >= thr} (D={gate.somers_d:.3f})"
)
dst = STORE.parent / f"{STORE.name}_edge1.csv"
out.to_csv(dst, index=False)
print("wrote", dst)
