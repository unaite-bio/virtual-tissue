#!/usr/bin/env python
"""Edge 1 of configs/causer2023_concordance_spec.yaml: Visium RNA vs pathologist labels (same section,
registration-free). Scores SpaCET compartment fractions (gating) and gene-programme scores (report_only)
with one-vs-rest Somers' D, plus the lattice displacement null for the macro score.

Usage: python scripts/score_edge1.py [spec.yaml]
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import yaml
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
SPEC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs/causer2023_concordance_spec.yaml"
spec = yaml.safe_load(SPEC.read_text())
assert spec["status"] == "frozen", "spec must be frozen before scoring"
STORE = ROOT / spec["store"]
e1 = spec["edges"]["edge1_visium_vs_labels"]
comps = spec["compartments"]
GATE = e1["gating_compartments"]

rna = ad.read_h5ad(STORE / "spot_rna.h5ad")
lab = rna.obs["pathologist_annotation"].astype(str).to_numpy()
xy = rna.obsm["spatial"]
props = pd.read_csv(f"{STORE}_spacet_props.csv", index_col=0).loc[rna.obs_names]

# Continuous scores per compartment: SpaCET fractions and gene-programme scores
spacet = pd.DataFrame(
    {c: props[comps[c]["deconvolution"]].sum(1) for c in GATE}, index=rna.obs_names
)
x = rna.copy()
sc.pp.normalize_total(x, target_sum=1e4)
sc.pp.log1p(x)
prog = {}
for name, genes in e1["gene_programme_scores"]["programmes"].items():
    g = [s for s in genes if s in x.var_names]
    sc.tl.score_genes(x, g, score_name=name, random_state=0)
    prog[name] = x.obs[name].to_numpy()
prog = pd.DataFrame(prog, index=rna.obs_names)

label_to_comp = {l: c for c in GATE for l in (comps[c]["labels"] or [])}


def somers(score, labels):
    """Per-compartment one-vs-rest Somers' D over spots whose label maps to a compartment."""
    comp = np.array([label_to_comp.get(l) for l in labels], dtype=object)
    m = comp != None
    return {c: 2 * roc_auc_score(comp[m] == c, score[c].to_numpy()[m]) - 1 for c in GATE}


def lattice_shift(d_um, theta):
    """Label each spot with the label of the spot nearest its displaced position (spec null_model)."""
    shift = d_um * np.array([np.cos(theta), np.sin(theta)])
    return lab[cKDTree(xy).query(xy + shift)[1]]


null = spec["null_model"]
rows = []
for src, scores in [("SpaCET", spacet), ("programme", prog)]:
    obs = somers(scores, lab)
    obs_macro = np.mean(list(obs.values()))
    nulls = [
        np.mean(list(somers(scores, lattice_shift(d, t)).values()))
        for d in null["distances_um"]
        for t in np.arange(null["directions"]) * 2 * np.pi / null["directions"]
    ]
    assert len(nulls) == null["n_null"]
    # spec gap: a shift can leave a compartment with no labelled spots (NaN); report both readings
    nulls = np.array(nulls)
    ok = ~np.isnan(nulls)
    p_drop = (1 + (nulls[ok] >= obs_macro).sum()) / (1 + ok.sum())
    p = (1 + (nulls[ok] >= obs_macro).sum() + (~ok).sum()) / (
        1 + len(nulls)
    )  # NaN counted as exceeding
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
        "somers_d": 2 * roc_auc_score(car, props["Malignant"].to_numpy()[m]) - 1,
    }
)
rows.append(
    {
        "source": "programme",
        "compartment": "p_emt: carcinoma vs epithelium",
        "somers_d": 2 * roc_auc_score(car, prog["p_emt"].to_numpy()[m]) - 1,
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
