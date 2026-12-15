#!/usr/bin/env python
"""Spot-level RNA vs protein concordance for a registered store frame.

For each CODEX marker, Spearman rho between its spot-mean protein intensity and the RNA of the
gene(s) encoding it (CP10k, summed over genes), over spots with >= 3 CODEX cells. Controls:
  - gene null: percentile of the matched rho among all genes detected in >= 10% of spots
  - specificity: rank of the matched protein among all 11 proteins for that gene set
  - alignment sensitivity: rho after shifting every CODEX cell by d um (mean of 8 directions)

Usage: python scripts/Causer_et_al_2023/method_selection/rna_protein_concordance.py [store_dir]
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[3]
STORE = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else ROOT / "data/aligned_files/causer2023_store/S01_MAR21_piece2"
)
MIN_CELLS, RADIUS = 3, 27.5

PAIRS = {  # protein -> encoding genes (summed)
    "CD8": ["CD8A", "CD8B"],
    "CD3e": ["CD3D", "CD3E", "CD3G"],
    "CD20": ["MS4A1"],
    "KI67": ["MKI67"],
    "CD107a": ["LAMP1"],
    "PANCK": [
        "KRT5",
        "KRT8",
        "KRT13",
        "KRT14",
        "KRT18",
    ],  # pan-keratin cocktail; KRT6A/17/19 not on panel
    "CD45RO": ["PTPRC"],  # RNA cannot distinguish the RO isoform
    "HLA-DR": ["HLA-DRA", "HLA-DRB1"],
    "CD4": ["CD4"],
    "CD68": ["CD68"],
    "CD45": ["PTPRC"],
}

rna = ad.read_h5ad(STORE / "spot_rna.h5ad")
cell = ad.read_h5ad(STORE / "cell_protein.h5ad")
spots = rna.obsm["spatial"]

counts = rna.X.tocsc()
cp10k = counts.multiply(1e4 / np.asarray(counts.sum(1))).tocsc()


def gene_sum(genes):
    gs = [g for g in genes if g in rna.var_names]
    return np.asarray(cp10k[:, rna.var_names.get_indexer(gs)].sum(1)).ravel(), gs


def spot_protein(xy):
    """log1p mean cell intensity per spot for cells within RADIUS; n cells per spot."""
    hits = cKDTree(xy).query_ball_point(spots, r=RADIUS)
    n = np.array([len(h) for h in hits])
    X = np.log1p(cell.X)
    P = np.array([X[h].mean(0) if len(h) else np.full(cell.n_vars, np.nan) for h in hits])
    return pd.DataFrame(P, columns=cell.var_names, index=rna.obs_names), n


def spearman_cols(A, b):
    """Spearman of each column of A with vector b."""
    ra = np.apply_along_axis(rankdata, 0, A)
    rb = rankdata(b)
    ra = (ra - ra.mean(0)) / ra.std(0)
    rb = (rb - rb.mean()) / rb.std()
    return (ra * rb[:, None]).mean(0)


P0, n0 = spot_protein(cell.obsm["spatial"])
keep = n0 >= MIN_CELLS

# gene null pool: genes detected in >= 10% of kept spots
det = np.asarray((counts[keep] > 0).mean(0)).ravel()
pool = np.where(det >= 0.10)[0]
pool_expr = cp10k[keep][:, pool].toarray()

rows = []
for prot, genes in PAIRS.items():
    g, used = gene_sum(genes)
    g = g[keep]
    detect = float((g > 0).mean())
    p = P0[prot].to_numpy()[keep]
    rho = spearman_cols(p[:, None], g)[0]
    null = spearman_cols(pool_expr, p)
    others = [q for q in PAIRS if PAIRS[q] != genes]
    rho_other = {q: spearman_cols(P0[q].to_numpy()[keep][:, None], g)[0] for q in others}
    rank = 1 + sum(v > rho for v in rho_other.values())
    best_other = max(rho_other, key=rho_other.get)
    rows.append(
        {
            "protein": prot,
            "genes": "+".join(used),
            "rna_detected": round(detect, 3),
            "rho": rho,
            "gene_null_pct": 100 * (null < rho).mean(),
            "null_median": np.median(null),
            "rank_among_proteins": f"{rank}/{len(others) + 1}",
            "best_other": f"{best_other} ({rho_other[best_other]:.2f})",
        }
    )

res = pd.DataFrame(rows)

# Alignment sensitivity
angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
for d in [50, 100, 300, 1000]:
    acc = {p: [] for p in PAIRS}
    for t in angles:
        Ps, ns = spot_protein(cell.obsm["spatial"] + d * np.array([np.cos(t), np.sin(t)]))
        ok = keep & (ns >= MIN_CELLS)
        for prot, genes in PAIRS.items():
            g, _ = gene_sum(genes)
            acc[prot].append(spearman_cols(Ps[prot].to_numpy()[ok][:, None], g[ok])[0])
    res[f"rho_shift_{d}um"] = [np.mean(acc[p]) for p in PAIRS]

pd.set_option("display.width", 250)
print(f"spots with >= {MIN_CELLS} cells: {keep.sum()}; gene null pool: {len(pool)} genes\n")
print(res.round(3).to_string(index=False))
out = STORE.parent / f"{STORE.name}_rna_protein_concordance.csv"
res.to_csv(out, index=False)
print("\nwrote", out)
