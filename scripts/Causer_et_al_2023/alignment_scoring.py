"""Shared code of the Causer et al. 2023 scripts: alignment QC, concordance statistics, data loading.

Alignment QC: CODEX PanCK+ signal vs pathologist carcinoma/lymphocyte spot labels, two AUCs side by side.

legacy (``AUC_ge3``)
    PanCK+ fraction of cells within 27.5 um of each spot; only spots with >= 3 cells are scored.
    The scored spot set depends on the transform, so methods are not scored on the same spots.

fixed-set (``AUC_fixed``)
    1. Fixed spot set: every carcinoma / lymphocyte spot passed in, decided before any transform.
    2. Every spot gets a score: Gaussian-weighted PanCK+ fraction of its k nearest cells
       (sigma = spot radius, cut off at 3 sigma), shrunk towards the slide-wide PanCK+ rate with
       the weight of one cell at the spot centre. A spot with no cells nearby scores the
       slide-wide rate (uninformative) instead of being dropped.
    3. Coverage: fraction of the fixed spots with >= 3 cells within the spot radius, reported
       next to the AUC so a transform cannot lose spots silently.

Also: the concordance statistics of score_edge*.py (shift ring, null p-value, smoothed peak, Gi*,
Somers' D, label pool, programme score), the spatial-block bootstrap, and loading of the store frame
and of the MAR21 H&E tissue pieces. Imports beyond numpy/scipy sit inside the functions that need
them, so the statistics load in CI's environment.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[2]
SPEC = ROOT / "configs/causer2023_concordance_spec.yaml"
MAR = ROOT / "data/Causer_et_al_2023/Visium_S01_MAR21"
SPOT_RADIUS_UM = 27.5
SPOT_PITCH_UM = 100.0  # Visium centre-to-centre distance
CARCINOMA, LYMPHOCYTE = "Invasive carcinoma", "Lymphocytes"
PANCK_LOG1P_CUT = 1.2  # PanCK+ for the selection metric: log1p(cell mean) > 1.2 (notebook cell 13)


# ---------------------------------------------------------------- per-spot cell statistics
def pan_pos(cells):
    """PanCK+ per cell of a CODEX AnnData, by the selection metric's cut."""
    return np.log1p(np.asarray(cells[:, "PANCK"].X, float).ravel()) > PANCK_LOG1P_CUT


def cells_per_spot(xy_um, spots_um, radius=SPOT_RADIUS_UM):
    """Number of cells within `radius` of each spot centre."""
    return cKDTree(xy_um).query_ball_point(spots_um, r=radius, return_length=True)


def kernel_weights(tree, spots_um, k=20, sigma=SPOT_RADIUS_UM):
    """Gaussian weights (spots, k) of the k nearest cells within 3 sigma; (w, cell index, found)."""
    d, i = tree.query(spots_um, k=k, distance_upper_bound=3 * sigma)
    found = np.isfinite(d)
    w = np.where(found, np.exp(-0.5 * (np.where(found, d, 0) / sigma) ** 2), 0.0)
    return w, np.minimum(i, tree.n - 1), found


def kernel_average(w, i, found, values, prior_weight=1.0):
    """Weighted mean of per-cell `values` per spot, shrunk to their slide-wide mean with
    `prior_weight` (one cell at the spot centre). With prior_weight 0, a spot with no cell in
    range gets the slide-wide mean."""
    values = np.asarray(values, float)
    v0 = values.mean()
    num, den = (w * np.where(found, values[i], 0.0)).sum(1), w.sum(1)
    if prior_weight == 0:
        return np.where(den > 0, num / np.maximum(den, 1e-12), v0)
    return (num + prior_weight * v0) / (den + prior_weight)


def kernel_panck(xy_um, spots_um, pan_pos, k=20, sigma=SPOT_RADIUS_UM, prior_weight=1.0):
    """Gaussian-weighted PanCK+ (or any 0/1 type) fraction per spot, shrunk to the slide-wide rate."""
    w, i, found = kernel_weights(cKDTree(xy_um), spots_um, k, sigma)
    return kernel_average(w, i, found, pan_pos, prior_weight)


def hema_per_spot(he_rgb, um_per_px, spots_um, radius=SPOT_RADIUS_UM):
    """Mean haematoxylin (rgb2hed) of the H&E pixels within `radius` of each spot (slide um)."""
    from skimage.color import rgb2hed

    hema = rgb2hed(he_rgb)[..., 0]
    yy, xx = np.mgrid[: hema.shape[0], : hema.shape[1]]
    tree = cKDTree(np.column_stack([xx.ravel(), yy.ravel()]) * um_per_px)
    return np.array([hema.ravel()[h].mean() for h in tree.query_ball_point(spots_um, r=radius)])


# ---------------------------------------------------------------- concordance statistics
def somers_d(pos, score):
    """Somers' D = 2 * AUC - 1 of `score` for the boolean `pos`."""
    from sklearn.metrics import roc_auc_score

    return 2 * roc_auc_score(pos, score) - 1


def label_pool(comps, labels):
    """Compartment of each spot label (None if unmapped) and the pool of spots with one
    (spec metrics.label_vs_fraction: mapped-label spots)."""
    to_comp = {
        lbl: c for c in comps if c != "unmapped_labels" for lbl in (comps[c]["labels"] or [])
    }
    comp_of = np.array([to_comp.get(lbl) for lbl in labels], dtype=object)
    return comp_of, np.array([c is not None for c in comp_of])


def programme_score(rna, genes, name="programme"):
    """scanpy score_genes on log1p CP10k of raw counts (spec gene_programme_scores); absent genes
    are dropped."""
    import scanpy as sc

    x = rna.copy()
    sc.pp.normalize_total(x, target_sum=1e4)
    sc.pp.log1p(x)
    sc.tl.score_genes(x, [g for g in genes if g in x.var_names], score_name=name, random_state=0)
    return x.obs[name].to_numpy()


def gi_star(v, nbr):
    """Getis-Ord Gi* z per spot with binary weights on the rows of `nbr` (self + k nearest)."""
    v = np.asarray(v, float)
    n, w = len(v), nbr.shape[1]
    s = np.sqrt((v**2).mean() - v.mean() ** 2)
    return (v[nbr].sum(1) - v.mean() * w) / (s * np.sqrt((n * w - w**2) / (n - 1)))


def ring(dists, k):
    """(distance, angle, (dx, dy)) for k equally spaced directions at each distance, distance-major."""
    th = np.arange(k) * 2 * np.pi / k
    return [(d, t, (d * np.cos(t), d * np.sin(t))) for d in dists for t in th]


def pval(observed, nulls):
    """One-sided (1 + #null >= observed) / (1 + n); a NaN null counts as >= (spec undefined_null)."""
    nulls = np.asarray(nulls, float)
    return (1 + np.sum(~(nulls < observed))) / (1 + len(nulls))


def smoothed_peak(surf, col, sigma=25.0):
    """Add surf[col + "_smoothed"], Gaussian-smoothed over the (dx, dy) shift grid; return its peak row."""
    v = surf[["dx", "dy"]].to_numpy()
    w = np.exp(-0.5 * (np.linalg.norm(v[:, None] - v[None], axis=2) / sigma) ** 2)
    surf[col + "_smoothed"] = w @ surf[col].to_numpy() / w.sum(1)
    return surf.iloc[int(np.argmax(surf[col + "_smoothed"].to_numpy()))]


# ---------------------------------------------------------------- bootstrap
def auc_rows(A, pos, neg):
    """Mann-Whitney AUC (pos vs neg columns) of each row of A."""
    r = rankdata(np.concatenate([A[:, pos], A[:, neg]], axis=1), axis=1)
    n1, n0 = len(pos), len(neg)
    return (r[:, :n1].sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def spatial_blocks(xy_um, size_um):
    """Indices of the points in each size_um x size_um square block."""
    _, bid = np.unique(np.floor(xy_um / size_um).astype(int), axis=0, return_inverse=True)
    bid = bid.ravel()
    return [np.flatnonzero(bid == b) for b in range(bid.max() + 1)]


def draw_blocks(blocks, rng, ok):
    """Resample blocks with replacement until ok(indices) holds; return the point indices."""
    while True:
        idx = np.concatenate([blocks[b] for b in rng.integers(len(blocks), size=len(blocks))])
        if ok(idx):
            return idx


# ---------------------------------------------------------------- alignment QC
def score_alignment(xy_um, spots_um, labels, pan_pos, hema_spot=None, min_cells=3):
    """Legacy and fixed-set AUCs for one placement of the CODEX cells (all in the same um frame)."""
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels)
    pan_pos = np.asarray(pan_pos, bool)
    hits = cKDTree(xy_um).query_ball_point(spots_um, r=SPOT_RADIUS_UM)
    n = np.array([len(h) for h in hits])
    frac = np.array([pan_pos[h].mean() if len(h) else np.nan for h in hits])
    is_car, is_lym = labels == CARCINOMA, labels == LYMPHOCYTE
    fixed = is_car | is_lym

    # legacy: transform-dependent subset
    car, lym = is_car & (n >= min_cells), is_lym & (n >= min_cells)
    auc_ge3 = (
        roc_auc_score(np.r_[np.ones(car.sum()), np.zeros(lym.sum())], np.r_[frac[car], frac[lym]])
        if min(car.sum(), lym.sum()) >= 10
        else np.nan
    )

    # fixed-set: same spots for every transform, every spot scored
    kscore = kernel_panck(xy_um, spots_um, pan_pos)
    auc_fixed = roc_auc_score(is_car[fixed].astype(int), kscore[fixed])

    out = {
        "AUC_fixed": auc_fixed,
        "coverage": float((n[fixed] >= min_cells).mean()),
        "AUC_ge3": auc_ge3,
        "n_car_ge3": int(car.sum()),
        "n_lym_ge3": int(lym.sum()),
        "n_car_fixed": int(is_car.sum()),
        "n_lym_fixed": int(is_lym.sum()),
    }
    if hema_spot is not None:
        out["rho_haem"] = spearmanr(n, hema_spot).statistic
    return out, kscore


# ---------------------------------------------------------------- data
def load_frame(spec_path=None, cells=True):
    """The store frame named by the frozen spec: spot RNA, labels and, with cells=True, the CODEX
    cells with their gated types and the spots' SpaCET fractions."""
    import anndata as ad
    import pandas as pd
    import yaml

    spec = yaml.safe_load(Path(spec_path or SPEC).read_text())
    assert spec["status"] == "frozen", "spec must be frozen before scoring"
    store = ROOT / spec["store"]
    rna = ad.read_h5ad(store / "spot_rna.h5ad")
    f = SimpleNamespace(
        spec=spec,
        store=store,
        comps=spec["compartments"],
        rna=rna,
        spots=rna.obsm["spatial"],
        lab=rna.obs["pathologist_annotation"].astype(str).to_numpy(),
        props=pd.read_csv(f"{store}_spacet_props.csv", index_col=0).loc[rna.obs_names],
    )
    if cells:
        f.cells = ad.read_h5ad(store / "cell_protein.h5ad")
        f.xy = np.asarray(f.cells.obsm["spatial"])
        types = pd.read_csv(f"{store}_codex_types.csv", index_col=0)["cell_type"]
        assert types.index.equals(f.cells.obs_names), (
            "codex_types rows must match cell_protein order: rerun codex_gating.py"
        )
        f.types = types.to_numpy()
    return f


def deconv(frame, compartments):
    """SpaCET fraction per spot of each compartment (sum of its mapped cell types)."""
    return {c: frame.props[frame.comps[c]["deconvolution"]].sum(1).to_numpy() for c in compartments}


def mar21_tissue(pad=60):
    """MAR21 hires H&E, its scale, tissue pieces (numbered by area) and the piece-2 crop
    (bbox + pad hires px): the registration's fixed frame and the store frame (notebook cells
    22 and 53)."""
    import json

    from PIL import Image
    from scipy import ndimage as ndi
    from skimage.measure import label, regionprops
    from skimage.morphology import closing, dilation, disk, remove_small_objects

    he = np.asarray(Image.open(MAR / "spatial/tissue_hires_image.png"))[..., :3]
    sf = json.loads((MAR / "spatial/scalefactors_json.json").read_text())
    # um scale from the Visium lattice: spot centres are 100 um apart (10x Visium documentation).
    # Not 55 / spot_diameter_fullres: Space Ranger's spot_diameter_fullres spans a nominal 65 um spot
    # (diameter / pitch = 0.648 on MAR21), so that ratio made every um 15% too small.
    pos = np.loadtxt(MAR / "spatial/tissue_positions_list.csv", delimiter=",", usecols=(4, 5))
    d = cKDTree(pos).query(pos, k=7)[0][:, 1:]
    um_per_fullres = SPOT_PITCH_UM / float(np.median(d[d < 1.2 * d[:, :1]]))
    vis_mask = ndi.gaussian_filter(he.mean(axis=2), 2) < 200
    frame = 110  # fiducial frame
    vis_mask[:frame] = vis_mask[-frame:] = False
    vis_mask[:, :frame] = vis_mask[:, -frame:] = False
    vis_mask = remove_small_objects(
        closing(vis_mask, disk(3)), min_size=301
    )  # == max_size=300 (skimage>=0.26)
    groups = label(dilation(vis_mask, disk(15)))
    pieces = sorted([r for r in regionprops(groups) if r.area > 20000], key=lambda r: -r.area)
    y0, x0, y1, x1 = pieces[1].bbox  # piece 2: CODEX matches this piece only
    return SimpleNamespace(
        he=he,
        sf=sf,
        um_per_fullres=um_per_fullres,
        um_per_hires=um_per_fullres / sf["tissue_hires_scalef"],
        vis_mask=vis_mask,
        groups=groups,
        piece2=pieces[1],
        crop=(
            max(x0 - pad, 0),
            max(y0 - pad, 0),
            min(x1 + pad, he.shape[1]),
            min(y1 + pad, he.shape[0]),
        ),
    )


def mar21_visium():
    """MAR21 Visium spots: raw counts, Space Ranger positions and pathologist labels."""
    import pandas as pd
    import scanpy as sc

    rna = sc.read_10x_h5(MAR / "filtered_feature_bc_matrix.h5")
    rna.var_names_make_unique()
    cols = ["in_tissue", "array_row", "array_col", "pxl_row_in_fullres", "pxl_col_in_fullres"]
    pos = pd.read_csv(
        MAR / "spatial/tissue_positions_list.csv",
        header=None,
        index_col=0,
        names=["barcode", *cols],
    )
    rna.obs = rna.obs.join(pos, how="left")
    ann = pd.read_csv(MAR.parent / "pathologist_annotations_MAR21.csv", index_col=0)
    rna.obs["pathologist_annotation"] = ann["pathologist_annotation"].reindex(rna.obs_names)
    return rna


def spots_in_piece2(rna, tissue):
    """Spot centres in slide um, and which spots fall on tissue piece 2."""
    fullres = rna.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(float)
    hires = (fullres * tissue.sf["tissue_hires_scalef"]).round().astype(int)
    in_p2 = tissue.groups[hires[:, 1], hires[:, 0]] == tissue.piece2.label
    return fullres * tissue.um_per_fullres, in_p2
