#!/usr/bin/env python
"""Build the post-alignment store for Causer et al. 2023, S01 MAR21 tissue piece 2.

One folder per registered frame:
    spot_rna.h5ad       Visium spots x genes, raw UMI counts
    spot_protein.h5ad   same spots x CODEX markers, mean of raw cell intensities
    cell_protein.h5ad   CODEX cells x markers, raw per-cell mean intensity
    he.tif              H&E crop that defines the coordinate frame
    store.yaml          manifest: frame, ids, registration, QC, checksums

Coordinate convention (all files): obsm["spatial"] = registered (x, y) in micrometres,
origin at the centre of he.tif pixel (row 0, col 0); pixel (r, c) is at
(c * pixel_size_um, r * pixel_size_um).

Registered CODEX positions come from obsm["spatial_mar21_um"] of the aligned h5ad, written by
scripts/register_codex.py (SimpleITK affine + B-spline 4x4), which this build runs first if the aligned
h5ad or its saved transform is missing. The registration QC is recomputed here and the build stops if
it does not reproduce.

Usage: python scripts/build_causer_store.py
"""

import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import tifffile
import yaml
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from skimage.color import rgb2hed
from skimage.measure import label, regionprops
from skimage.morphology import closing, dilation, disk, remove_small_objects
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/Causer_et_al_2023"
MAR = DATA / "Visium_S01_MAR21"
ALIGNED = ROOT / "data/aligned_files/codex_alignment/codex_S01_mar21_aligned.h5ad"
TRANSFORM = ALIGNED.with_name("codex_S01_mar21_transform.h5")
OUT = ROOT / "data/aligned_files/causer2023_store/S01_MAR21_piece2"

SPOT_RADIUS_UM = 27.5  # Visium spot = 55 µm diameter
EXPECTED_AUC, EXPECTED_RHO = 0.944, 0.299  # notebook cell 66

# IDs. patient/sample come from the deposit's folder names (Visium_S01_MAR21, CODEX_S01);
# section ids are the Visium slide/capture-area id and the CODEX QuPath image name.
PATIENT_ID = "S01"
SAMPLE_ID = "S01_MAR21"
VISIUM_SECTION_ID = "D1_PA21P7147_S01"
CODEX_SECTION_ID = "Experiment_240522_Jaz(8_9)"


MARKER_QC = {
    "code": "scripts/codex_marker_qc.py (protein only; no RNA used)",
    "output": "causer2023_store/S01_MAR21_piece2_marker_qc.csv",
    "tile_step_um": [507, 380],
    "tile_step_source": "qptiff metadata: 1920 x 1440 px tiles, 0.3774 um/px, 30% overlap",
    "tiers": {
        "primary": ["PANCK", "CD68", "CD107a", "CD45", "KI67"],
        "exploratory": ["CD3e", "CD4", "CD8", "HLA-DR"],
        "excluded": ["CD20", "CD45RO"],
    },
    "tier_use": "RNA-protein concordance: primary markers define the pass criterion; exploratory reported "
    "only; excluded not used. Tiers fixed from protein-only QC before concordance is scored.",
    "evidence": {
        "CD20": "Top 5% CD20 cells: 89% PanCK above median, mean CD45 percentile 46, HLA-DR 40. Nucleus-minus-"
        "ring log intensity +2.49 in top cells, higher than DAPI (+2.04) although CD20 is a membrane protein. "
        "Tracks DAPI (cell Spearman 0.60) and PanCK (0.45) independently. CD20-hi/CD45-hi/HLA-DR-hi/PanCK-lo "
        "cells: 34 (0.06%). Interpretation (inferred): non-specific nuclear staining of tumour/epithelial cells; "
        "antibody vs reporter cause not determined. Consistent with paper Fig. 2e/f (nests PanCK+, few B cells).",
        "CD45RO": "Within-tile pattern 6.9x random-period null; visible tile grid in the intensity map.",
        "HLA-DR": "Tiling 1.9x; spot-scale Spearman with CD3e 0.82, CD4 0.75, CD68 0.10. Expected high with "
        "CD68 (macrophages express MHC-II). Signal has spatial structure (spot-scale eta^2 0.42), so not flat "
        "background, but its identity is uncertain.",
        "CD8": "Tiling 3.4x; low bimodality (Ashman D 0.75); tracks DAPI (spot-scale 0.58).",
        "KI67": "Tiling 3.2x; nuclear as expected; widest dynamic range (p99/p50 24.5). Kept primary with caveat.",
        "PANCK": "Bimodal (D 3.79), cytoplasmic (nucleus-minus-ring -0.73), strongest spot-scale signal (0.62), "
        "tiling 1.35x.",
        "CD68_CD107a_CD45": "No tiling (1.1-1.4x); CD68~CD45 0.75 and CD68~CD107a 0.72 at spot scale (CD68 is "
        "itself a lysosomal protein), coherent with macrophages.",
    },
    "caveat": "Nucleus-minus-ring is positive for most lymphocyte membrane markers (scant cytoplasm, QuPath "
    "ring overlaps background), so it is only informative where extreme (CD20).",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_state():
    try:
        rev = subprocess.check_output(
            ["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], text=True
        )
        dirty = subprocess.check_output(["git", "-C", ROOT, "status", "--porcelain"], text=True)
        return rev.strip() + ("-dirty" if dirty.strip() else "")
    except (subprocess.CalledProcessError, OSError):
        return "unknown"


# ---------------------------------------------------------------- Visium MAR21
rna = sc.read_10x_h5(MAR / "filtered_feature_bc_matrix.h5")
rna.var_names_make_unique()
pos = pd.read_csv(
    MAR / "spatial/tissue_positions_list.csv",
    header=None,
    index_col=0,
    names=[
        "barcode",
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
    ],
)
rna.obs = rna.obs.join(pos, how="left")
ann = pd.read_csv(DATA / "pathologist_annotations_MAR21.csv", index_col=0)
rna.obs["pathologist_annotation"] = ann["pathologist_annotation"].reindex(rna.obs_names)

sf = json.loads((MAR / "spatial/scalefactors_json.json").read_text())
um_per_fullres = 55 / sf["spot_diameter_fullres"]
um_per_hires = um_per_fullres / sf["tissue_hires_scalef"]
slide_xy_um = rna.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(float) * um_per_fullres

# --------------------------------------------- tissue pieces (same as notebook cell 22/28)
he_full = np.asarray(Image.open(MAR / "spatial/tissue_hires_image.png"))[..., :3]
grey = ndi.gaussian_filter(he_full.mean(axis=2), 2)
vis_mask = grey < 200
frame = 110
vis_mask[:frame] = vis_mask[-frame:] = False
vis_mask[:, :frame] = vis_mask[:, -frame:] = False
vis_mask = remove_small_objects(
    closing(vis_mask, disk(3)), min_size=301
)  # = notebook max_size=300 (skimage>=0.26)
groups = label(dilation(vis_mask, disk(15)))
props = sorted([r for r in regionprops(groups) if r.area > 20000], key=lambda r: -r.area)
pieces = {i + 1: r for i, r in enumerate(props)}

hires_xy = (
    (
        rna.obs[["pxl_col_in_fullres", "pxl_row_in_fullres"]].to_numpy(float)
        * sf["tissue_hires_scalef"]
    )
    .round()
    .astype(int)
)
lab_at = groups[hires_xy[:, 1], hires_xy[:, 0]]
in_p2 = lab_at == pieces[2].label

# Crop = piece-2 bbox + 60 hires px (notebook cell 53; the registration's fixed image)
y0, x0, y1, x1 = pieces[2].bbox
pad = 60
Y0, X0 = max(y0 - pad, 0), max(x0 - pad, 0)
Y1, X1 = min(y1 + pad, he_full.shape[0]), min(x1 + pad, he_full.shape[1])
he = he_full[Y0:Y1, X0:X1]
origin_um = np.array([X0, Y0]) * um_per_hires  # store origin, in slide µm

# ---------------------------------------------------------------- CODEX (aligned)
if not (ALIGNED.exists() and TRANSFORM.exists()):
    subprocess.run([sys.executable, str(ROOT / "scripts/register_codex.py")], check=True)
codex = ad.read_h5ad(ALIGNED)
transform_info = json.loads(TRANSFORM.with_suffix(".json").read_text())
cell_slide_um = np.asarray(codex.obsm["spatial_mar21_um"], float)
cell_native_um = np.asarray(codex.obsm["spatial"], float)

# --------------------------------------------- QC: reproduce the registration check
spots_p2 = slide_xy_um[in_p2]
lab = rna.obs["pathologist_annotation"].to_numpy()[in_p2]
pan_pos = np.log1p(codex[:, "PANCK"].X.ravel()) > 1.2
hits = cKDTree(cell_slide_um).query_ball_point(spots_p2, r=SPOT_RADIUS_UM)
n = np.array([len(h) for h in hits])
frac = np.array([pan_pos[h].mean() if len(h) else np.nan for h in hits])
car = (n >= 3) & (lab == "Invasive carcinoma")
lym = (n >= 3) & (lab == "Lymphocytes")
auc = roc_auc_score(np.r_[np.ones(car.sum()), np.zeros(lym.sum())], np.r_[frac[car], frac[lym]])

hema = rgb2hed(he_full)[..., 0]
yy, xx = np.mgrid[: hema.shape[0], : hema.shape[1]]
pix_tree = cKDTree(np.column_stack([xx.ravel(), yy.ravel()]) * um_per_hires)
hema_spot = np.array(
    [hema.ravel()[h].mean() for h in pix_tree.query_ball_point(spots_p2, r=SPOT_RADIUS_UM)]
)
rho = spearmanr(n, hema_spot).statistic
print(f"QC: AUC {auc:.3f} (expect {EXPECTED_AUC}), rho {rho:.3f} (expect {EXPECTED_RHO})")
assert abs(auc - EXPECTED_AUC) < 1e-3 and abs(rho - EXPECTED_RHO) < 1e-3, (
    "Saved CODEX coordinates do not reproduce the SimpleITK 4x4 QC; not building the store."
)

# --------------------------------------------- cell -> spot assignment (within spot footprint)
spot_ids = rna.obs_names[in_p2]
dist, idx = cKDTree(spots_p2).query(cell_slide_um, distance_upper_bound=SPOT_RADIUS_UM)
cell_spot = np.where(
    np.isfinite(dist), np.asarray(spot_ids)[np.minimum(idx, len(spot_ids) - 1)], None
)
n_cells = pd.Series(cell_spot).value_counts().reindex(spot_ids, fill_value=0)
paired = spot_ids[n_cells.to_numpy() >= 1]  # spots kept in both spot files


# ---------------------------------------------------------------- shared helpers
def ids(a, section):
    a.obs["patient_id"] = PATIENT_ID
    a.obs["sample_id"] = SAMPLE_ID
    a.obs["section_id"] = section
    for c in ["patient_id", "sample_id", "section_id"]:
        a.obs[c] = a.obs[c].astype("category")


def to_store_um(slide_um):
    return slide_um - origin_um


# ---------------------------------------------------------------- spot_rna
spot_rna = rna[paired].copy()
X = spot_rna.X
assert np.all(np.mod(X.data, 1) == 0), "RNA X is not integer counts"
spot_rna.obs = spot_rna.obs[
    [
        "in_tissue",
        "array_row",
        "array_col",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
        "pathologist_annotation",
    ]
].copy()
spot_rna.obs["pathologist_annotation"] = spot_rna.obs["pathologist_annotation"].astype("category")
spot_rna.obs["n_codex_cells"] = n_cells.reindex(paired).to_numpy()
ids(spot_rna, VISIUM_SECTION_ID)
spot_rna.obsm["spatial"] = to_store_um(slide_xy_um[rna.obs_names.get_indexer(paired)])
spot_rna.uns = {
    "value_scale": "raw_counts",
    "value_description": "Space Ranger UMI counts (FFPE probe-based), unnormalised",
    "spatial_units": "um",
}

# ---------------------------------------------------------------- cell_protein
cell = ad.AnnData(X=codex.X.astype(np.float32), obs=codex.obs.copy(), var=codex.var.copy())
for k, v in codex.layers.items():
    cell.layers[k] = v
cell.obs["spot_barcode"] = pd.Categorical(cell_spot)
ids(cell, CODEX_SECTION_ID)
cell.obsm["spatial"] = to_store_um(cell_slide_um)
cell.obsm["spatial_codex_native_um"] = cell_native_um  # unregistered, CODEX image frame
cell.uns = {
    "value_scale": "raw_mean_intensity",
    "value_description": "QuPath 'Cell: <marker> mean' on the 8-bit CODEX image; layers hold nucleus/cytoplasm means",
    "spatial_units": "um",
}

# ---------------------------------------------------------------- spot_protein
grp = pd.Series(cell_spot, index=cell.obs_names).dropna()
rows = cell.obs_names.get_indexer(grp.index)
codes = pd.Categorical(grp.to_numpy(), categories=paired).codes
onehot = np.zeros((len(paired), len(rows)), np.float32)
onehot[codes, np.arange(len(rows))] = 1
onehot /= onehot.sum(1, keepdims=True)
spot_protein = ad.AnnData(
    X=onehot @ cell.X[rows],
    obs=pd.DataFrame(index=paired),
    var=cell.var.copy(),
)
for k in cell.layers:
    spot_protein.layers[k] = onehot @ cell.layers[k][rows]
spot_protein.obs["n_cells"] = n_cells.reindex(paired).to_numpy()
ids(spot_protein, CODEX_SECTION_ID)
spot_protein.obsm["spatial"] = spot_rna.obsm["spatial"].copy()
spot_protein.uns = {
    "value_scale": "raw_mean_intensity",
    "value_description": "mean over cells within 27.5 µm of the spot centre of the raw per-cell mean intensity",
    "spatial_units": "um",
}

# ---------------------------------------------------------------- checks
assert (spot_rna.obs_names == spot_protein.obs_names).all()
assert np.array_equal(spot_rna.obsm["spatial"], spot_protein.obsm["spatial"])
h_um, w_um = (np.array(he.shape[:2]) - 1) * um_per_hires
for name, a in [("spot_rna", spot_rna), ("spot_protein", spot_protein)]:
    xy = a.obsm["spatial"]
    assert (xy >= 0).all() and (xy[:, 0] <= w_um).all() and (xy[:, 1] <= h_um).all(), (
        f"{name} outside he.tif"
    )
cxy = cell.obsm["spatial"]
cells_outside = int((~((cxy >= 0).all(1) & (cxy[:, 0] <= w_um) & (cxy[:, 1] <= h_um))).sum())
assert not np.isnan(spot_protein.X).any()

# ---------------------------------------------------------------- write
OUT.mkdir(parents=True, exist_ok=True)
spot_rna.write_h5ad(OUT / "spot_rna.h5ad")
spot_protein.write_h5ad(OUT / "spot_protein.h5ad")
cell.write_h5ad(OUT / "cell_protein.h5ad")
res_px_per_cm = 1e4 / um_per_hires
tifffile.imwrite(
    OUT / "he.tif",
    he,
    photometric="rgb",
    resolution=(res_px_per_cm, res_px_per_cm),
    resolutionunit="CENTIMETER",
    metadata=None,
    description=json.dumps(
        {"pixel_size_um": um_per_hires, "source": "tissue_hires_image.png crop"}
    ),
)

files = {
    k: {"path": f, "sha256": sha256(OUT / f)}
    for k, f in [
        ("spot_rna", "spot_rna.h5ad"),
        ("spot_protein", "spot_protein.h5ad"),
        ("cell_protein", "cell_protein.h5ad"),
        ("he", "he.tif"),
    ]
}
files["spot_rna"].update(n_obs=spot_rna.n_obs, n_vars=spot_rna.n_vars, value_scale="raw_counts")
files["spot_protein"].update(
    n_obs=spot_protein.n_obs, n_vars=spot_protein.n_vars, value_scale="raw_mean_intensity"
)
files["cell_protein"].update(n_obs=cell.n_obs, n_vars=cell.n_vars, value_scale="raw_mean_intensity")
files["he"].update(shape_hwc=list(he.shape), pixel_size_um=round(um_per_hires, 6))

store = {
    "schema_version": 1,
    "frame_id": "causer2023_S01_MAR21_piece2",
    "created": date.today().isoformat(),
    "built_by": {"script": "scripts/build_causer_store.py", "git": git_state()},
    "ids": {
        "patient_id": PATIENT_ID,
        "sample_id": SAMPLE_ID,
        "section_id": {"visium": VISIUM_SECTION_ID, "codex": CODEX_SECTION_ID},
        "provenance": "patient/sample from deposit folder names; section ids = Visium slide id and CODEX QuPath image name",
    },
    "source": {
        "dataset": "Causer et al. 2023, npj Precision Oncology, doi:10.1038/s41698-023-00444-2",
        "visium": "Visium_S01_MAR21 (Zenodo): filtered_feature_bc_matrix.h5, spatial/, pathologist_annotations_MAR21.csv",
        "codex": "CODEX_S01 (Zenodo): measurement_cell_S01_2_8_9.tsv (QuPath; 5x duplicated rows removed -> 53,697 cells)",
        "aligned_codex": "data/aligned_files/codex_alignment/codex_S01_mar21_aligned.h5ad",
        "tissue_piece": "piece 2 of MAR21 (tumour); CODEX matches this piece only",
    },
    "coordinate_frame": {
        "units": "um",
        "obsm_key": "spatial",
        "xy_order": ["x=col", "y=row"],
        "origin": "centre of he.tif pixel (0, 0)",
        "pixel_to_um": "x_um = col * pixel_size_um; y_um = row * pixel_size_um",
        "pixel_size_um": round(um_per_hires, 6),
        "pixel_size_source": "55 um / spot_diameter_fullres / tissue_hires_scalef (scalefactors_json.json)",
        "origin_in_visium_fullres_px": [
            round(float(origin_um[0] / um_per_fullres), 3),
            round(float(origin_um[1] / um_per_fullres), 3),
        ],
        "um_per_visium_fullres_px": round(um_per_fullres, 6),
        "he_crop_in_hires_px": {"x0": int(X0), "y0": int(Y0), "x1": int(X1), "y1": int(Y1)},
    },
    "files": files,
    "spots": {
        "diameter_um": 55,
        "shared_obs_names": "spot_rna and spot_protein: identical obs_names, order and obsm['spatial']",
        "selection": "MAR21 spots in tissue piece 2 with >= 1 CODEX cell inside the spot footprint",
        "n_piece2_spots": int(in_p2.sum()),
        "n_kept": len(paired),
        "labels": "spot_rna.obs['pathologist_annotation'] (Visium-section H&E)",
    },
    "protein_aggregation": {
        "section_relation": "serial",  # CODEX is a serial section, not the Visium section
        "cell_to_spot": "cell centroid within 27.5 um of spot centre (nearest spot); others unassigned",
        "paper_rule": "SPiCi: cells grouped by 'Visium spatial radius (d = 55 um, a diameter equivalent to a "
        "Visium spot size)', read here as the 55 um spot footprint = 27.5 um radius (wording is ambiguous)",
        "aggregation": "mean of per-cell raw mean intensity (X and each layer)",
        "cell_link": "cell_protein.obs['spot_barcode']",
        "n_cells_assigned": int(grp.size),
        "n_cells_total": int(cell.n_obs),
        "n_cells_outside_he": cells_outside,
    },
    "registration": {
        "method": "SimpleITK: rigid initialisation + affine + B-spline (4x4 control grid, order 3)",
        "initialisation": "CODEX outline fitted to piece-2 mask by Dice search over rotation/flip/shift: 204 deg, no flip",
        "fixed": "H&E haematoxylin channel (rgb2hed), hires piece-2 crop, Gaussian sigma 2 px, piece mask",
        "moving": "CODEX DAPI placed at the 204 deg initialisation",
        "metric": "Mattes mutual information, 50 bins, all pixels; shrink [4,2,1], smoothing [2,1,0] px",
        "optimisers": {
            "affine": "regular step gradient descent, 300 it",
            "bspline": "LBFGSB, 100 it",
        },
        "cells_moved_by": "inverted displacement field",
        "min_jacobian": transform_info["min_jacobian"],
        "median_cell_move_um": transform_info["median_cell_move_um"],
        "transform_saved": True,
        "transform": {
            "path": "data/aligned_files/codex_alignment/codex_S01_mar21_transform.h5",
            "sha256": sha256(TRANSFORM),
            "frame": "codex_S01_mar21_transform.json beside it (crop, initial placement, how cells move)",
        },
        "code": "scripts/register_codex.py (from notebooks/Christian_EDA/Christian_Causer_et_al_2023.ipynb "
        "cells 60-70); method comparison in Christian_Causer_registration_comparison.ipynb",
        "alternatives_rejected": "VALIS (failed), STalign (unstable), ANTs SyN (AUC 0.84-0.90)",
        "paper_method": "Causer et al.: SimpleITK; CODEX DAPI downscaled, manually cropped and rotated (angle not "
        "reported); fixed = greyscale H&E; centred, affine then B-spline; mutual information. No code released.",
        "differences_from_paper": "fixed = haematoxylin channel not greyscale; rotation found by outline search "
        "(204 deg) not by hand; B-spline grid 4x4 chosen by AUC (paper grid size not reported)",
    },
    "qc": {
        "recomputed_at_build": True,
        "auc_carcinoma_vs_lymphocyte": {
            "value": round(float(auc), 4),
            "definition": "ROC AUC separating pathologist 'Invasive carcinoma' from 'Lymphocytes' piece-2 spots "
            "by fraction of PanCK+ CODEX cells (log1p(PANCK) > 1.2) within 27.5 um; spots with >= 3 cells",
            "n_carcinoma_spots": int(car.sum()),
            "n_lymphocyte_spots": int(lym.sum()),
            "baseline_rigid_204deg": 0.84,
        },
        "spearman_cells_vs_haematoxylin": {
            "value": round(float(rho), 4),
            "definition": "CODEX cells per spot vs mean H&E haematoxylin within 27.5 um, all piece-2 spots",
        },
    },
    "protein_marker_qc": MARKER_QC,
    "known_limitations": [
        (
            "he.tif is the Space Ranger hires PNG (~3.28 um/px); the full-resolution H&E is not public. "
            "Much coarser than the ~0.5 um/px most pathology foundation encoders were trained at."
        ),
        "CODEX is a serial section: spot-level RNA-protein agreement is capped by real tissue differences.",
        "FFPE Visium probe panel: no mitochondrial genes.",
        (
            "CD20 does not measure B cells in this sample: signal is nuclear and in PanCK+ tumour/epithelial cells "
            "(see protein_marker_qc). Do not use CD20 as a B-cell readout or as a benchmark prediction target."
        ),
        (
            "CD45RO has a strong imaging-tile artefact (507 x 380 um grid); spatial patterns in it are partly "
            "instrument, not tissue. Excluded from RNA-protein concordance; flag if used as a prediction target."
        ),
        (
            "HLA-DR, CD8, CD3e, CD4 and KI67 show weaker tiling (2-3.4x null); HLA-DR does not co-vary with CD68 "
            "as expected for antigen-presenting cells. Treat as exploratory."
        ),
        (
            "B cells are essentially absent by both modalities (MS4A1 RNA detected in 0% of spots; paper Fig. 2f "
            "B-cell fractions near zero), so no B-cell readout is available in this frame."
        ),
    ],
}
(OUT / "store.yaml").write_text(
    yaml.safe_dump(store, sort_keys=False, allow_unicode=True, width=100)
)

print(f"wrote {OUT}")
print(
    f"  spot_rna {spot_rna.shape}, spot_protein {spot_protein.shape}, cell_protein {cell.shape}, he {he.shape}"
)
print(
    f"  piece-2 spots {in_p2.sum()}, kept {len(paired)}; cells assigned {grp.size}/{cell.n_obs}, outside he.tif {cells_outside}"
)
