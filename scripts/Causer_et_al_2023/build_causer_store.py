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
scripts/Causer_et_al_2023/register_codex.py (SimpleITK affine + B-spline 4x4), which this build runs first if the aligned
h5ad or its saved transform is missing. The registration QC is recomputed here and the build stops if
it does not reproduce.

The folder follows usbb store schema v1 (src/usbb/data/schema.py) and is validated with read_store after
writing. The registration record carries the residual offset from the validation outputs
(S01_MAR21_piece2_bootstrap_offset.csv and the edge CSVs beside the folder); the build stops if the
registered cell coordinates differ from those in the existing store, since those outputs were scored on them.

Usage: python scripts/Causer_et_al_2023/build_causer_store.py
"""

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import date
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import tifffile
import yaml
from scipy import ndimage as ndi
from scipy import sparse
from scipy.spatial import cKDTree
from skimage.morphology import closing, disk, remove_small_objects

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/Causer_et_al_2023")]
from alignment_scoring import (
    MAR,
    SPOT_RADIUS_UM,
    hema_per_spot,
    mar21_tissue,
    mar21_visium,
    pan_pos,
    score_alignment,
    spots_in_piece2,
)

from usbb.data.schema import SCHEMA_VERSION, read_store

ALIGNED = ROOT / "data/aligned_files/codex_alignment/codex_S01_mar21_aligned.h5ad"
TRANSFORM = ALIGNED.with_name("codex_S01_mar21_transform.h5")
OUT = ROOT / "data/aligned_files/causer2023_store/S01_MAR21_piece2"
SPEC = ROOT / "configs/causer2023_concordance_spec.yaml"
STORE_FILES = {
    "spot_rna",
    "spot_protein",
    "cell_protein",
}  # + he.tif, store.yaml, concordance_spec.yaml

EXPECTED_AUC, EXPECTED_RHO = (
    0.916,
    0.282,
)  # register_codex.py at the 100 um lattice scale (2026-12-22)
EXPECTED_AUC_FIXED = 0.9251  # fixed-set kernel AUC, same registration
VALIDATION = OUT.parent / OUT.name  # prefix of the validation CSVs written beside the folder
STORE_ID = "causer2023_S01_MAR21_piece2"
# CODEX marker -> gene symbol of the antibody target (antibodies listed in Causer 2023 Methods).
# PanCK binds several keratins, so it has no single gene; DAPI is a nuclear stain, not a protein.
MARKER_GENE = {
    "DAPI": "",
    "CD8": "CD8A",
    "CD3e": "CD3E",
    "CD20": "MS4A1",
    "KI67": "MKI67",
    "CD107a": "LAMP1",
    "PANCK": "",
    "CD45RO": "PTPRC",
    "HLA-DR": "HLA-DRA",
    "CD4": "CD4",
    "CD68": "CD68",
    "CD45": "PTPRC",
}

# IDs. patient/sample come from the deposit's folder names (Visium_S01_MAR21, CODEX_S01);
# section ids are the Visium slide/capture-area id and the CODEX QuPath image name.
PATIENT_ID = "S01"
SAMPLE_ID = "S01_MAR21"
VISIUM_SECTION_ID = "D1_PA21P7147_S01"
CODEX_SECTION_ID = "Experiment_240522_Jaz(8_9)"


MARKER_QC = {
    "code": "scripts/Causer_et_al_2023/codex_marker_qc.py (protein only; no RNA used)",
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


# ---------------------------------------------------------------- Visium MAR21 and tissue pieces
rna = mar21_visium()
with h5py.File(MAR / "filtered_feature_bc_matrix.h5") as h5:
    SPACERANGER = str(h5.attrs["software_version"])
tissue = (
    mar21_tissue()
)  # piece 2 and its crop: the registration's fixed frame (notebook cells 22, 53)
he_full, um_per_fullres, um_per_hires = tissue.he, tissue.um_per_fullres, tissue.um_per_hires
slide_xy_um, in_p2 = spots_in_piece2(rna, tissue)
X0, Y0, X1, Y1 = tissue.crop
he = he_full[Y0:Y1, X0:X1]
origin_um = np.array([X0, Y0]) * um_per_hires  # store origin, in slide µm

# ---------------------------------------------------------------- CODEX (aligned)
if not (ALIGNED.exists() and TRANSFORM.exists()):
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/Causer_et_al_2023/register_codex.py")], check=True
    )
codex = ad.read_h5ad(ALIGNED)
transform_info = json.loads(TRANSFORM.with_suffix(".json").read_text())
cell_slide_um = np.asarray(codex.obsm["spatial_mar21_um"], float)
cell_native_um = np.asarray(codex.obsm["spatial"], float)

# --------------------------------------------- QC: reproduce the registration check (notebook cell 66)
spots_p2 = slide_xy_um[in_p2]
lab = rna.obs["pathologist_annotation"].to_numpy()[in_p2]
pan = pan_pos(codex)
legacy, _ = score_alignment(
    cell_slide_um, spots_p2, lab, pan, hema_per_spot(he_full, um_per_hires, spots_p2)
)
auc, rho = legacy["AUC_ge3"], legacy["rho_haem"]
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
spot_rna.var["gene_symbol"] = spot_rna.var_names.to_numpy()
spot_rna.uns = {
    "modality": "rna",
    "value_scale": "raw_counts",
    "value_description": "Space Ranger UMI counts (FFPE probe-based), unnormalised",
    "spatial_units": "um",
}

# ---------------------------------------------------------------- cell_protein
protein_var = codex.var.copy()
protein_var["gene_symbol"] = [MARKER_GENE[m] for m in protein_var.index]
protein_var["protein_name"] = protein_var.index.to_numpy()
protein_var["is_control"] = False
protein_var["mapping_source"] = [
    "none: nuclear stain"
    if m == "DAPI"
    else "none: pan-keratin antibody, several genes"
    if m == "PANCK"
    else "manual: antibody target (Causer 2023 Methods)"
    for m in protein_var.index
]
cell = ad.AnnData(X=codex.X.astype(np.float32), obs=codex.obs.copy(), var=protein_var)
for k, v in codex.layers.items():
    cell.layers[k] = v
cell.obs["spot_barcode"] = pd.Categorical(cell_spot)
ids(cell, CODEX_SECTION_ID)
cell.obsm["spatial"] = to_store_um(cell_slide_um)
cell.obsm["spatial_codex_native_um"] = cell_native_um  # unregistered, CODEX image frame
cell.uns = {
    "modality": "protein",
    "value_scale": "raw_intensity",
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
    "modality": "protein",
    "value_scale": "raw_intensity",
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
# Drop cells whose centre lies outside he.tif (pixel edges at -um/2 and (n - 0.5) * um): schema v1 refuses
# them. They are all >= 300 um from any kept spot, so no spot value or spot-level score uses them.
cxy = cell.obsm["spatial"]
edge = -um_per_hires / 2
inside = (cxy >= edge).all(1) & (cxy[:, 0] <= w_um - edge) & (cxy[:, 1] <= h_um - edge)
cells_outside = int((~inside).sum())
assert cell.obs["spot_barcode"].isna().values[~inside].all(), "a dropped cell belongs to a spot"
cell = cell[inside].copy()

# Flag cells that land on H&E tissue. Same threshold as mar21_tissue (smoothed grey < 200) but without its
# 110 px fiducial-frame blanking, which would hide the top edge of piece 2; fiducial dots go with small
# objects. Pale tissue (faint stroma) can fall above the threshold, so off-tissue counts are an upper bound.
he_tissue = ndi.gaussian_filter(he_full.mean(axis=2), 2) < 200
he_tissue = remove_small_objects(closing(he_tissue, disk(3)), min_size=301)
cpx = np.round(cell.obsm["spatial"] / um_per_hires + [X0, Y0]).astype(int)
cpx = np.clip(cpx, 0, [he_full.shape[1] - 1, he_full.shape[0] - 1])
cell.obs["on_he_tissue"] = he_tissue[cpx[:, 1], cpx[:, 0]]
off = ~cell.obs["on_he_tissue"].to_numpy()
in_spot = cell.obs["spot_barcode"].notna().to_numpy()
off_spots = cell.obs["spot_barcode"][off & in_spot].nunique()
assert not np.isnan(spot_protein.X).any()

# --------------------------------------------- selection metric and validation results
pan_lab = spot_rna.obs["pathologist_annotation"].astype(str).to_numpy()
sel, _ = score_alignment(cell.obsm["spatial"], spot_rna.obsm["spatial"], pan_lab, pan[inside])
print(f"QC: fixed-set AUC {sel['AUC_fixed']:.4f} (expect {EXPECTED_AUC_FIXED})")
assert abs(sel["AUC_fixed"] - EXPECTED_AUC_FIXED) < 1e-4, "fixed-set AUC does not reproduce"

# The validation CSVs were scored on the existing store's cells: refuse to pair them with new coordinates.
if (OUT / "cell_protein.h5ad").exists():
    scored = ad.read_h5ad(OUT / "cell_protein.h5ad")
    if scored.n_obs == inside.size:  # store from before cells outside he.tif were dropped
        scored = scored[inside]
    same = scored.n_obs == cell.n_obs and np.allclose(scored.obsm["spatial"], cell.obsm["spatial"])
    assert same, (
        "registered cells moved since validation was scored; rerun the edge/bootstrap scripts"
    )


def csv(suffix, **kw):
    path = Path(f"{VALIDATION}_{suffix}.csv")
    return pd.read_csv(path, **kw), {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}


offset, offset_src = csv("bootstrap_offset", index_col="metric")
edge1, edge1_src = csv("edge1")
edge2, edge2_src = csv("edge2", index_col="compartment")
edge3, edge3_src = csv("edge3_landmark", index_col=0)
edge3 = edge3["value"]
e1 = edge1.query("source == 'SpaCET' and compartment == 'macro'").iloc[0]
rnd = lambda v: round(float(v), 4)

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

shutil.copyfile(
    SPEC, OUT / "concordance_spec.yaml"
)  # the frozen spec the independent checks follow
spec = yaml.safe_load(SPEC.read_text())
spec_added_in = subprocess.run(
    ["git", "-C", ROOT, "log", "--diff-filter=A", "--format=%h", "--", SPEC.relative_to(ROOT)],
    check=True,
    capture_output=True,
    text=True,
).stdout.split()
if not spec_added_in:
    raise SystemExit(f"{SPEC} is not committed; commit it before building the store")

files = {
    k: {"path": f, "sha256": sha256(OUT / f)}
    for k, f in [
        ("spot_rna", "spot_rna.h5ad"),
        ("spot_protein", "spot_protein.h5ad"),
        ("cell_protein", "cell_protein.h5ad"),
        ("he", "he.tif"),
        ("concordance_spec", "concordance_spec.yaml"),
    ]
}
files["spot_rna"].update(n_obs=spot_rna.n_obs, n_vars=spot_rna.n_vars, value_scale="raw_counts")
files["spot_protein"].update(
    n_obs=spot_protein.n_obs, n_vars=spot_protein.n_vars, value_scale="raw_intensity"
)
files["cell_protein"].update(n_obs=cell.n_obs, n_vars=cell.n_vars, value_scale="raw_intensity")
files["he"].update(shape_hwc=list(he.shape), pixel_size_um=round(um_per_hires, 6))

same_section = {
    "kind": "same_section",
    "source": "Visium section of the MAR21 FFPE block; H&E = Space Ranger tissue_hires_image.png",
}
store = {
    "schema_version": SCHEMA_VERSION,
    "dataset_key": "causer2023",
    "store_id": STORE_ID,
    "sections": [VISIUM_SECTION_ID, CODEX_SECTION_ID],
    "tissue": "recurrent HPV+ oropharyngeal squamous cell carcinoma, left soft palate (MAR21 biopsy)",
    "fixation": "FFPE",
    "licence": "unverified: the deposit's licence is not recorded here; article is open access",
    "release_date": "unverified: deposit date not recorded; article doi:10.1038/s41698-023-00444-2 (2023)",
    "pairing": {
        "he": same_section,
        "rna": same_section,
        "protein": {
            "kind": "adjacent_section",
            "source": "serial 4 um section of the MAR21 FFPE block, PhenoCycler (Causer 2023 Methods)",
        },
    },
    "he": {
        "file": "he.tif",
        "um_per_px": float(um_per_hires),
        "offset_um": [-um_per_hires / 2] * 2,
    },
    "provenance": {"script": "scripts/Causer_et_al_2023/build_causer_store.py", "git": git_state()},
    "created": date.today().isoformat(),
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
        "pixel_size_source": "100 um Visium spot pitch (median lattice spacing of tissue_positions_list.csv) / "
        "tissue_hires_scalef; not 55 / spot_diameter_fullres, which spans a nominal 65 um spot",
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
        "n_cells_outside_he_dropped": cells_outside,
        "n_cells_registered": int(inside.size),
    },
    "registration": [
        {
            "moving": "cell_protein",
            "reference": "he",
            "kind": "nonrigid",
            "baked": True,  # obsm["spatial"] holds the moved centroids
            "method": "rigid outline fit (204 deg) -> affine -> B-spline 4x4, Mattes MI; fixed = H&E "
            "haematoxylin, piece-2 mask; cells moved by the inverted displacement field",
            "software": f"SimpleITK {transform_info['simpleitk']}",
            "qc": {
                "residual_um": rnd(offset.loc["edge2", "boot_offset_95"]),
                "residual_definition": "95th percentile of the global (rigid translation) offset at which "
                "edge 2 (SpaCET vs CODEX cell-type fractions, macro Spearman) peaks, over 1000 spatial-block "
                "bootstraps (300 um blocks) on a +-100 um, 10 um grid smoothed with sigma 25 um. Bounds a "
                "global shift only, not local (non-rigid) error. Independent of the selection metric.",
                "residual_source": {
                    "script": "scripts/Causer_et_al_2023/bootstrap_offset.py",
                    **offset_src,
                },
                "edge2_offset": {
                    "peak_dx_um": rnd(offset.loc["edge2", "peak_dx"]),
                    "peak_dy_um": rnd(offset.loc["edge2", "peak_dy"]),
                    "boot_offset_median_um": rnd(offset.loc["edge2", "boot_offset_median"]),
                    "boot_offset_95_um": rnd(offset.loc["edge2", "boot_offset_95"]),
                    "frac_at_grid_edge": rnd(offset.loc["edge2", "frac_at_grid_edge"]),
                },
                "auc_shift": {
                    "peak_dx_um": rnd(offset.loc["AUC", "peak_dx"]),
                    "peak_dy_um": rnd(offset.loc["AUC", "peak_dy"]),
                    "auc_at_0": rnd(offset.loc["AUC", "score_at_0"]),
                    "boot_offset_median_um": rnd(offset.loc["AUC", "boot_offset_median"]),
                    "boot_offset_95_um": rnd(offset.loc["AUC", "boot_offset_95"]),
                    "frac_at_grid_edge": rnd(offset.loc["AUC", "frac_at_grid_edge"]),
                    "status": "agrees with edge 2: both peak within 20 um of zero shift",
                    "history": "before the 2026-12-22 scale fix the AUC peaked at (0, -70) um, against edge 2 "
                    "at (0, 0); that -y preference went with the 18% scale error and the top-edge overhang.",
                },
                "selection_metric": {
                    "name": "auc_fixed_carcinoma_vs_lymphocyte",
                    "value": rnd(sel["AUC_fixed"]),
                    "circular": True,
                    "why_circular": "used to choose the method and the B-spline grid, so it cannot validate it",
                    "definition": "ROC AUC, pathologist 'Invasive carcinoma' vs 'Lymphocytes' spots (fixed "
                    "set, all store spots with those labels), scored by the Gaussian-weighted PanCK+ "
                    "fraction (log1p(PANCK) > 1.2) of the 20 nearest cells (sigma 27.5 um, cut 82.5 um), "
                    "shrunk to the slide rate with the weight of one cell (scripts/Causer_et_al_2023/alignment_scoring.py)",
                    "n_carcinoma_spots": sel["n_car_fixed"],
                    "n_lymphocyte_spots": sel["n_lym_fixed"],
                    "coverage": rnd(sel["coverage"]),
                    "legacy_auc_ge3": rnd(auc),
                    "baseline_rigid_204deg_legacy": 0.84,
                    "spearman_cells_vs_haematoxylin": rnd(rho),
                },
                "independent_checks": {
                    "spec": {
                        "file": "concordance_spec.yaml",
                        "source": str(SPEC.relative_to(ROOT)),
                        "spec_version": str(spec["spec_version"]),
                        "status": spec["status"],
                        "frozen_at": str(spec["frozen_at"]),
                        "added_in_git": spec_added_in[-1],
                        "sha256": files["concordance_spec"]["sha256"],
                    },
                    "edge1_visium_vs_labels": {
                        "somers_d_macro": rnd(e1["somers_d"]),
                        "p": rnd(e1["p"]),
                        "p_nan_nulls_dropped": rnd(e1["p_nan_dropped"]),
                        "result": "fails P1 if undefined nulls count as exceeding (spec rule); "
                        "passes if they are dropped. Strong null: lattice shifts keep much of the structure.",
                        **edge1_src,
                    },
                    "edge2_visium_vs_codex": {
                        "spearman_macro": rnd(edge2.loc["macro", "rho"]),
                        "p": rnd(edge2.loc["macro", "p"]),
                        "result": "pass",
                        **edge2_src,
                    },
                    "edge3_codex_vs_labels": {
                        "somers_d_macro": rnd(edge3["edge3_macro"]),
                        "p": rnd(edge3["edge3_p"]),
                        "lymphoid_somers_d": rnd(edge3["lymphoid"]),
                        "result": "fail; CD68-before-CD45 gating sends the lymphocyte aggregate to myeloid",
                        **edge3_src,
                    },
                    "landmark_macrophage_hotspot": {
                        "centroid_offset_um": rnd(edge3["lm_offset_um"]),
                        "dice": rnd(edge3["lm_dice"]),
                        "enrichment": rnd(edge3["lm_enrichment"]),
                        "enrichment_p": rnd(edge3["lm_enrichment_p"]),
                        "result": "report only: hotspots enriched beyond the null but centroids far apart; "
                        "same gating cause as edge 3",
                    },
                    "rna_protein_primary": {
                        "spearman_at_0": rnd(offset.loc["rna_prot_primary", "score_at_0"]),
                        "smoothed_range": rnd(offset.loc["rna_prot_primary", "smoothed_range"]),
                        "result": "near-flat over +-100 um; cannot localise the offset",
                    },
                },
            },
            "details": {
                "initialisation": "CODEX outline fitted to piece-2 mask by Dice search over rotation/flip/shift: 204 deg, no flip",
                "fixed": "H&E haematoxylin channel (rgb2hed), hires piece-2 crop, Gaussian sigma 2 px, piece mask",
                "moving": "CODEX DAPI placed at the 204 deg initialisation",
                "metric": "Mattes mutual information, 50 bins, all pixels; shrink [4,2,1], smoothing [2,1,0] px",
                "optimisers": {
                    "affine": "regular step gradient descent, 300 it",
                    "bspline": "LBFGSB, 100 it",
                },
                "min_jacobian": transform_info["min_jacobian"],
                "median_cell_move_um": transform_info["median_cell_move_um"],
                "transform": {
                    "path": "data/aligned_files/codex_alignment/codex_S01_mar21_transform.h5",
                    "sha256": sha256(TRANSFORM),
                    "frame": "codex_S01_mar21_transform.json beside it (crop, initial placement, how cells move)",
                },
                "code": "scripts/Causer_et_al_2023/register_codex.py (from notebooks/Christian_EDA/Christian_Causer_et_al_2023.ipynb "
                "cells 60-70); method comparison in Christian_Causer_registration_comparison.ipynb",
                "alternatives_rejected": "VALIS (failed), STalign (unstable), ANTs SyN (AUC 0.84-0.90)",
                "paper_method": "Causer et al.: SimpleITK; CODEX DAPI downscaled, manually cropped and rotated (angle not "
                "reported); fixed = greyscale H&E; centred, affine then B-spline; mutual information. No code released.",
                "differences_from_paper": "fixed = haematoxylin channel not greyscale; rotation found by outline search "
                "(204 deg) not by hand; B-spline grid 4x4 chosen by AUC (paper grid size not reported)",
            },
        },
        {
            "moving": "spot_rna",
            "reference": "he",
            "kind": "affine",
            "baked": True,
            "method": "Space Ranger fiducial alignment of the same section; um scale from the 100 um spot "
            "pitch; origin shifted to the he.tif crop",
            "software": SPACERANGER,
            "qc": {
                "status": "missing",
                "reason": "same section as the H&E; Space Ranger reports no registration residual. The 100 um "
                "spot pitch defines the um scale of every file in this store (spots are 55 um across).",
            },
        },
        {
            "moving": "spot_protein",
            "reference": "he",
            "kind": "identity",
            "baked": True,
            "method": "built after registration: registered cells within 27.5 um averaged onto spot_rna centres",
            "software": "scripts/Causer_et_al_2023/build_causer_store.py",
            "qc": {
                "status": "missing",
                "reason": "no transform of its own; inherits registration[0] (cell_protein) residual",
            },
        },
    ],
    "protein_marker_qc": MARKER_QC,
    "known_limitations": [
        (
            f"{int(off.sum())} of {cell.n_obs} cells ({off.mean():.0%}) land on blank H&E "
            "(cell_protein.obs['on_he_tissue'] == False): CODEX is a serial section and the registration is "
            "not exact at the edges. Before the 2026-12-22 scale fix the CODEX overhung the top edge by "
            "190-380 um; after it, the top and bottom edges match within ~50 um in most strips (one strip "
            f"-108 um). {int((off & in_spot).sum())} off-tissue cells sit in {off_spots} spots, probably pale "
            "tissue or gaps the threshold misses (not checked). Filter on on_he_tissue for cell-level work."
        ),
        (
            "he.tif is the Space Ranger hires PNG (~3.86 um/px); the full-resolution H&E is not public. "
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

read_store(OUT)  # raises SchemaError listing every schema v1 violation


def check_output(folder):
    """Re-read the written folder and assert the output criteria beyond schema v1."""
    names = {f.name for f in folder.iterdir() if not f.name.startswith(".")}
    want = {f"{t}.h5ad" for t in STORE_FILES} | {"he.tif", "store.yaml", "concordance_spec.yaml"}
    assert names == want, f"folder holds {sorted(names)}, expected {sorted(want)}"
    info = yaml.safe_load((folder / "store.yaml").read_text())
    for entry in info["files"].values():
        assert sha256(folder / entry["path"]) == entry["sha256"], (
            f"{entry['path']} checksum mismatch"
        )
    tables = {t: ad.read_h5ad(folder / f"{t}.h5ad") for t in STORE_FILES}
    for t, a in tables.items():
        xy = np.asarray(a.obsm["spatial"])
        assert xy.shape == (a.n_obs, 2) and np.isfinite(xy).all(), (
            f"{t}: obsm['spatial'] not (n, 2) finite"
        )
        assert a.uns["value_scale"] == info["files"][t]["value_scale"], (
            f"{t}: value_scale disagrees"
        )
        x = a.X.data if sparse.issparse(a.X) else np.asarray(a.X)
        assert (x >= 0).all(), f"{t}: X has negative values, not raw"
        if a.uns["value_scale"] == "raw_counts":
            assert (x == np.round(x)).all(), f"{t}: X is not whole counts"
        for c in ("section_id", "sample_id", "patient_id"):
            assert a.obs[c].notna().all(), f"{t}: obs {c} has missing values"
        assert set(a.obs["sample_id"]) == {SAMPLE_ID} and set(a.obs["patient_id"]) == {PATIENT_ID}
    rna, prot = tables["spot_rna"], tables["spot_protein"]
    assert (rna.obs_names == prot.obs_names).all() and np.array_equal(
        rna.obsm["spatial"], prot.obsm["spatial"]
    ), "spot_rna and spot_protein spots differ"
    pitch = np.median(cKDTree(rna.obsm["spatial"]).query(rna.obsm["spatial"], k=2)[0][:, 1])
    assert abs(pitch - 100) < 5, f"spot pitch {pitch:.1f}, expected ~100 um: coordinates not in um?"
    reg = {r["moving"]: r for r in info["registration"]}
    assert set(reg) == STORE_FILES, f"registration covers {sorted(reg)}"
    assert all(r["method"] and r["kind"] for r in reg.values())
    qc = reg["cell_protein"]["qc"]
    assert isinstance(qc["residual_um"], float) and qc["residual_definition"]
    sel = qc["selection_metric"]
    assert sel["circular"] is True and sel["definition"] and isinstance(sel["value"], float)
    assert {"peak_dx_um", "peak_dy_um", "status"} <= set(qc["auc_shift"])
    assert qc["independent_checks"]["spec"]["sha256"] == sha256(SPEC), "store's spec copy is stale"
    return pitch


pitch = check_output(OUT)
print(f"output criteria met (spot pitch {pitch:.1f} um)")
print(f"wrote {OUT} (schema v{SCHEMA_VERSION} valid)")
print(
    f"  spot_rna {spot_rna.shape}, spot_protein {spot_protein.shape}, cell_protein {cell.shape}, he {he.shape}"
)
print(
    f"  piece-2 spots {in_p2.sum()}, kept {len(paired)}; cells assigned {grp.size}/{cell.n_obs}, dropped outside he.tif {cells_outside}"
)
