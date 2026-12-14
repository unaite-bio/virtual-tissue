#!/usr/bin/env python
"""Register CODEX S01 to the MAR21 H&E (tissue piece 2) and write the aligned CODEX cells.

The code of notebooks/Christian_EDA/Christian_Causer_et_al_2023.ipynb cells 60-70, with the state it
needs from earlier cells (3, 22, 31, 33, 35, 53, 55) rebuilt here. Method chosen in
Christian_Causer_registration_comparison.ipynb:

  1. Initial placement: CODEX tissue outline fitted to the piece-2 H&E mask by Dice, 204 deg, no flip
     (the notebook searches 5 pieces x 2 flips x 120 angles; only the chosen one is recomputed here).
  2. SimpleITK, Mattes MI: affine, then B-spline 4x4 on top. Fixed = H&E haematoxylin (hires crop),
     moving = CODEX DAPI at the 204 deg placement. One thread, all pixels: deterministic.
  3. Cells moved by the inverted displacement field into Visium slide um.

Writes to <out> (default data/aligned_files/codex_alignment/):
  codex_S01_mar21_aligned.h5ad   CODEX cells; obsm["spatial_mar21_um"] = registered (x, y), slide um
  codex_S01_mar21_aligned.csv    the same positions, plus Visium full-res px
  codex_S01_mar21_transform.h5   SimpleITK affine + B-spline (sitk.ReadTransform); maps H&E-crop px to
                                 moving px; see the JSON for the frame
  codex_S01_mar21_transform.json frame of the transform, initial placement, QC

Usage: python scripts/register_codex.py [out_dir]   (from any folder; ~2-5 min)
"""

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import SimpleITK as sitk
import tifffile
from PIL import Image
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.morphology import closing, dilation, disk, opening, remove_small_objects
from skimage.transform import warp

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/Causer_et_al_2023"
MAR = DATA / "Visium_S01_MAR21"
CODEX = DATA / "CODEX_S01"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/aligned_files/codex_alignment"
ANGLE = 204  # outline-fit rotation, no flip (notebook cell 35)
UM_PER_CODEX_PX = 0.3774 * 8  # qptiff pyramid level 3

sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)  # deterministic


# ---------------------------------------------------------------- CODEX cells (cell 3)
raw = pd.read_csv(
    CODEX / "measurement_cell_S01_2_8_9.tsv", sep="\t", dtype=str, keep_default_na=False
)
cells = raw[~raw["Image"].eq("Image")].drop_duplicates().reset_index(drop=True)  # 5x rows -> 53,697
meta_cols = ["Image", "Name", "Class", "Parent", "ROI"]
num_cols = [c for c in cells.columns if c not in meta_cols]
cells[num_cols] = cells[num_cols].apply(pd.to_numeric)
markers = [
    c.removeprefix("Nucleus: ").removesuffix(" mean")
    for c in cells.columns
    if c.startswith("Nucleus: ") and c.endswith(" mean")
]
morph = [c for c in cells.columns if ":" in c and not any(m in c for m in markers)]
codex = ad.AnnData(
    X=cells[[f"Cell: {m} mean" for m in markers]].to_numpy(np.float32),
    obs=cells[morph].rename(columns=lambda c: c.replace(": ", "_").replace(" ", "_")),
)
codex.obs_names = [f"cell_{i}" for i in range(codex.n_obs)]
codex.var_names = [m.split("-BX")[0].split("-CX")[0] for m in markers]
codex.var["panel_name"] = markers
for comp in ["Nucleus", "Cytoplasm"]:
    codex.layers[f"{comp.lower()}_mean"] = cells[[f"{comp}: {m} mean" for m in markers]].to_numpy(
        np.float32
    )
codex.obsm["spatial"] = cells[["Centroid X µm", "Centroid Y µm"]].to_numpy(float)

# ---------------------------------------------------------------- H&E and tissue pieces (cell 22)
he = np.asarray(Image.open(MAR / "spatial/tissue_hires_image.png"))[..., :3]
sf = json.loads((MAR / "spatial/scalefactors_json.json").read_text())
um_per_fullres = 55 / sf["spot_diameter_fullres"]
um_per_hires = um_per_fullres / sf["tissue_hires_scalef"]

vis_mask = ndi.gaussian_filter(he.mean(axis=2), 2) < 200
frame = 110  # fiducial frame
vis_mask[:frame] = vis_mask[-frame:] = False
vis_mask[:, :frame] = vis_mask[:, -frame:] = False
vis_mask = remove_small_objects(closing(vis_mask, disk(3)), max_size=300)
groups = label(dilation(vis_mask, disk(15)))
props = sorted([r for r in regionprops(groups) if r.area > 20000], key=lambda r: -r.area)
piece2 = props[1]  # pieces numbered by area; CODEX matches piece 2


# ---------------------------------------------------------------- CODEX tissue mask (cell 31)
def stretch(x):
    lo, hi = np.percentile(x, [1, 99.5])
    return np.clip((x - lo) / (hi - lo), 0, 1)


img = tifffile.TiffFile(CODEX / "Experiment_240522_Jaz(8_9).qptiff").series[0].levels[3].asarray()
signal = ndi.gaussian_filter(stretch(img[0]) + stretch(img[6]), 4)  # DAPI + PanCK
codex_mask = ndi.binary_fill_holes(
    remove_small_objects(
        opening(closing(signal > threshold_otsu(signal), disk(4)), disk(3)), max_size=400
    )
)
rows, cols = np.nonzero(codex_mask)
mask_pts_um = np.column_stack([cols, rows]) * UM_PER_CODEX_PX


# ---------------------------------------------------------------- 204 deg outline fit (cells 33, 35)
def rot_flip(pts_um, angle_deg, flip):
    """Mirror x (optional), then rotate about the origin. Units stay um."""
    p = pts_um * np.array([-1, 1]) if flip else pts_um
    a = np.deg2rad(angle_deg)
    return p @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]).T


def rasterise(pts_px):
    origin = np.floor(pts_px.min(axis=0)).astype(int)
    ij = np.round(pts_px - origin).astype(int)
    im = np.zeros(ij.max(axis=0)[::-1] + 1, bool)
    im[ij[:, 1], ij[:, 0]] = True
    return closing(im, disk(1)), origin


y0, x0, y1, x1 = piece2.bbox
piece_mask = (groups[y0:y1, x0:x1] == piece2.label) & vis_mask[y0:y1, x0:x1]
codex_im, origin = rasterise(rot_flip(mask_pts_um, ANGLE, False) / um_per_hires)
overlap = fftconvolve(piece_mask.astype(float), codex_im[::-1, ::-1].astype(float), mode="full")
dice = 2 * overlap / (piece_mask.sum() + codex_im.sum())
i, j = np.unravel_index(np.argmax(dice), dice.shape)
tl = np.array([j - codex_im.shape[1] + 1, i - codex_im.shape[0] + 1])
s0 = (tl + np.array([x0, y0]) - origin).astype(float)  # hires px shift of the 204 deg placement

# ---------------------------------------------------------------- crop and moving image (cell 53)
pad = 60
Y0, X0 = max(y0 - pad, 0), max(x0 - pad, 0)
Y1, X1 = min(y1 + pad, he.shape[0]), min(x1 + pad, he.shape[1])
fixed_mask = dilation(groups == piece2.label, disk(15))[Y0:Y1, X0:X1]


def warp_codex(image, angle, shift_hires):
    """Resample a CODEX level-3 image into the H&E crop (rot_flip convention, no flip)."""
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def inv(xy):  # (col, row) in the H&E crop -> (col, row) in the CODEX image
        return ((xy + [X0, Y0] - np.asarray(shift_hires)) * um_per_hires @ R) / UM_PER_CODEX_PX

    return warp(image, inv, output_shape=(Y1 - Y0, X1 - X0), order=1, cval=0)


# ---------------------------------------------------------------- register (cells 60, 62)
def to_sitk(a):
    a = a.astype(np.float32)
    return sitk.GetImageFromArray((a - a.min()) / (np.ptp(a) + 1e-9))


F = to_sitk(ndi.gaussian_filter(rgb2hed(he[Y0:Y1, X0:X1])[..., 0], 1))
M = to_sitk((warp_codex(img[0], ANGLE, s0) * 255).astype(np.uint8))
cells_204 = (rot_flip(codex.obsm["spatial"], ANGLE, False) + s0 * um_per_hires) / um_per_hires - [
    X0,
    Y0,
]


def mi_method():
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.NONE)  # all pixels
    R.SetMetricFixedMask(sitk.GetImageFromArray(fixed_mask.astype(np.uint8)))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetShrinkFactorsPerLevel([4, 2, 1])
    R.SetSmoothingSigmasPerLevel([2, 1, 0])
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    return R


R = mi_method()
R.SetOptimizerAsRegularStepGradientDescent(learningRate=1.0, minStep=1e-4, numberOfIterations=300)
R.SetOptimizerScalesFromPhysicalShift()
R.SetInitialTransform(
    sitk.CenteredTransformInitializer(
        F, M, sitk.AffineTransform(2), sitk.CenteredTransformInitializerFilter.GEOMETRY
    ),
    inPlace=False,
)
tx = R.Execute(F, M)
affine = sitk.AffineTransform(tx.GetNthTransform(0) if tx.GetName() == "CompositeTransform" else tx)

R = mi_method()
R.SetOptimizerAsLBFGSB(
    gradientConvergenceTolerance=1e-5,
    numberOfIterations=100,
    maximumNumberOfCorrections=5,
    maximumNumberOfFunctionEvaluations=1000,
)
bspline = sitk.BSplineTransformInitializer(F, [4, 4], order=3)
R.SetMovingInitialTransform(affine)
R.SetInitialTransform(bspline, inPlace=True)
R.Execute(F, M)
final_tx = sitk.CompositeTransform([affine, bspline])

# ---------------------------------------------------------------- move cells (cell 64)
# sitk maps fixed -> moving, so invert the displacement field to move the cells
disp = sitk.TransformToDisplacementField(
    final_tx, sitk.sitkVectorFloat64, F.GetSize(), F.GetOrigin(), F.GetSpacing(), F.GetDirection()
)
jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(disp))[fixed_mask]
inv_tx = sitk.DisplacementFieldTransform(
    sitk.InvertDisplacementField(disp, maximumNumberOfIterations=50, enforceBoundaryCondition=False)
)
cells_aligned = np.array([inv_tx.TransformPoint(p) for p in cells_204.tolist()])
codex.obsm["spatial_mar21_um"] = (cells_aligned + [X0, Y0]) * um_per_hires
move = float(np.median(np.linalg.norm(cells_aligned - cells_204, axis=1)) * um_per_hires)
print(f"min Jacobian {jac.min():.2f} (> 0: no folding), median cell move {move:.0f} µm")

# ---------------------------------------------------------------- save (cell 70)
OUT.mkdir(parents=True, exist_ok=True)
codex.write_h5ad(OUT / "codex_S01_mar21_aligned.h5ad")
xy = codex.obsm["spatial_mar21_um"]
pd.DataFrame(
    {
        "x_um": xy[:, 0],
        "y_um": xy[:, 1],
        "x_fullres": xy[:, 0] / um_per_fullres,
        "y_fullres": xy[:, 1] / um_per_fullres,
    },
    index=codex.obs_names,
).to_csv(OUT / "codex_S01_mar21_aligned.csv", index_label="cell")
sitk.WriteTransform(final_tx, str(OUT / "codex_S01_mar21_transform.h5"))
frame_info = {
    "transform_file": "codex_S01_mar21_transform.h5",
    "maps": "fixed point (x, y) in H&E hires-crop px -> moving point in the same px frame",
    "fixed": "rgb2hed haematoxylin of tissue_hires_image.png[y0:y1, x0:x1], Gaussian sigma 1 px",
    "moving": f"CODEX DAPI level 3, rotated {ANGLE} deg and shifted by initial_shift_hires_px",
    "cells": "slide_um = (inverse(transform)(cell_crop_px) + [x0, y0]) * um_per_hires_px, where "
    f"cell_crop_px = (rot_flip(native_um, {ANGLE}) + initial_shift_hires_px * um_per_hires_px) "
    "/ um_per_hires_px - [x0, y0]",
    "crop_hires_px": {"x0": int(X0), "y0": int(Y0), "x1": int(X1), "y1": int(Y1)},
    "um_per_hires_px": um_per_hires,
    "initial_angle_deg": ANGLE,
    "initial_shift_hires_px": s0.tolist(),
    "min_jacobian": round(float(jac.min()), 4),
    "median_cell_move_um": round(move, 2),
    "simpleitk": sitk.Version_VersionString(),
}
(OUT / "codex_S01_mar21_transform.json").write_text(json.dumps(frame_info, indent=2))
print(f"wrote {OUT}")
