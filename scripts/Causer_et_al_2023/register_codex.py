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

The functions are also used by method_selection/paper_method_registration.py.

Usage: python scripts/Causer_et_al_2023/register_codex.py [out_dir]   (from any folder; ~2-5 min)
"""

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import SimpleITK as sitk
import tifffile
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from skimage.morphology import closing, dilation, disk, opening, remove_small_objects
from skimage.transform import warp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment_scoring import ROOT, mar21_tissue

CODEX = ROOT / "data/Causer_et_al_2023/CODEX_S01"
ANGLE = 204  # outline-fit rotation, no flip (notebook cell 35)
UM_PER_CODEX_PX = 0.3774 * 8  # qptiff pyramid level 3
PYRAMID = ([4, 2, 1], [2, 1, 0])  # shrink factors, smoothing sigmas (px)

sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)  # deterministic


def load_codex():
    """CODEX cells as AnnData from the QuPath table (notebook cell 3); obsm["spatial"] = native um."""
    raw = pd.read_csv(
        CODEX / "measurement_cell_S01_2_8_9.tsv", sep="\t", dtype=str, keep_default_na=False
    )
    cells = raw[~raw["Image"].eq("Image")].drop_duplicates().reset_index(drop=True)  # 5x -> 53,697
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
        codex.layers[f"{comp.lower()}_mean"] = cells[
            [f"{comp}: {m} mean" for m in markers]
        ].to_numpy(np.float32)
    codex.obsm["spatial"] = cells[["Centroid X µm", "Centroid Y µm"]].to_numpy(float)
    return codex


def codex_image():
    """CODEX qptiff pyramid level 3, (channel, y, x); channel 0 = DAPI, 6 = PanCK."""
    path = CODEX / "Experiment_240522_Jaz(8_9).qptiff"
    return tifffile.TiffFile(path).series[0].levels[3].asarray()


def stretch(x):
    lo, hi = np.percentile(x, [1, 99.5])
    return np.clip((x - lo) / (hi - lo), 0, 1)


def codex_mask(img):
    """CODEX tissue mask (DAPI + PanCK, notebook cell 31) on the level-3 image grid."""
    signal = ndi.gaussian_filter(stretch(img[0]) + stretch(img[6]), 4)
    mask = closing(signal > threshold_otsu(signal), disk(4))
    return ndi.binary_fill_holes(remove_small_objects(opening(mask, disk(3)), max_size=400))


def codex_mask_points(img):
    """CODEX tissue mask as (x, y) points in native um."""
    rows, cols = np.nonzero(codex_mask(img))
    return np.column_stack([cols, rows]) * UM_PER_CODEX_PX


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


def outline_shift(tissue, mask_pts_um, angle=ANGLE):
    """Hires px shift that best overlays (Dice) the rotated CODEX outline on piece 2 (cells 33, 35)."""
    y0, x0, y1, x1 = tissue.piece2.bbox
    piece = (tissue.groups[y0:y1, x0:x1] == tissue.piece2.label) & tissue.vis_mask[y0:y1, x0:x1]
    im, origin = rasterise(rot_flip(mask_pts_um, angle, False) / tissue.um_per_hires)
    overlap = fftconvolve(piece.astype(float), im[::-1, ::-1].astype(float), mode="full")
    dice = 2 * overlap / (piece.sum() + im.sum())
    i, j = np.unravel_index(np.argmax(dice), dice.shape)
    tl = np.array([j - im.shape[1] + 1, i - im.shape[0] + 1])
    return (tl + np.array([x0, y0]) - origin).astype(float)


def warp_codex(image, shift_hires, um_per_hires, origin, shape, angle=ANGLE, order=1):
    """Resample a CODEX level-3 image, rotated by `angle` and shifted, into the H&E hires frame
    whose top-left pixel is `origin` (x, y) (rot_flip convention, no flip)."""
    a = np.deg2rad(angle)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def inv(xy):  # (col, row) in the H&E frame -> (col, row) in the CODEX image
        return ((xy + origin - np.asarray(shift_hires)) * um_per_hires @ R) / UM_PER_CODEX_PX

    return warp(image, inv, output_shape=shape, order=order, cval=0)


def to_sitk(a):
    a = a.astype(np.float32)
    return sitk.GetImageFromArray((a - a.min()) / (np.ptp(a) + 1e-9))


def mi_method(mask, shrink, smooth):
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.NONE)  # all pixels
    if mask is not None:
        R.SetMetricFixedMask(sitk.GetImageFromArray(mask.astype(np.uint8)))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetShrinkFactorsPerLevel(shrink)
    R.SetSmoothingSigmasPerLevel(smooth)
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    return R


def register(F, M, mask, aff_pyr=PYRAMID, bs_pyr=PYRAMID, meshes=(4,)):
    """Affine, then a B-spline on top of it per mesh size; {"affine": ..., "B-spline 4x4": ...}."""
    R = mi_method(mask, *aff_pyr)
    R.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4, numberOfIterations=300
    )
    R.SetOptimizerScalesFromPhysicalShift()
    R.SetInitialTransform(
        sitk.CenteredTransformInitializer(
            F, M, sitk.AffineTransform(2), sitk.CenteredTransformInitializerFilter.GEOMETRY
        ),
        inPlace=False,
    )
    tx = R.Execute(F, M)
    aff = sitk.AffineTransform(
        tx.GetNthTransform(0) if tx.GetName() == "CompositeTransform" else tx
    )
    out = {"affine": aff}
    for m in meshes:
        R = mi_method(mask, *bs_pyr)
        R.SetOptimizerAsLBFGSB(
            gradientConvergenceTolerance=1e-5,
            numberOfIterations=100,
            maximumNumberOfCorrections=5,
            maximumNumberOfFunctionEvaluations=1000,
        )
        bs = sitk.BSplineTransformInitializer(F, [m, m], order=3)
        R.SetMovingInitialTransform(aff)
        R.SetInitialTransform(bs, inPlace=True)
        R.Execute(F, M)
        out[f"B-spline {m}x{m}"] = sitk.CompositeTransform([aff, bs])
    return out


def move_cells(tx, pts_px, F, mask):
    """Move points by the inverse of tx (sitk maps fixed -> moving); return (moved, min Jacobian
    over mask). A non-affine tx is inverted through its displacement field."""
    if tx.GetName() == "AffineTransform":
        return np.array([tx.GetInverse().TransformPoint(p) for p in pts_px.tolist()]), np.nan
    field = sitk.TransformToDisplacementField(
        tx, sitk.sitkVectorFloat64, F.GetSize(), F.GetOrigin(), F.GetSpacing(), F.GetDirection()
    )
    jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
    inv = sitk.DisplacementFieldTransform(
        sitk.InvertDisplacementField(
            field, maximumNumberOfIterations=50, enforceBoundaryCondition=False
        )
    )
    return np.array([inv.TransformPoint(p) for p in pts_px.tolist()]), float(jac[mask].min())


def main(out):
    codex, img, t = load_codex(), codex_image(), mar21_tissue()
    s0 = outline_shift(t, codex_mask_points(img))
    X0, Y0, X1, Y1 = t.crop
    fixed_mask = dilation(t.groups == t.piece2.label, disk(15))[Y0:Y1, X0:X1]

    # register (cells 60, 62)
    F = to_sitk(ndi.gaussian_filter(rgb2hed(t.he[Y0:Y1, X0:X1])[..., 0], 1))
    M = to_sitk(
        (warp_codex(img[0], s0, t.um_per_hires, [X0, Y0], (Y1 - Y0, X1 - X0)) * 255).astype(
            np.uint8
        )
    )
    final_tx = register(F, M, fixed_mask)["B-spline 4x4"]

    # move cells into Visium um (cell 64)
    u = t.um_per_hires
    cells_204 = (rot_flip(codex.obsm["spatial"], ANGLE, False) + s0 * u) / u - [X0, Y0]
    cells_aligned, jac_min = move_cells(final_tx, cells_204, F, fixed_mask)
    codex.obsm["spatial_mar21_um"] = (cells_aligned + [X0, Y0]) * u
    move = float(np.median(np.linalg.norm(cells_aligned - cells_204, axis=1)) * u)
    print(f"min Jacobian {jac_min:.2f} (> 0: no folding), median cell move {move:.0f} µm")

    # save (cell 70)
    out.mkdir(parents=True, exist_ok=True)
    codex.write_h5ad(out / "codex_S01_mar21_aligned.h5ad")
    xy = codex.obsm["spatial_mar21_um"]
    pd.DataFrame(
        {
            "x_um": xy[:, 0],
            "y_um": xy[:, 1],
            "x_fullres": xy[:, 0] / t.um_per_fullres,
            "y_fullres": xy[:, 1] / t.um_per_fullres,
        },
        index=codex.obs_names,
    ).to_csv(out / "codex_S01_mar21_aligned.csv", index_label="cell")
    sitk.WriteTransform(final_tx, str(out / "codex_S01_mar21_transform.h5"))
    frame_info = {
        "transform_file": "codex_S01_mar21_transform.h5",
        "maps": "fixed point (x, y) in H&E hires-crop px -> moving point in the same px frame",
        "fixed": "rgb2hed haematoxylin of tissue_hires_image.png[y0:y1, x0:x1], Gaussian sigma 1 px",
        "moving": f"CODEX DAPI level 3, rotated {ANGLE} deg and shifted by initial_shift_hires_px",
        "cells": "slide_um = (inverse(transform)(cell_crop_px) + [x0, y0]) * um_per_hires_px, where "
        f"cell_crop_px = (rot_flip(native_um, {ANGLE}) + initial_shift_hires_px * um_per_hires_px) "
        "/ um_per_hires_px - [x0, y0]",
        "crop_hires_px": {"x0": int(X0), "y0": int(Y0), "x1": int(X1), "y1": int(Y1)},
        "um_per_hires_px": u,
        "initial_angle_deg": ANGLE,
        "initial_shift_hires_px": s0.tolist(),
        "min_jacobian": round(jac_min, 4),
        "median_cell_move_um": round(move, 2),
        "simpleitk": sitk.Version_VersionString(),
    }
    (out / "codex_S01_mar21_transform.json").write_text(json.dumps(frame_info, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/aligned_files/codex_alignment")
