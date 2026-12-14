#!/usr/bin/env python
"""Replicate Causer et al. 2023's CODEX -> H&E registration as written, and score it against
the haematoxylin + mask + B-spline 4x4 method with the same pathologist AUC check.

Paper (Methods, "Image-based integrative analysis of PhenoCycler and Visium data"):
  - CODEX downscaled to the Visium histology resolution
  - DAPI cropped and rotated to the same capture area and orientation (by hand; angle not reported)
  - fixed = Visium histology image converted to greyscale; moving = DAPI
  - images centred, then affine at lower resolution, then B-spline on the affine; mutual information
Not reported (choices here): B-spline grid (4 and 8 tried), MI bins (50), pyramid, optimisers.
The hand rotation is stood in for by the 204 deg outline-fit placement.

Variants (all deterministic: 1 thread, every pixel):
  paper_full   greyscale, WHOLE capture-area image, no mask, affine at 4x/2x, B-spline at 1x
  paper_crop   same, but piece-2 crop (isolates the effect of the other tissue/fiducials)
  grey_mask    greyscale, piece-2 crop + tissue mask, pyramid 4/2/1 both steps (comparison notebook)
  haem_mask    haematoxylin, crop + mask, 4/2/1 (the method used for the store)

Usage: python scripts/method_selection/paper_method_registration.py   (from repo root; ~5-10 min)
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from IPython.core.interactiveshell import InteractiveShell

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from alignment_scoring import CARCINOMA, LYMPHOCYTE, score_alignment

NB = ROOT / "notebooks/Christian_EDA/Christian_Causer_et_al_2023.ipynb"

# Rebuild the main notebook's state, skipping cells that write files
os.chdir(NB.parent)
sh = InteractiveShell.instance()
for c in json.loads(NB.read_text())["cells"]:
    src = "".join(c["source"])
    if c["cell_type"] != "code" or "write_h5ad" in src or "to_csv" in src:
        continue
    r = sh.run_cell(src, silent=True)
    if not r.success:
        raise RuntimeError(f"notebook cell failed:\n{src[:300]}") from (
            r.error_in_exec or r.error_before_exec
        )
ns = sh.user_ns

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.morphology import dilation, disk
from skimage.transform import warp
from sklearn.metrics import roc_auc_score

sitk.ProcessObject_SetGlobalDefaultNumberOfThreads(1)
he, img, codex = ns["he"], ns["img"], ns["codex"]
X0, Y0, X1, Y1 = ns["X0"], ns["Y0"], ns["X1"], ns["Y1"]
um_per_hires, um_per_codex_px = ns["um_per_hires"], ns["um_per_codex_px"]
s0, rot_flip, groups, r2 = ns["s0"], ns["rot_flip"], ns["groups"], ns["pieces"][2]
spots_p2, lab, pan_pos, hema_spot = ns["spots_p2"], ns["lab"], ns["pan_pos"], ns["hema_spot"]
piece2_full = dilation(groups == r2.label, disk(15))


def score(xy_um):
    """Fixed-set + legacy AUC (see scripts/alignment_scoring.py); returns (metrics, kernel scores)."""
    return score_alignment(xy_um, spots_p2, lab, pan_pos, hema_spot)


def to_sitk(a):
    a = a.astype(np.float32)
    return sitk.GetImageFromArray((a - a.min()) / (np.ptp(a) + 1e-9))


def dapi_in_frame(ox, oy, shape):
    """DAPI (level 3) rotated 204 deg and placed by the outline fit, in a hires frame whose
    top-left is hires px (ox, oy)."""
    a = np.deg2rad(204)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])

    def inv(xy):
        return (((xy + [ox, oy] - s0) * um_per_hires) @ R) / um_per_codex_px

    return (warp(img[0], inv, output_shape=shape, order=1, cval=0) * 255).astype(np.uint8)


def method(mask, shrink, smooth):
    R = sitk.ImageRegistrationMethod()
    R.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    R.SetMetricSamplingStrategy(R.NONE)
    if mask is not None:
        R.SetMetricFixedMask(sitk.GetImageFromArray(mask.astype(np.uint8)))
    R.SetInterpolator(sitk.sitkLinear)
    R.SetShrinkFactorsPerLevel(shrink)
    R.SetSmoothingSigmasPerLevel(smooth)
    R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    return R


def register(F, M, mask, aff_pyr, bs_pyr, mesh):
    R = method(mask, *aff_pyr)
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
    for m in mesh:
        R = method(mask, *bs_pyr)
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


def move_cells(tx, pts, F):
    if tx.GetName() == "AffineTransform":
        inv = tx.GetInverse()
        jmin = np.nan
    else:
        field = sitk.TransformToDisplacementField(
            tx, sitk.sitkVectorFloat64, F.GetSize(), F.GetOrigin(), F.GetSpacing(), F.GetDirection()
        )
        jac = sitk.GetArrayFromImage(sitk.DisplacementFieldJacobianDeterminant(field))
        jmin = float(jac[piece2_mask_for(F)].min())
        inv = sitk.DisplacementFieldTransform(
            sitk.InvertDisplacementField(
                field, maximumNumberOfIterations=50, enforceBoundaryCondition=False
            )
        )
    return np.array([inv.TransformPoint(p) for p in pts.tolist()]), jmin


_masks = {}


def piece2_mask_for(F):
    return _masks[F.GetSize()]


start_um = rot_flip(codex.obsm["spatial"], 204, False) + s0 * um_per_hires  # slide µm
grey = he.mean(axis=2) / 255  # paper: greyscale, not inverted (MI is insensitive to inversion)
haem = ndi.gaussian_filter(rgb2hed(he)[..., 0], 1)
full_shape = he.shape[:2]
crop = (slice(Y0, Y1), slice(X0, X1))
crop_mask = piece2_full[crop]

frames = {
    "full": {"origin": (0, 0), "shape": full_shape, "sl": (slice(None), slice(None))},
    "crop": {"origin": (X0, Y0), "shape": crop_mask.shape, "sl": crop},
}
variants = {
    "paper_full": {
        "frame": "full",
        "fixed": grey,
        "mask": None,
        "aff": ([4, 2], [2, 1]),
        "bs": ([1], [0]),
    },
    "paper_crop": {
        "frame": "crop",
        "fixed": grey,
        "mask": None,
        "aff": ([4, 2], [2, 1]),
        "bs": ([1], [0]),
    },
    "grey_mask": {
        "frame": "crop",
        "fixed": 1 - grey,
        "mask": crop_mask,
        "aff": ([4, 2, 1], [2, 1, 0]),
        "bs": ([4, 2, 1], [2, 1, 0]),
    },
    "haem_mask": {
        "frame": "crop",
        "fixed": haem,
        "mask": crop_mask,
        "aff": ([4, 2, 1], [2, 1, 0]),
        "bs": ([4, 2, 1], [2, 1, 0]),
    },
}


def mutual_info(a, b, mask, bins=50):
    """Histogram MI (nats) and normalised MI = (H(a)+H(b))/H(a,b) over mask pixels."""
    h, _, _ = np.histogram2d(a[mask], b[mask], bins=bins)
    p = h / h.sum()
    px, py = p.sum(1), p.sum(0)
    nz = p > 0
    hxy = -(p[nz] * np.log(p[nz])).sum()
    hx = -(px[px > 0] * np.log(px[px > 0])).sum()
    hy = -(py[py > 0] * np.log(py[py > 0])).sum()
    return hx + hy - hxy, (hx + hy) / hxy


# Common evaluation: warped DAPI in the piece-2 crop, scored on the piece-2 mask against both
# fixed images, same bins, whatever image/frame the method itself optimised on
eval_fixed = {"grey": grey[crop], "haem": haem[crop]}
eval_mask = crop_mask


def mi_row(dapi_crop):
    inside = eval_mask & (dapi_crop > 0)  # ignore area the warped DAPI does not cover
    out = {}
    for k, f in eval_fixed.items():
        mi, nmi = mutual_info(f, dapi_crop, inside)
        out[f"MI_{k}"], out[f"NMI_{k}"] = mi, nmi
    out["eval_px"] = int(inside.sum())
    return out


rows, pts_store = [], {}
m0, _ = score(start_um)
rows.append(
    dict(
        variant="start",
        step="rigid 204 deg",
        **m0,
        **mi_row(dapi_in_frame(X0, Y0, crop_mask.shape).astype(np.float32)),
    )
)
for name, v in variants.items():
    fr = frames[v["frame"]]
    ox, oy = fr["origin"]
    F = to_sitk(v["fixed"][fr["sl"]])
    M = to_sitk(dapi_in_frame(ox, oy, fr["shape"]))
    _masks[F.GetSize()] = piece2_full[fr["sl"]]
    cells_px = start_um / um_per_hires - [ox, oy]
    for step, tx in register(F, M, v["mask"], v["aff"], v["bs"], [4, 8]).items():
        moved, jmin = move_cells(tx, cells_px, F)
        xy_um = (moved + [ox, oy]) * um_per_hires
        m, _ = score(xy_um)
        move = float(np.median(np.linalg.norm(moved - cells_px, axis=1)) * um_per_hires)
        warped = sitk.GetArrayFromImage(sitk.Resample(M, F, tx, sitk.sitkLinear, 0.0))
        if v["frame"] == "full":
            warped = warped[crop]
        rows.append(
            dict(
                variant=name,
                step=step,
                **m,
                median_move_um=move,
                min_jacobian=jmin,
                **mi_row(warped),
            )
        )
        pts_store[(name, step)] = xy_um
        print(rows[-1], flush=True)

res = pd.DataFrame(rows)
print("\n", res.round(4).to_string(index=False))

# Paired bootstrap of AUC_fixed: each variant vs haem_mask 4x4 (the store's method), on the
# identical fixed spot set (no per-method exclusion)
ref = pts_store[("haem_mask", "B-spline 4x4")]
_, f_ref = score(ref)
ok = np.isin(lab, [CARCINOMA, LYMPHOCYTE])
y = (lab[ok] == CARCINOMA).astype(int)
rng = np.random.default_rng(0)
print("\nAUC_fixed difference vs haem_mask B-spline 4x4 (paired bootstrap, 2000x, 95% CI)")
for (name, step), xy in pts_store.items():
    if (name, step) == ("haem_mask", "B-spline 4x4"):
        continue
    _, f1 = score(xy)
    a, b = f1[ok], f_ref[ok]
    ic, il = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(2000):
        k = np.r_[rng.choice(ic, len(ic)), rng.choice(il, len(il))]
        d.append(roc_auc_score(y[k], a[k]) - roc_auc_score(y[k], b[k]))
    print(
        f"  {name:11s} {step:13s} {roc_auc_score(y, a) - roc_auc_score(y, b):+.3f} "
        f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]  (common spots {ok.sum()})"
    )

out = ROOT / "data/aligned_files/paper_method_comparison.csv"
res.to_csv(out, index=False)
print("wrote", out)
