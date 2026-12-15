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

Usage: python scripts/Causer_et_al_2023/method_selection/paper_method_registration.py   (from repo root; ~5-10 min)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.morphology import dilation, disk
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alignment_scoring import (
    CARCINOMA,
    LYMPHOCYTE,
    ROOT,
    hema_per_spot,
    mar21_tissue,
    mar21_visium,
    pan_pos,
    score_alignment,
    spots_in_piece2,
)
from register_codex import (
    codex_image,
    codex_mask_points,
    load_codex,
    move_cells,
    outline_shift,
    register,
    rot_flip,
    to_sitk,
    warp_codex,
)

# The state the main notebook builds (cells 3, 22, 31, 35, 45, 47, 53, 55), from the shared code
codex, img, tissue = load_codex(), codex_image(), mar21_tissue()
he, um_per_hires = tissue.he, tissue.um_per_hires
X0, Y0, X1, Y1 = tissue.crop
s0 = outline_shift(tissue, codex_mask_points(img))
rna = mar21_visium()
slide_um, in_p2 = spots_in_piece2(rna, tissue)
spots_p2 = slide_um[in_p2]
lab = rna.obs["pathologist_annotation"].to_numpy()[in_p2]
pan = pan_pos(codex)
hema_spot = hema_per_spot(he, um_per_hires, spots_p2)
piece2_full = dilation(tissue.groups == tissue.piece2.label, disk(15))


def score(xy_um):
    """Fixed-set + legacy AUC (alignment_scoring.score_alignment); returns (metrics, kernel scores)."""
    return score_alignment(xy_um, spots_p2, lab, pan, hema_spot)


def dapi_in_frame(ox, oy, shape):
    """DAPI (level 3) rotated 204 deg and placed by the outline fit, in a hires frame whose
    top-left is hires px (ox, oy)."""
    return (warp_codex(img[0], s0, um_per_hires, [ox, oy], shape) * 255).astype(np.uint8)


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
    cells_px = start_um / um_per_hires - [ox, oy]
    for step, tx in register(F, M, v["mask"], v["aff"], v["bs"], [4, 8]).items():
        moved, jmin = move_cells(tx, cells_px, F, piece2_full[fr["sl"]])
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
