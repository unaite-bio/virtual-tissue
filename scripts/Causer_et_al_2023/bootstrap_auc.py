#!/usr/bin/env python
"""Paired bootstrap of AUC_fixed differences between CODEX placements (report-only diagnostic).

Placements, all rebuilt here at the store's um scale (100 um spot lattice):
  rigid 204        outline fit (register_codex.outline_shift), the registration's starting point
  rigid NCC        best rotation (198-220 deg, 0.5 deg steps) and shift (+-60 hires px) by masked NCC of
                   CODEX DAPI against H&E haematoxylin (port of the main notebook, cell 55)
  B-spline 4x4     the registration the store was built from (codex_S01_mar21_aligned.h5ad)
plus the 4x4 placement translated by 25/50/100 um (AUC averaged over 16 directions). Same fixed spot set
(carcinoma vs lymphocyte) for all; each placement's per-spot kernel PanCK+ score is computed once, then
spots are resampled:
  iid    stratified by class (spots treated as independent; optimistic)
  block  300 um spatial blocks (keeps neighbouring spots together; honest about spatial correlation)

Usage: python scripts/Causer_et_al_2023/bootstrap_auc.py [n_boot]
"""

import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.color import rgb2hed
from skimage.morphology import dilation, disk
from skimage.registration._masked_phase_cross_correlation import cross_correlate_masked

sys.path.insert(0, str(Path(__file__).resolve().parent))
from alignment_scoring import (
    CARCINOMA,
    LYMPHOCYTE,
    ROOT,
    auc_rows,
    draw_blocks,
    kernel_panck,
    mar21_tissue,
    mar21_visium,
    pan_pos,
    score_alignment,
    spatial_blocks,
    spots_in_piece2,
)
from register_codex import (
    ANGLE,
    codex_image,
    codex_mask,
    codex_mask_points,
    load_codex,
    outline_shift,
    rot_flip,
    stretch,
    warp_codex,
)

N_BOOT = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
BLOCK_UM = 300

t = mar21_tissue()
u, (X0, Y0, X1, Y1) = t.um_per_hires, t.crop
rna = mar21_visium()
spots, in_p2 = spots_in_piece2(rna, t)
spots, lab = spots[in_p2], rna.obs["pathologist_annotation"].astype(str).to_numpy()[in_p2]
registered = ad.read_h5ad(ROOT / "data/aligned_files/codex_alignment/codex_S01_mar21_aligned.h5ad")
codex, img = load_codex(), codex_image()
assert (codex.obs_names == registered.obs_names).all()
pan = pan_pos(codex)
native = np.asarray(codex.obsm["spatial"], float)
s0 = outline_shift(t, codex_mask_points(img))


def rigid(angle, shift_hires):
    """CODEX cells rotated by `angle` and shifted, in slide um."""
    return rot_flip(native, angle, False) + np.asarray(shift_hires) * u


# Rigid NCC fit (main notebook cell 55): rotate about the CODEX tissue centre, then search shifts.
fixed = ndi.gaussian_filter(rgb2hed(t.he)[..., 0], 2)[Y0:Y1, X0:X1]
region = dilation(t.groups == t.piece2.label, disk(15))[Y0:Y1, X0:X1]
dapi, cmask = ndi.gaussian_filter(stretch(img[0]), 2), codex_mask(img).astype(float)
c_um = codex_mask_points(img).mean(axis=0)


def shift_for(angle):
    return s0 + (rot_flip(c_um[None], ANGLE, False)[0] - rot_flip(c_um[None], angle, False)[0]) / u


def best_shift_ncc(angle, max_px=60):
    s = shift_for(angle)
    warp = lambda im, order: warp_codex(im, s, u, [X0, Y0], fixed.shape, angle, order)
    mov, mmask = warp(dapi, 1), (warp(cmask, 0) > 0.5) & region
    C = cross_correlate_masked(fixed, mov, region, mmask, mode="full", overlap_ratio=0.3)
    c0 = np.array(fixed.shape) - 1  # zero shift in "full" mode
    W = C[c0[0] - max_px : c0[0] + max_px + 1, c0[1] - max_px : c0[1] + max_px + 1]
    i, j = np.unravel_index(np.argmax(W), W.shape)
    return W[i, j], s + [j - max_px, i - max_px]


ncc, ncc_shift, ncc_angle = max(
    ((*best_shift_ncc(a), a) for a in np.arange(198, 220.01, 0.5)), key=lambda r: r[0]
)
print(f"NCC rigid fit: {ncc_angle} deg, NCC {ncc:.3f}")

place = {
    "rigid 204": rigid(ANGLE, s0),
    f"rigid {ncc_angle:g} (NCC)": rigid(ncc_angle, ncc_shift),
    "B-spline 4x4": np.asarray(registered.obsm["spatial_mar21_um"], float),
}
NCC = f"rigid {ncc_angle:g} (NCC)"
for name, xy in place.items():
    print(f"{name:16s} AUC_fixed {score_alignment(xy, spots, lab, pan)[0]['AUC_fixed']:.3f}")

keep = np.isin(lab, [CARCINOMA, LYMPHOCYTE])
y, sp = (lab[keep] == CARCINOMA), spots[keep]
S = {k: kernel_panck(v, sp, pan) for k, v in place.items()}
th = np.arange(16) * np.pi / 8
for d in [25, 50, 100]:
    S[f"4x4 shifted {d} um"] = np.stack(
        [kernel_panck(place["B-spline 4x4"] + d * np.c_[np.cos(t), np.sin(t)], sp, pan) for t in th]
    )


def auc(score, idx):
    """Mann-Whitney AUC on resampled spots; score may be (n,) or (k, n) (mean over rows)."""
    return float(np.mean(auc_rows(np.atleast_2d(score), idx[y[idx]], idx[~y[idx]])))


rng = np.random.default_rng(0)
ci, li = np.flatnonzero(y), np.flatnonzero(~y)
blocks = spatial_blocks(sp, BLOCK_UM)


def draw(kind):
    if kind == "iid":
        return np.r_[rng.choice(ci, len(ci)), rng.choice(li, len(li))]
    return draw_blocks(blocks, rng, lambda i: y[i].any() and (~y[i]).any())


pairs = [
    ("B-spline 4x4", NCC),
    ("B-spline 4x4", "rigid 204"),
    (NCC, "rigid 204"),
    ("B-spline 4x4", "4x4 shifted 25 um"),
    ("B-spline 4x4", "4x4 shifted 50 um"),
    ("B-spline 4x4", "4x4 shifted 100 um"),
]
full = np.arange(len(y))
rows = []
for kind in ["iid", "block"]:
    idxs = [draw(kind) for _ in range(N_BOOT)]
    for a, b in pairs:
        d = np.array([auc(S[a], i) - auc(S[b], i) for i in idxs])
        lo, hi = np.percentile(d, [2.5, 97.5])
        rows.append(
            {
                "bootstrap": kind,
                "comparison": f"{a} - {b}",
                "diff": auc(S[a], full) - auc(S[b], full),
                "ci_lo": lo,
                "ci_hi": hi,
                "p_le_0": (1 + (d <= 0).sum()) / (1 + N_BOOT),
            }
        )

out = pd.DataFrame(rows)
print(
    f"\n{len(ci)} carcinoma, {len(li)} lymphocyte spots; {len(blocks)} blocks of {BLOCK_UM} um; {N_BOOT} draws"
)
print(out.round(3).to_string(index=False))
dst = ROOT / "data/aligned_files/causer2023_store/S01_MAR21_piece2_bootstrap_auc.csv"
out.to_csv(dst, index=False)
print("wrote", dst)
