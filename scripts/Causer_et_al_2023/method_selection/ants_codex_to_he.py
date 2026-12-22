"""CODEX → H&E with ANTs (affine + SyN); warps cell centroids. Units: he.png px.

Own env:
    conda create -n ants -c conda-forge python=3.11 pip
    conda run -n ants pip install antspyx==0.6.3 scikit-image tifffile pandas scipy

Inputs in --work (from the comparison notebook): he.png, dapi_init204.tif, cells_init204_px.csv,
optional fixed_mask.png. Fixed = haematoxylin; moving = DAPI or cell-density raster (--source).

Outputs: warped_cells_ants_<tag>.csv, ants_<tag>.json, ants_<tag>_warped.tif
"""

import os

# Single thread for reproducibility
os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"

import argparse
import json
from pathlib import Path

import ants
import numpy as np
import pandas as pd
import tifffile
from PIL import Image
from scipy import ndimage as ndi
from skimage.color import rgb2hed


def norm01(a, mask):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a[mask], [0.5, 99.5])
    return np.clip((a - lo) / (hi - lo + 1e-9), 0, 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--source", choices=["dapi", "density"], default="dapi")
    ap.add_argument(
        "--density-sigma", type=float, default=1.5, help="density raster blur, he.png px"
    )
    ap.add_argument(
        "--transform",
        default="SyN",
        help="ANTs type_of_transform: SyN (affine + SyN), SyNOnly, Affine, ElasticSyN, ...",
    )
    ap.add_argument("--metric", choices=["mattes", "CC", "meansquares"], default="mattes")
    ap.add_argument(
        "--flow-sigma", type=float, default=6.0, help="update-field smoothing, px (more = stiffer)"
    )
    ap.add_argument(
        "--total-sigma", type=float, default=0.0, help="total-field smoothing, px (more = stiffer)"
    )
    ap.add_argument("--grad-step", type=float, default=0.2)
    ap.add_argument(
        "--reg-iterations", default="100,70,40", help="SyN iterations per level (coarse→fine)"
    )
    ap.add_argument("--moving", default="dapi_init204.tif")
    ap.add_argument("--cells", default="cells_init204_px.csv")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    # Fixed seed; without it reruns differ by up to 60 µm per cell
    ants.config.set_ants_deterministic(True, seed_value=1)

    work = args.work.resolve()
    he = np.asarray(Image.open(work / "he.png"))[..., :3]
    if (work / "fixed_mask.png").exists():
        mask = np.asarray(Image.open(work / "fixed_mask.png")) > 0
    else:  # piece 2 = not blanked white
        mask = ndi.binary_opening(~np.all(he == 255, axis=2), iterations=2)
    cells = pd.read_csv(work / args.cells)[["x", "y"]].to_numpy(float)

    hem = ndi.gaussian_filter(rgb2hed(he)[..., 0], 1)
    fixed = norm01(hem, mask)
    fixed[~mask] = 0

    if args.source == "dapi":
        mov = tifffile.imread(work / args.moving).astype(np.float32)
    else:
        r = np.clip(np.round(cells[:, 1]).astype(int), 0, he.shape[0] - 1)
        c = np.clip(np.round(cells[:, 0]).astype(int), 0, he.shape[1] - 1)
        mov = np.zeros(he.shape[:2], np.float32)
        np.add.at(mov, (r, c), 1)
        mov = ndi.gaussian_filter(mov, args.density_sigma)
    moving = norm01(mov, mov > 0)

    F, M = ants.from_numpy(fixed), ants.from_numpy(moving)
    Fmask = ants.from_numpy(mask.astype(np.float32))
    reg = ants.registration(
        F,
        M,
        type_of_transform=args.transform,
        mask=Fmask,
        # CC affine with all pixels takes >40 min; use MI there
        aff_metric="mattes" if args.metric == "CC" else args.metric,
        syn_metric=args.metric,
        grad_step=args.grad_step,
        flow_sigma=args.flow_sigma,
        total_sigma=args.total_sigma,
        reg_iterations=tuple(int(x) for x in args.reg_iterations.split(",")),
        aff_random_sampling_rate=1.0,  # all pixels, for reproducibility
    )

    # Moving → fixed points use invtransforms; ANTs x = numpy row
    inv = reg["invtransforms"]
    which = [t.endswith(".mat") for t in inv]  # invert affines only
    pts = pd.DataFrame({"x": cells[:, 1], "y": cells[:, 0]})
    w = ants.apply_transforms_to_points(2, pts, inv, whichtoinvert=which).to_numpy()
    warped_xy = w[:, ::-1]

    # Folding: Jacobian of the deformable part
    jmin, jfold = float("nan"), float("nan")
    warp_files = [t for t in reg["fwdtransforms"] if t.endswith("Warp.nii.gz")]
    if warp_files:
        jac = ants.create_jacobian_determinant_image(F, warp_files[0]).numpy()[mask]
        jmin, jfold = float(jac.min()), float((jac <= 0).mean())

    um_per_px = 3.27795141  # he.png px
    tag = f"{args.source}_{args.transform}_{args.metric}_fs{args.flow_sigma:g}{args.tag}"
    pd.DataFrame(warped_xy, columns=["x", "y"]).to_csv(
        work / f"warped_cells_ants_{tag}.csv", index=False
    )
    tifffile.imwrite(work / f"ants_{tag}_warped.tif", reg["warpedmovout"].numpy())
    info = {
        "settings": vars(args) | {"work": str(work), "antspyx": ants.__version__},
        "median_cell_move_um": float(np.median(np.linalg.norm(warped_xy - cells, axis=1)))
        * um_per_px,
        "min_jacobian": jmin,
        "frac_folded": jfold,
        "fwdtransforms": [Path(t).name for t in reg["fwdtransforms"]],
    }
    (work / f"ants_{tag}.json").write_text(json.dumps(info, indent=2))
    print(json.dumps({k: v for k, v in info.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    main()
