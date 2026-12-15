"""Landmark TRE (µm) for CODEX → H&E placements, from any method's warped-cell CSV.

    python scripts/Causer_et_al_2023/method_selection/landmark_tre.py --work outputs/valis_mar21 \\
        --placement "ANTs=warped_cells_ants_dapi_SyN_mattes_fs6.csv" \\
        --placement "VALIS=warped_cells_init204.csv:x_nonrigid,y_nonrigid"

Each method's displacement is interpolated from its cells (rows match cells_init204_px.csv) at
the DAPI landmarks. Headerless files are read as x, y. The 204° start is always reported.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import LinearNDInterpolator

UM_PER_PX = 3.27795141


def load(work, spec):
    path, _, cols = spec.partition(":")
    p = work / path
    first = p.read_text().split("\n", 1)[0]
    try:  # headerless numeric file?
        [float(v) for v in first.split(",")]
        has_header = False
    except ValueError:
        has_header = True
    if has_header:
        df = pd.read_csv(p)
        cols = cols.split(",") if cols else ["x", "y"]
        return df[cols].to_numpy(float)
    return np.loadtxt(p, delimiter=",")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--landmarks", default="landmarks.csv")
    ap.add_argument("--cells", default="cells_init204_px.csv")
    ap.add_argument("--placement", action="append", default=[], help="name=file[:xcol,ycol]")
    args = ap.parse_args()

    lm = pd.read_csv(args.work / args.landmarks)
    he_pts = lm[["x_he", "y_he"]].to_numpy()
    dapi_pts = lm[["x_dapi", "y_dapi"]].to_numpy()
    start = pd.read_csv(args.work / args.cells)[["x", "y"]].to_numpy(float)

    rows = {"start (204° outline, no warp)": np.linalg.norm(dapi_pts - he_pts, axis=1)}
    for spec in args.placement:
        name, _, rest = spec.partition("=")
        end = load(args.work, rest)
        if len(end) != len(start):
            raise ValueError(f"{name}: {len(end)} cells, start has {len(start)}")
        f = LinearNDInterpolator(start, end - start)
        moved = dapi_pts + f(dapi_pts)
        rows[name] = np.linalg.norm(moved - he_pts, axis=1)  # NaN outside the cells' hull

    out = pd.DataFrame(
        {
            k: {
                "median TRE (µm)": np.nanmedian(v) * UM_PER_PX,
                "mean TRE (µm)": np.nanmean(v) * UM_PER_PX,
                "90th pct (µm)": np.nanpercentile(v, 90) * UM_PER_PX,
                "n landmarks": int(np.isfinite(v).sum()),
            }
            for k, v in rows.items()
        }
    ).T
    print(out.round(1).to_string())
    per = pd.DataFrame({k: v * UM_PER_PX for k, v in rows.items()})
    per.index = per.index + 1
    per.round(1).to_csv(args.work / "landmark_tre_per_point.csv", index_label="landmark")


if __name__ == "__main__":
    main()
