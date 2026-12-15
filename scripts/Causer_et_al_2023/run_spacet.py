#!/usr/bin/env python
"""Export the store's Visium spots for SpaCET and run scripts/Causer_et_al_2023/run_spacet.R.

Spec: configs/causer2023_concordance_spec.yaml (deconvolution.primary). Uses spot_rna.h5ad raw counts for
all spots in the store; reads no labels and no CODEX data. Coordinates mirror Space Ranger's columns
(SpaCET uses them only for plotting and interface functions, not for deconvolution).

Usage: python scripts/Causer_et_al_2023/run_spacet.py [spec.yaml]
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.io
import yaml

ROOT = Path(__file__).resolve().parents[2]
SPEC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs/causer2023_concordance_spec.yaml"
spec = yaml.safe_load(SPEC.read_text())
STORE = ROOT / spec["store"]
OUT = STORE.parent / STORE.name
SF = json.loads(
    (ROOT / "data/Causer_et_al_2023/Visium_S01_MAR21/spatial/scalefactors_json.json").read_text()
)
RSCRIPT = Path(sys.executable).parent / "Rscript"

rna = ad.read_h5ad(STORE / "spot_rna.h5ad")
X = rna.X.tocsc().T.astype(np.int64)  # genes x spots, raw counts
assert np.allclose(X.data, np.round(X.data)), "spot_rna.X is not raw integer counts"
o = rna.obs
coords = pd.DataFrame(
    {
        "barcode": rna.obs_names,
        "in_tissue": 1,
        "array_row": o["array_row"].to_numpy(),
        "array_col": o["array_col"].to_numpy(),
        "pxl_row_in_fullres": o["pxl_row_in_fullres"].to_numpy(),
        "pxl_col_in_fullres": o["pxl_col_in_fullres"].to_numpy(),
        "pixel_row": np.round(
            o["pxl_row_in_fullres"].to_numpy() * SF["tissue_hires_scalef"]
        ).astype(int),
        "pixel_col": np.round(
            o["pxl_col_in_fullres"].to_numpy() * SF["tissue_hires_scalef"]
        ).astype(int),
        "coordinate_x_um": rna.obsm["spatial"][:, 0],
        "coordinate_y_um": rna.obsm["spatial"][:, 1],
    },
    index=rna.obs_names,
)

with tempfile.TemporaryDirectory() as work:
    w = Path(work)
    scipy.io.mmwrite(w / "counts.mtx", X)
    (w / "genes.txt").write_text("\n".join(rna.var_names) + "\n")
    (w / "barcodes.txt").write_text("\n".join(rna.obs_names) + "\n")
    coords.to_csv(w / "spots.csv")
    print(f"exported {X.shape[0]} genes x {X.shape[1]} spots; running SpaCET", flush=True)
    subprocess.run(
        [str(RSCRIPT), str(ROOT / "scripts/Causer_et_al_2023/run_spacet.R"), str(w), str(OUT)],
        check=True,
    )
print("wrote", f"{OUT}_spacet_props.csv")
