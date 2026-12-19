"""Data processor: stores, a method card and a split become train and test input bundles."""

from __future__ import annotations

import shutil
import uuid
from pathlib import Path

import anndata as ad
import numpy as np
import tifffile
from PIL import Image

from usbb.data.schema import read_store
from usbb.io import write_h5ad
from usbb.run import folder_hash as bundle_key  # the run key hashes bundles the same way
from usbb.run import publish

UPSAMPLING_TOLERANCE = 0.05


def prepare(store_paths, card, unit_type: str, split, out_root):
    """Write the input bundles of `card` and return (train_dir or None, test_dir).

    `split` is None (every unit is a test unit) or {"by": <obs column>, "test": [values]}.
    """
    if unit_type not in card.units:
        raise ValueError(
            f"{card.method_id} does not take {unit_type} units (card units: {card.units})"
        )
    stores = [read_store(path) for path in store_paths]
    datasets = {store.info["dataset_key"] for store in stores}
    if len(datasets) != 1:
        raise ValueError(f"stores come from several datasets: {sorted(datasets)}")
    files = {}
    for name, spec in card.inputs.items():
        if spec["kind"] == "embedding":  # upstream outputs are copied in by the launcher
            continue
        parts = [_modality_file(store, unit_type, name, spec) for store in stores]
        if any(not part.var_names.equals(parts[0].var_names) for part in parts):
            raise ValueError(f"stores have different {name} features")
        files[name] = ad.concat(parts, merge="same", uns_merge="same")
    if not files:
        raise ValueError(f"{card.method_id} has no matrix or image input to prepare")
    if split is None:
        return None, publish_bundle(files, out_root)
    obs = next(iter(files.values())).obs
    if split["by"] not in obs:
        raise ValueError(
            f"split by {split['by']!r} is not an obs column, the columns are {list(obs)}"
        )
    unmatched = sorted(set(split["test"]) - set(obs[split["by"]]))
    if unmatched:
        raise ValueError(f"split test values {unmatched} match no unit in {split['by']}")
    test = obs[split["by"]].isin(split["test"]).to_numpy()
    if test.all() or not test.any():
        raise ValueError(f"split {split} leaves no {'train' if test.all() else 'test'} units")
    train_dir = publish_bundle(
        {name: adata[~test].copy() for name, adata in files.items()}, out_root
    )
    test_dir = publish_bundle({name: adata[test].copy() for name, adata in files.items()}, out_root)
    return train_dir, test_dir


def cut_patches(pixels, he, xy_um, um_per_px: float, size_px: int) -> np.ndarray:
    """uint8 patches (n, s, s, c) of side `size_px` at `um_per_px` centred on `xy_um`; 0 outside.

    `pixels` is the (y, x, c) image and `he` its store.yaml entry (µm per pixel and offset).
    """
    source_um = he["um_per_px"]
    if source_um > um_per_px * (1 + UPSAMPLING_TOLERANCE):
        raise ValueError(
            f"the image is {source_um:.3f} µm/px, coarser than the {um_per_px} µm/px patches;"
            " upsampling is refused"
        )
    height, width, channels = pixels.shape
    half = size_px * um_per_px / source_um / 2
    patches = np.zeros((len(xy_um), size_px, size_px, channels), np.uint8)
    for i, (x, y) in enumerate((np.asarray(xy_um) - he["offset_um"]) / source_um):
        x0, y0 = int(np.floor(x - half)), int(np.floor(y - half))
        x1, y1 = int(np.ceil(x + half)), int(np.ceil(y + half))
        crop = np.zeros((y1 - y0, x1 - x0, channels), np.uint8)
        ys, xs = slice(max(y0, 0), min(y1, height)), slice(max(x0, 0), min(x1, width))
        if ys.start < ys.stop and xs.start < xs.stop:
            crop[ys.start - y0 : ys.stop - y0, xs.start - x0 : xs.stop - x0] = pixels[ys, xs]
        box = (x - half - x0, y - half - y0, x + half - x0, y + half - y0)
        resized = Image.fromarray(crop).resize(
            (size_px, size_px), Image.Resampling.BILINEAR, box=box
        )
        patches[i] = np.asarray(resized)
    return patches


def _units(store, unit_type: str):
    """Ids, obs and µm centres of the units in every `<unit_type>_*` table, sorted by id.

    Every *_id obs column is kept, so a split can use any of them.
    """
    store_id = store.info["store_id"]
    tables = [t for key, t in sorted(store.tables.items()) if key.split("_")[0] == unit_type]
    if not tables:
        raise ValueError(f"store {store_id} has no {unit_type} tables")
    ids = sorted(set.intersection(*(set(t.obs_names) for t in tables)))
    rows = tables[0].obs_names.get_indexer(ids)
    obs = tables[0].obs.iloc[rows][[c for c in tables[0].obs if c.endswith("_id")]]
    obs.insert(0, "store_id", store_id)
    obs.index = [f"{store_id}:{i}" for i in ids]
    return ids, obs, tables[0].obsm["spatial"][rows]


def _modality_file(store, unit_type: str, name: str, spec) -> ad.AnnData:
    ids, obs, spatial = _units(store, unit_type)
    uns = {"dataset_id": store.info["dataset_key"], "modality": name, "unit_type": unit_type}
    if spec["kind"] == "image":
        he = store.info.get(name)
        if he is None:
            raise ValueError(f"store {store.info['store_id']} has no {name} image")
        pixels = tifffile.imread(store.folder / he["file"])
        patches = cut_patches(pixels, he, spatial, spec["um_per_px"], spec["patch_px"])
        uns.update(value_scale="raw", normalization_id="raw")
        uns["patch"] = {"um_per_px": float(spec["um_per_px"]), "size_px": int(spec["patch_px"])}
        return ad.AnnData(obs=obs, obsm={"spatial": spatial, "patches": patches}, uns=uns)
    source = store.tables[f"{unit_type}_{name}"]
    value_scale = source.uns["value_scale"]
    if value_scale != spec["value_scale"]:
        raise ValueError(f"{name} holds {value_scale} but the card asks for {spec['value_scale']}")
    layer = "counts" if value_scale == "raw_counts" else "intensity"
    rows = source.obs_names.get_indexer(ids)
    uns.update(value_scale=value_scale, normalization_id=value_scale)
    layers = {layer: source.X[rows]}
    return ad.AnnData(
        obs=obs, var=source.var.copy(), layers=layers, obsm={"spatial": spatial}, uns=uns
    )


def publish_bundle(files: dict, out_root) -> Path:
    """Publish `<out_root>/bundles/<bundle_key[:16]>/` with one `<name>.h5ad` per entry; return it.

    An entry is an AnnData to write or the path of an h5ad to copy. The files go to a staging
    folder with a random name first, so jobs building the same bundle never share a folder.
    """
    bundles = Path(out_root) / "bundles"
    staging = bundles / f"tmp-{uuid.uuid4().hex}"
    staging.mkdir(parents=True)
    for name, entry in files.items():
        if isinstance(entry, ad.AnnData):
            write_h5ad(entry, staging / f"{name}.h5ad")
        else:
            shutil.copyfile(entry, staging / f"{name}.h5ad")
    final = bundles / bundle_key(staging)[:16]
    publish(staging, final)
    return final
