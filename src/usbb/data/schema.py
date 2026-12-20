"""Store schema v1: a folder of h5ad tables with a store.yaml and an H&E TIFF, and its validator."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import anndata
import numpy as np
import tifffile
import yaml
from anndata import AnnData
from scipy import sparse
from scipy.spatial import cKDTree

from usbb.card import UNIT_TYPES, VALUE_SCALES

SCHEMA_VERSION = 1
SPOT_RADIUS_UM = 27.5  # also how far a unit centre may lie outside the H&E image
SPOT_PITCH_UM = 100.0  # Visium spot spacing; catches pixel coordinates on a coarse H&E image
INFO_KEYS = (
    "schema_version",
    "dataset_key",
    "store_id",
    "sections",
    "tissue",
    "fixation",
    "licence",
    "release_date",
    "pairing",
    "registration",
    "provenance",
)
OBS_COLUMNS = ("section_id", "sample_id", "patient_id")
PROTEIN_VAR_COLUMNS = ("protein_name", "is_control", "mapping_source")
PAIRINGS = ["adjacent_section", "same_section"]
REGISTRATION_KEYS = ("moving", "reference", "kind", "baked", "method", "software", "qc")
REGISTRATION_KINDS = ["affine", "identity", "nonrigid"]
UM_PER_PX_RANGE = (0.05, 20.0)


class SchemaError(ValueError):
    """A store breaks schema v1; the message lists every violation."""


@dataclass
class Store:
    """A store in memory: its folder, the content of its store.yaml and its tables by file name."""

    folder: Path
    info: dict
    tables: dict


def table(name, ids, obs, var, values, spatial, value_scale) -> AnnData:
    """Table `<unit>_<modality>`: raw values in X, unit ids as obs_names, µm centres in obsm."""
    return AnnData(
        X=values,
        obs=obs.set_axis([str(i) for i in ids]),
        var=var,
        obsm={"spatial": np.asarray(spatial, float)},
        uns={"modality": name.split("_", 1)[1], "value_scale": value_scale},
    )


def write_store(folder, info, tables, he_pixels=None) -> None:
    """Write store.yaml and one h5ad per table; with `he_pixels` (y, x, 3 uint8) also he.tif."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "store.yaml").write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")
    for name, adata in tables.items():
        adata.write_h5ad(folder / f"{name}.h5ad")
    if he_pixels is not None:
        tifffile.imwrite(folder / "he.tif", he_pixels, photometric="rgb")


def read_store(folder) -> Store:
    """Read a store folder and validate it; raise one SchemaError listing every violation."""
    folder = Path(folder)
    try:
        info = yaml.safe_load((folder / "store.yaml").read_text(encoding="utf-8"))
        tables = {path.stem: anndata.read_h5ad(path) for path in sorted(folder.glob("*.h5ad"))}
    except Exception as error:  # a producer's file can break in any way; report it, do not crash
        raise SchemaError(f"{folder} cannot be read: {error}") from error
    store = Store(folder, info, tables)
    validate(store)
    return store


def validate(store: Store) -> None:
    """Raise one SchemaError listing every way `store` breaks schema v1."""
    info = store.info
    if not isinstance(info, dict):
        raise SchemaError("store breaks usbb schema v1:\n- store.yaml must be a mapping")
    problems, extent = [], None
    if "he" in info:
        problems, extent = _he_problems(store.folder, info["he"])
    problems += _info_problems(info, store.tables)
    for name, adata in store.tables.items():
        problems += [f"table {name}: {p}" for p in _table_problems(store, name, adata, extent)]
    if problems:
        raise SchemaError("store breaks usbb schema v1:\n- " + "\n- ".join(problems))


def _he_problems(folder, he):
    """Problems of the `he` entry and its file, and the image extent ((x0, x1), (y0, y1)) in µm."""
    if not isinstance(he, dict) or set(he) != {"file", "um_per_px", "offset_um"}:
        return ["he must be {file, um_per_px, offset_um}"], None
    um, offset = he["um_per_px"], he["offset_um"]
    problems = []
    if not (isinstance(um, (int, float)) and UM_PER_PX_RANGE[0] <= um <= UM_PER_PX_RANGE[1]):
        problems.append(f"he um_per_px must be a number in {UM_PER_PX_RANGE}")
    numbers = isinstance(offset, list) and all(isinstance(v, (int, float)) for v in offset)
    if not (numbers and len(offset) == 2):
        problems.append("he offset_um must be [x, y] in µm")
    try:
        with tifffile.TiffFile(folder / str(he["file"])) as tif:
            series = tif.series[0]
            shape, dtype, axes = series.shape, series.dtype, series.axes
    except (OSError, tifffile.TiffFileError) as error:
        return problems + [f"he file {he['file']} cannot be read: {error}"], None
    if axes != "YXS" or shape[2] != 3 or dtype != np.uint8:
        problems.append("he file must be interleaved uint8 RGB (axes YXS, 3 samples)")
    if problems:
        return problems, None
    return [], ((offset[0], offset[0] + shape[1] * um), (offset[1], offset[1] + shape[0] * um))


def _info_problems(info, tables) -> list:
    problems = [f"store.yaml lacks {key}" for key in INFO_KEYS if key not in info]
    if info.get("schema_version", SCHEMA_VERSION) != SCHEMA_VERSION:
        problems.append(f"schema_version is {info['schema_version']!r}, not {SCHEMA_VERSION}")
    sections = info.get("sections", [""])
    if not (isinstance(sections, list) and sections and all(isinstance(s, str) for s in sections)):
        problems.append("sections must be a non-empty list of section ids")
    pairing = info.get("pairing", {})
    if not isinstance(pairing, dict):
        problems.append("pairing must map each modality to {kind, source}")
        pairing = {}
    modalities = {name.partition("_")[2] for name in tables} | ({"he"} if "he" in info else set())
    for modality in sorted(modalities - {""}):
        entry = pairing.get(modality)
        if not (isinstance(entry, dict) and entry.get("kind") in PAIRINGS and entry.get("source")):
            problems.append(f"pairing[{modality!r}] needs kind (one of {PAIRINGS}) and source")
    registration = info.get("registration", [])
    if not isinstance(registration, list):
        return problems + ["registration must be a list"]
    files = sorted(tables) + (["he"] if "he" in info else [])
    for i, entry in enumerate(registration):
        where = f"registration[{i}]"
        if not isinstance(entry, dict):
            problems.append(f"{where} must be a mapping")
            continue
        missing = [key for key in REGISTRATION_KEYS if key not in entry]
        if missing:
            problems.append(f"{where} lacks {', '.join(missing)}")
            continue
        if entry["kind"] not in REGISTRATION_KINDS:
            problems.append(f"{where} kind {entry['kind']!r} is not in {REGISTRATION_KINDS}")
        if entry["kind"] == "nonrigid" and entry["baked"] is not True:
            problems.append(f"{where} is non-rigid and must be baked into the moving element")
        problems += [
            f"{where} {role} {entry[role]!r} is not a table or the image"
            for role in ("moving", "reference")
            if entry[role] not in files
        ]
        qc = entry["qc"] if isinstance(entry["qc"], dict) else {}
        missing_qc = qc.get("status") == "missing" and qc.get("reason")
        if not isinstance(qc.get("residual_um"), (int, float)) and not missing_qc:
            problems.append(f"{where} qc needs residual_um or {{status: missing, reason}}")
    return problems


def _table_problems(store, name, adata, extent) -> list:
    unit, _, modality = name.partition("_")
    if unit not in UNIT_TYPES or not modality:
        return [f"name is not <unit>_<modality> with unit in {list(UNIT_TYPES)}"]
    problems = []
    if adata.uns.get("modality") != modality:
        problems.append(f'uns["modality"] must be {modality!r}')
    value_scale = adata.uns.get("value_scale")
    if value_scale not in VALUE_SCALES:
        problems.append(f'uns["value_scale"] {value_scale!r} is not in {list(VALUE_SCALES)}')
    problems += _value_problems(adata.X, value_scale)
    if not adata.obs_names.is_unique:
        problems.append("obs_names (the unit ids) are not unique")
    problems += [f"obs lacks {c}" for c in OBS_COLUMNS if c not in adata.obs]
    sections = store.info.get("sections")
    known = set(sections) if isinstance(sections, list) else set()
    unknown = set(adata.obs.get("section_id", [])) - known
    if unknown:
        problems.append(f"obs section_id values {sorted(unknown)} are not in store.yaml sections")
    var_columns = ("gene_symbol",) + (PROTEIN_VAR_COLUMNS if modality == "protein" else ())
    problems += [f"var lacks {c}" for c in var_columns if c not in adata.var]
    if "is_control" in adata.var and adata.var["is_control"].dtype != bool:
        problems.append("var is_control must be boolean")
    if "pseudospot_id" in adata.obs:
        pooled = store.tables.get("pseudospot_protein")
        known = set() if pooled is None else set(pooled.obs_names)
        missing = set(adata.obs["pseudospot_id"]) - known - {""}
        if missing:
            problems.append(f"{len(missing)} pseudospot_id values are not in pseudospot_protein")
    spatial = np.asarray(adata.obsm.get("spatial", np.empty((0, 0))), float)
    if spatial.shape != (adata.n_obs, 2) or not np.isfinite(spatial).all():
        return problems + ['obsm["spatial"] must be finite (n, 2) µm coordinates']
    for axis, column in (("x", 0), ("y", 1)) if extent else ():
        low, high = extent[column]
        if (
            (spatial[:, column] < low - SPOT_RADIUS_UM)
            | (spatial[:, column] > high + SPOT_RADIUS_UM)
        ).any():
            problems.append(f'obsm["spatial"] {axis} lies outside the H&E image')
    if unit == "spot" and adata.n_obs > 1:
        pitch = np.median(cKDTree(spatial).query(spatial, k=2)[0][:, 1])
        if not SPOT_PITCH_UM / 2 <= pitch <= SPOT_PITCH_UM * 2:
            problems.append(
                f'obsm["spatial"] spot spacing is {pitch:.0f} µm, not near {SPOT_PITCH_UM:.0f}; '
                "are the coordinates in µm?"
            )
    return problems


def _value_problems(values, value_scale) -> list:
    if values is None:
        return ["X is empty; the raw values go in X"]
    values = values.data if sparse.issparse(values) else np.asarray(values)
    if not np.isfinite(values).all():
        return ["X has non-finite values"]
    if value_scale == "raw_counts" and ((values < 0).any() or (values != np.round(values)).any()):
        return ["X must hold whole non-negative counts when value_scale is raw_counts"]
    return []
