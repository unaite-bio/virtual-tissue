import re

import numpy as np
import pytest

pytest.importorskip("tifffile")

from usbb.data.pseudospots import make_pseudospots
from usbb.data.schema import read_store, validate, write_store
from usbb.data.synthetic import synthetic_store


@pytest.fixture
def store(tmp_path):
    return synthetic_store(tmp_path / "synthetic_a")


def test_a_cell_joins_the_spot_circle_containing_its_centroid(store):
    make_pseudospots(store.tables, geometry="spots", diameter_um=55.0)
    spots, cells = store.tables["spot_rna"], store.tables["cell_protein"]
    distance = np.linalg.norm(cells.obsm["spatial"][:, None] - spots.obsm["spatial"][None], axis=2)
    nearest = spots.obs_names.to_numpy()[distance.argmin(axis=1)]
    expected = np.where(distance.min(axis=1) <= 27.5, nearest, "")
    assert list(cells.obs["pseudospot_id"]) == list(expected)


def test_pseudospot_values_are_the_mean_of_member_cells(store):
    make_pseudospots(store.tables)
    cells, pooled = store.tables["cell_protein"], store.tables["pseudospot_protein"]
    members = (cells.obs["pseudospot_id"] == pooled.obs_names[0]).to_numpy()
    np.testing.assert_allclose(pooled.X[0], cells.X[members].mean(axis=0), rtol=1e-6)
    assert pooled.obs["n_cells"].iloc[0] == members.sum()


def test_store_with_pseudospots_is_valid_and_reads_back(store):
    make_pseudospots(store.tables, geometry="hex")
    validate(store)
    write_store(store.folder, store.info, store.tables)
    assert "pseudospot_protein" in read_store(store.folder).tables


def test_hex_lattice_ids_and_parameters_are_recorded(store):
    make_pseudospots(store.tables, geometry="hex", diameter_um=80.0, spacing_um=120.0)
    pooled = store.tables["pseudospot_protein"]
    assert all(re.fullmatch(r"r\d{4}c\d{4}", i) for i in pooled.obs_names)
    assert pooled.uns["pseudospots"]["spacing_um"] == 120.0
    assert pooled.uns["pseudospots"]["diameter_um"] == 80.0


def test_same_store_gives_the_same_pseudospots(tmp_path):
    first, second = synthetic_store(tmp_path / "a"), synthetic_store(tmp_path / "b")
    make_pseudospots(first.tables, geometry="hex")
    make_pseudospots(second.tables, geometry="hex")
    a, b = first.tables["pseudospot_protein"], second.tables["pseudospot_protein"]
    assert a.obs.equals(b.obs)
    np.testing.assert_array_equal(a.X, b.X)


def test_counts_are_not_averaged(store):
    store.tables["cell_protein"].uns["value_scale"] = "raw_counts"
    with pytest.raises(ValueError, match="raw_counts"):
        make_pseudospots(store.tables)
