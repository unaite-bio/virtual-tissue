import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from usbb.cli import main
from usbb.data.schema import SchemaError, read_store, validate, write_store
from usbb.data.synthetic import synthetic_store


@pytest.fixture
def store(tmp_path):
    return synthetic_store(tmp_path / "synthetic_a")


def test_store_reads_back_valid_after_writing(store):
    again = read_store(store.folder)
    assert again.info == store.info and sorted(again.tables) == sorted(store.tables)


def test_one_error_lists_every_violation(store):
    del store.info["licence"]
    store.tables["spot_rna"].X.data[0] = -1
    store.tables["spot_protein"].obsm["spatial"][:, 0] = 1e6
    with pytest.raises(SchemaError) as error:
        validate(store)
    assert all(word in str(error.value) for word in ("licence", "non-negative", "outside"))


def test_unbaked_nonrigid_registration_is_refused(store):
    store.info["registration"][0].update(kind="nonrigid", baked=False)
    with pytest.raises(SchemaError, match="non-rigid"):
        validate(store)


def test_every_modality_needs_a_pairing(store):
    del store.info["pairing"]["protein"]
    with pytest.raises(SchemaError, match="pairing\\['protein'\\]"):
        validate(store)


def test_pseudospot_ids_must_exist(store):
    store.tables["cell_protein"].obs["pseudospot_id"] = "nowhere"
    with pytest.raises(SchemaError, match="pseudospot_id"):
        validate(store)


@pytest.mark.parametrize(
    "key, value, message",
    [
        ("pairing", ["he", "rna"], "pairing must map"),
        ("pairing", {"he": ["same_section"]}, r"pairing\['he'\]"),
        ("registration", {"moving": "cell_protein"}, "registration must be a list"),
        ("registration", ["cell_protein"], r"registration\[0\] must be a mapping"),
        ("sections", "synthetic_a_s1", "sections must be"),
        ("he", "he.tif", "he must be"),
        ("he", {"file": "he.tif", "um_per_px": "1", "offset_um": [0.0]}, "he um_per_px"),
    ],
)
def test_values_of_the_wrong_shape_are_violations_not_crashes(store, key, value, message):
    store.info[key] = value
    with pytest.raises(SchemaError, match=message):
        validate(store)


def test_pixel_coordinates_on_a_coarse_image_fail_the_spot_spacing(store):
    store.tables["spot_rna"].obsm["spatial"] /= 3.28  # pixels of a 3.28 µm/px image stay inside it
    with pytest.raises(SchemaError, match="spot spacing is 30 µm"):
        validate(store)


def test_validate_command_prints_the_violations_without_a_traceback(store):
    del store.info["licence"]
    write_store(store.folder, store.info, store.tables)
    with pytest.raises(SystemExit) as stop:
        main(["validate", str(store.folder)])
    assert "store.yaml lacks licence" in str(stop.value)


def test_registration_qc_must_be_a_mapping(store):
    store.info["registration"][0]["qc"] = [0.0]
    with pytest.raises(SchemaError, match="qc needs"):
        validate(store)


def test_table_with_a_list_where_a_value_is_expected_is_a_violation(store):
    store.tables["spot_rna"].uns["value_scale"] = ["raw_counts"]
    with pytest.raises(SchemaError, match="value_scale"):
        validate(store)


def test_unreadable_table_is_a_schema_error(store):
    (store.folder / "cell_protein.h5ad").write_bytes(b"not an h5ad file")
    with pytest.raises(SchemaError, match="cannot be read"):
        read_store(store.folder)


def test_he_must_be_interleaved_uint8_rgb(store):
    tifffile.imwrite(store.folder / "he.tif", np.zeros((8, 8, 4), np.uint8), photometric="rgb")
    with pytest.raises(SchemaError, match="uint8 RGB"):
        read_store(store.folder)
