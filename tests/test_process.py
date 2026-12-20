from types import SimpleNamespace

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")

from usbb.data.process import bundle_key, cut_patches, prepare, publish_bundle
from usbb.data.schema import write_store
from usbb.data.synthetic import synthetic_store
from usbb.io import check_file, read_input

RNA = {"kind": "matrix", "value_scale": "raw_counts"}
HE = {"kind": "image", "um_per_px": 1.0, "patch_px": 32}


def card(**inputs):
    """Stand-in for usbb.card.MethodCard: only the attributes prepare reads."""
    return SimpleNamespace(method_id="stand_in", units=["spot", "cell"], inputs=inputs)


def checked(bundle):
    """Check each bundle file against api/file_input.yaml, then read it as the method step does."""
    for path in sorted(bundle.glob("*.h5ad")):
        check_file(path, "input")
    return read_input(bundle)


def first_patch(bundle):
    return next(checked(bundle).patches("he", 1))[1][0]


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    return synthetic_store(tmp_path_factory.mktemp("stores") / "synthetic_a").folder


def test_split_by_patient_separates_train_and_test(store, tmp_path):
    split = {"by": "patient_id", "test": ["synthetic_a_p2"]}
    train, test = prepare([store], card(rna=RNA), "spot", split, tmp_path)
    assert set(checked(test).obs["patient_id"]) == {"synthetic_a_p2"}
    assert set(checked(train).obs["patient_id"]) == {"synthetic_a_p1"}


def test_files_of_a_bundle_share_unit_ids(store, tmp_path):
    train, test = prepare([store], card(rna=RNA, he=HE), "spot", None, tmp_path)
    inp = checked(test)
    assert train is None and sorted(inp.modalities) == ["he", "rna"]
    assert inp.unit_ids[0] == "synthetic_a:spot00" and len(inp.unit_ids) == 36
    assert inp.matrix("rna").shape == (36, 20)


def test_cell_units_carry_raw_intensities(store, tmp_path):
    protein = {"kind": "matrix", "value_scale": "raw_intensity"}
    _, test = prepare([store], card(protein=protein), "cell", None, tmp_path)
    adata = checked(test).modalities["protein"]
    assert adata.layers["intensity"].shape == (150, 5)
    assert adata.uns["normalization_id"] == "raw_intensity"


def test_patch_is_the_image_centred_on_the_unit(store, tmp_path):
    _, test = prepare([store], card(he=HE), "spot", None, tmp_path)
    image = tifffile.imread(store / "he.tif")  # spot00 is at (40, 40) µm, 1 µm per pixel
    np.testing.assert_array_equal(first_patch(test), image[24:56, 24:56])
    assert checked(test).modalities["he"].uns["patch"] == {"um_per_px": 1.0, "size_px": 32}


def test_patch_is_zero_outside_the_image(store, tmp_path):
    _, test = prepare([store], card(he=dict(HE, patch_px=128)), "spot", None, tmp_path)
    patch = first_patch(test)  # 64 px half-width around (40, 40): 24 px fall outside
    assert patch[:24].max() == 0 and patch[:, :24].max() == 0 and patch[24:, 24:].max() > 0


def test_patch_finds_the_unit_on_an_offset_slide_finer_than_the_patches():
    he = {"um_per_px": 0.5, "offset_um": [100.0, 40.0]}  # the slide starts at x 100, y 40 µm
    pixels = np.zeros((200, 300, 3), np.uint8)  # 100 µm high, 150 µm wide
    pixels[58:62, 118:122] = 255  # a 2 µm square centred on x 160, y 70 µm
    patch = cut_patches(pixels, he, [[160.0, 70.0]], um_per_px=1.0, size_px=16)[0, ..., 0]
    rows, cols = np.nonzero(patch > 127)
    assert sorted(set(rows)) == [7, 8] and sorted(set(cols)) == [7, 8]


def test_bundle_folder_is_named_by_its_content(store, tmp_path):
    _, first = prepare([store], card(rna=RNA), "spot", None, tmp_path)
    _, again = prepare([store], card(rna=RNA), "spot", None, tmp_path)
    assert first == again and first.name == bundle_key(first)[:16]


def test_bundle_of_copied_files_is_published_once_under_its_content(store, tmp_path):
    _, upstream = prepare([store], card(rna=RNA), "spot", None, tmp_path)
    files = {"upstream": upstream / "rna.h5ad"}
    first = publish_bundle(files, tmp_path / "fuser")
    again = publish_bundle(files, tmp_path / "fuser")
    assert first == again and first.name == bundle_key(first)[:16]
    assert [p.name for p in (tmp_path / "fuser" / "bundles").iterdir()] == [first.name]
    assert (first / "upstream.h5ad").read_bytes() == files["upstream"].read_bytes()


def test_image_coarser_than_the_card_is_refused(store, tmp_path):
    with pytest.raises(ValueError, match="upsampling"):
        prepare([store], card(he=dict(HE, um_per_px=0.5)), "spot", None, tmp_path)


def test_value_scale_the_card_does_not_ask_for_is_refused(store, tmp_path):
    counts = {"kind": "matrix", "value_scale": "raw_counts"}
    with pytest.raises(ValueError, match="protein holds raw_intensity but the card asks for raw_c"):
        prepare([store], card(protein=counts), "cell", None, tmp_path)


@pytest.mark.parametrize(
    "split, message",
    [
        ({"by": "patient", "test": ["synthetic_a_p2"]}, "'patient' is not an obs column"),
        ({"by": "patient_id", "test": ["synthetic_a_p2", "nobody"]}, "match no unit"),
    ],
)
def test_split_that_cannot_be_applied_is_refused_with_its_reason(store, tmp_path, split, message):
    with pytest.raises(ValueError, match=message):
        prepare([store], card(rna=RNA), "spot", split, tmp_path)


def test_every_id_column_reaches_the_bundle(tmp_path):
    synthetic = synthetic_store(tmp_path / "synthetic_a")
    for name in ("spot_rna", "spot_protein"):
        synthetic.tables[name].obs["core_id"] = "core1"
    write_store(synthetic.folder, synthetic.info, synthetic.tables)
    _, test = prepare([synthetic.folder], card(rna=RNA), "spot", None, tmp_path)
    assert set(checked(test).obs["core_id"]) == {"core1"}
