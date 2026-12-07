from __future__ import annotations

import sys

import pytest
import yaml

from usbb.card import CardError, Output, all_cards, card_by_id, load_card

CARD = {
    "method_id": "toy",
    "class": "Toy",
    "label": "Toy",
    "summary": "A toy method used by the tests.",
    "description": "Centres the counts.",
    "references": {"doi": []},
    "links": {"repository": None, "documentation": None},
    "family": "encoder",
    "control": False,
    "fit_mode": "fitted",
    "units": ["spot"],
    "inputs": {"rna": {"kind": "matrix", "value_scale": "raw_counts"}},
    "outputs": [{"latent": "z", "informed_by": ["rna"]}],
    "parameters": {"scale": 1.0},
    "weights": None,
    "env_group": "core",
    "resources": {"cpu": "lowcpu", "memory": "lowmem", "time": "lowtime", "gpu": None},
    "heldout": {"tenx_tonsil": "unknown"},
    "intended_usage": "Tests only.",
}


def write_card(root, **changes):
    """Write CARD with changes to <root>/<method_id>/card.yaml and return its path."""
    card = dict(CARD, **changes)
    path = root / card["method_id"] / "card.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(card), encoding="utf-8")
    return path


def test_load_card_reads_every_field(tmp_path):
    card = load_card(write_card(tmp_path))
    assert card.class_name == "Toy"
    assert card.outputs == [Output("z", ["rna"])]
    assert card.heldout == {"tenx_tonsil": "unknown"}
    assert card.path == tmp_path / "toy" / "card.yaml"


def test_card_error_lists_every_problem(tmp_path):
    path = write_card(tmp_path, family="painter", summary="Too short.", units=["tile"])
    with pytest.raises(CardError) as error:
        load_card(path)
    for key in ("family", "summary", "units"):
        assert f"\n- {key} must " in str(error.value)


def test_missing_and_unknown_keys_are_reported(tmp_path):
    path = write_card(tmp_path, colour="red")
    card = yaml.safe_load(path.read_text())
    del card["label"]
    path.write_text(yaml.safe_dump(card))
    with pytest.raises(CardError, match="missing key label") as error:
        load_card(path)
    assert "unknown key colour" in str(error.value)


def test_method_id_must_match_its_folder(tmp_path):
    path = write_card(tmp_path)
    path.parent.rename(tmp_path / "other")
    with pytest.raises(CardError, match=r"method_id must be other \(its folder\)"):
        load_card(tmp_path / "other" / "card.yaml")


def test_image_input_needs_its_patch_geometry(tmp_path):
    path = write_card(tmp_path, inputs={"he": {"kind": "image", "um_per_px": 0.5}})
    with pytest.raises(CardError, match="inputs must map"):
        load_card(path)


IMAGE = {"kind": "image", "um_per_px": 0.5, "patch_px": 224, "mean": [0.5] * 3, "std": [0.5] * 3}


def test_image_input_declares_mean_and_std(tmp_path):
    outputs = [{"latent": "z", "informed_by": ["he"]}]
    card = load_card(write_card(tmp_path, inputs={"he": IMAGE}, outputs=outputs))
    assert card.inputs["he"]["std"] == [0.5] * 3


@pytest.mark.parametrize(
    "change",
    [{"mean": None}, {"std": None}, {"std": [0.5] * 2}, {"std": [0.5, 0.5, 0.0]}, {"mean": "0.5"}],
)
def test_image_input_refuses_missing_or_bad_mean_and_std(tmp_path, change):
    image = {key: value for key, value in dict(IMAGE, **change).items() if value is not None}
    outputs = [{"latent": "z", "informed_by": ["he"]}]
    path = write_card(tmp_path, inputs={"he": image}, outputs=outputs)
    with pytest.raises(CardError, match="inputs must map"):
        load_card(path)


def test_informed_by_must_name_inputs_of_the_card(tmp_path):
    path = write_card(tmp_path, outputs=[{"latent": "z", "informed_by": ["protein"]}])
    with pytest.raises(CardError, match="informed_by of z"):
        load_card(path)


def test_only_a_control_may_be_informed_by_nothing(tmp_path):
    outputs = [{"latent": "z", "informed_by": []}]
    with pytest.raises(CardError, match="informed_by of z"):
        load_card(write_card(tmp_path, outputs=outputs))
    assert load_card(write_card(tmp_path, outputs=outputs, control=True)).control


def test_weights_need_a_full_revision_and_sha256s(tmp_path):
    weights = {
        "repo": "a/b",
        "revision": "main",
        "files": {"model.bin": "abc"},
        "licence": "x",
        "release_date": None,
    }
    with pytest.raises(CardError, match="weights must be"):
        load_card(write_card(tmp_path, weights=weights))


def test_all_cards_skips_guides_and_imports_no_method_code(tmp_path):
    write_card(tmp_path)
    (tmp_path / "toy" / "method.py").write_text("raise RuntimeError('imported')\n")
    (tmp_path / "_template").mkdir()
    (tmp_path / "_template" / "README.md").write_text("A guide.\n")
    assert [card.method_id for card in all_cards(tmp_path)] == ["toy"]
    assert "usbb.methods.toy.method" not in sys.modules


def test_all_cards_reports_every_broken_card_at_once(tmp_path):
    write_card(tmp_path, method_id="first", control="no")
    write_card(tmp_path, method_id="second", fit_mode="trained")
    with pytest.raises(CardError) as error:
        all_cards(tmp_path)
    assert "control must be" in str(error.value)
    assert "fit_mode must be" in str(error.value)


def test_card_by_id_reads_the_card_of_that_folder(tmp_path):
    write_card(tmp_path, method_id="other")
    assert card_by_id("other", tmp_path).method_id == "other"


def test_invalid_yaml_is_a_card_error(tmp_path):
    path = write_card(tmp_path)
    path.write_text("heldout: {tonsil: N\n", encoding="utf-8")
    with pytest.raises(CardError, match="not valid YAML"):
        load_card(path)


@pytest.mark.parametrize(
    "change",
    [
        {"units": [{"spot": 1}]},
        {"heldout": {"tonsil": ["N"]}},
        {"inputs": {"rna": {"kind": ["matrix"]}}},
        {"outputs": [{"latent": ["z"], "informed_by": ["rna"]}]},
        {"outputs": [{"latent": "z", "informed_by": [["rna"]]}]},
    ],
)
def test_values_of_the_wrong_type_are_card_errors(tmp_path, change):
    with pytest.raises(CardError):
        load_card(write_card(tmp_path, **change))


def test_unknown_key_in_resources_is_refused(tmp_path):
    resources = dict(CARD["resources"], gpus=2)
    with pytest.raises(CardError, match=r"unknown key resources\.gpus"):
        load_card(write_card(tmp_path, resources=resources))
