from __future__ import annotations

import json
import shutil
import subprocess
import sys

import pytest

pytest.importorskip("tifffile")

from usbb.card import card_by_id
from usbb.data.process import prepare
from usbb.data.synthetic import synthetic_store
from usbb.results import finished_runs
from usbb.run import run_method

# Run in a fresh interpreter: other tests of the session import method code themselves.
READ_RUNS = """
import json, sys
import anndata
from usbb.results import finished_runs
runs = finished_runs(sys.argv[1])
print(json.dumps({
    "methods": [run.card.method_id for run in runs],
    "rows": [anndata.read_h5ad(run.output).n_obs for run in runs],
    "imported": [name for name in sys.modules if name.startswith("usbb.methods")],
}))
"""


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """Results of two methods run on one synthetic store."""
    root = tmp_path_factory.mktemp("results")
    store = root / "synthetic_a"
    synthetic_store(store, "synthetic_a", 0)
    for method_id in ("mean_intensity", "random_features"):
        _, test = prepare([store], card_by_id(method_id), "spot", None, root)
        run_method(method_id, None, test, root / "runs" / method_id / "run")
    return root


def test_runs_are_read_without_importing_method_code(results):
    done = subprocess.run(
        [sys.executable, "-c", READ_RUNS, str(results)], capture_output=True, text=True, check=True
    )
    read = json.loads(done.stdout)
    assert read["methods"] == ["mean_intensity", "random_features"]
    assert len(set(read["rows"])) == 1 and read["rows"][0] > 0
    assert read["imported"] == []


def test_failed_runs_are_left_out(results):
    failed = results / "runs" / "hvg_pca" / "failed"
    failed.mkdir(parents=True)
    (failed / "FAILED.json").write_text("{}", encoding="utf-8")
    assert [run.card.method_id for run in finished_runs(results)] == [
        "mean_intensity",
        "random_features",
    ]


def test_only_the_latest_run_of_a_setting_is_kept(results):
    run = results / "runs" / "mean_intensity" / "run"
    later = shutil.copytree(run, results / "runs" / "mean_intensity" / "later")
    record = json.loads((later / "output" / "RUN.json").read_text(encoding="utf-8"))
    record.update(run_key="after a card edit", started="2999-01-01T00:00:00Z")
    (later / "output" / "RUN.json").write_text(json.dumps(record), encoding="utf-8")
    kept = [(run.card.method_id, run.output.parents[1].name) for run in finished_runs(results)]
    assert kept == [("mean_intensity", "later"), ("random_features", "run")]


def test_a_run_folder_whose_latest_attempt_failed_is_left_out(results):
    (results / "runs" / "random_features" / "run" / "FAILED.json").write_text("{}")
    assert [run.card.method_id for run in finished_runs(results)] == ["mean_intensity"]


def test_runs_of_a_method_without_a_card_are_left_out_with_a_warning(results):
    run = results / "runs" / "mean_intensity" / "run"
    gone = shutil.copytree(run, results / "runs" / "renamed" / "run")
    record = json.loads((gone / "output" / "RUN.json").read_text(encoding="utf-8"))
    record.update(method_id="renamed")
    (gone / "output" / "RUN.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.warns(UserWarning, match="method renamed has no card"):
        methods = [run.card.method_id for run in finished_runs(results)]
    assert "renamed" not in methods and "mean_intensity" in methods
