"""Finished runs, read for evaluation from their files and cards; method code is never imported."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from usbb.card import MethodCard, card_by_id

SETTING = ("method_id", "params", "seed", "input_train", "input_test")


@dataclass(frozen=True)
class Run:
    """One published run: its method card, its RUN.json record and the path of its output.h5ad."""

    card: MethodCard
    record: dict
    output: Path


def finished_runs(results) -> list[Run]:
    """The latest published run of each setting under <results>/runs.

    Runs of one method, parameters, seed and inputs differ only by card, code or lock, so only the
    latest counts. A run folder with a FAILED.json had its latest attempt fail and is left out.
    """
    latest = {}
    for record_path in sorted(Path(results).glob("runs/*/*/output/RUN.json")):
        if (record_path.parents[1] / "FAILED.json").exists():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        setting = json.dumps([record[key] for key in SETTING], sort_keys=True)
        if setting not in latest or record["started"] > latest[setting][0]["started"]:
            latest[setting] = record, record_path
    return [
        Run(card_by_id(record["method_id"]), record, path.with_name("output.h5ad"))
        for record, path in latest.values()
    ]
