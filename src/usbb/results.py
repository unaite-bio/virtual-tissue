"""Finished runs, read for evaluation from their files and cards; method code is never imported."""

from __future__ import annotations

import json
import warnings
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
    A run whose method has no card any more (renamed or removed) is left out with a warning.
    """
    latest = {}
    for record_path in sorted(Path(results).glob("runs/*/*/output/RUN.json")):
        if (record_path.parents[1] / "FAILED.json").exists():
            continue
        record = json.loads(record_path.read_text(encoding="utf-8"))
        setting = json.dumps([record[key] for key in SETTING], sort_keys=True)
        if setting not in latest or record["started"] > latest[setting][0]["started"]:
            latest[setting] = record, record_path
    runs = []
    for record, path in latest.values():
        try:
            card = card_by_id(record["method_id"])
        except FileNotFoundError:
            warnings.warn(
                f"{path.parents[1]} is left out: method {record['method_id']} has no card",
                stacklevel=2,
            )
            continue
        runs.append(Run(card, record, path.with_name("output.h5ad")))
    return runs
