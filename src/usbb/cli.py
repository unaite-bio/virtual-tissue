"""Command line: `usbb run` (the method step), `usbb validate` (a store), `usbb launch` (an experiment)."""

from __future__ import annotations

import argparse
import json

from usbb.run import run_method


def main(argv=None) -> None:
    """Run one subcommand; a failure raises, so the process exits with code 1."""
    parser = argparse.ArgumentParser(prog="usbb", description="Unaite Spatial Biology Benchmark")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser(
        "run", help="run one method on a test bundle (Open Problems method component)"
    )
    run.add_argument("--method", required=True, help="method_id of a card in src/usbb/methods")
    run.add_argument("--input_train", help="train bundle folder, used by fitted methods only")
    run.add_argument("--input_test", required=True, help="test bundle folder")
    run.add_argument(
        "--output", required=True, help="run folder; the result is published in <output>/output/"
    )
    run.add_argument("--model", help="folder holding the method's pinned weights")
    run.add_argument(
        "--params", type=json.loads, help="JSON object of parameters over the card's defaults"
    )
    run.add_argument("--seed", type=int, default=0)
    run.add_argument(
        "--env_lock",
        required=True,
        help="lock file of the method's environment, hashed into the run key",
    )

    validate = commands.add_parser("validate", help="check a store folder against the usbb schema")
    validate.add_argument("store", help="path to a store folder (the one holding store.yaml)")

    launch = commands.add_parser(
        "launch", help="run every method of an experiment file that has no complete run"
    )
    launch.add_argument("experiment", help="experiment file, experiments/<name>.yaml")

    args = parser.parse_args(argv)
    if args.command == "run":
        output = run_method(
            args.method,
            args.input_train,
            args.input_test,
            args.output,
            args.params,
            args.seed,
            args.model,
            args.env_lock,
        )
        print(output)
        return
    try:
        if args.command == "launch":
            from usbb.launch import launch_experiment  # scipy, tifffile: core env only

            if not launch_experiment(args.experiment):
                raise SystemExit(1)
        else:
            from usbb.data.schema import read_store  # scipy, tifffile: core env only

            read_store(args.store)
            print(f"{args.store} is a valid usbb store")
    except ValueError as refusal:  # a refused experiment or store: show its list, no traceback
        raise SystemExit(f"usbb {args.command}: {refusal}") from None


if __name__ == "__main__":
    main()
