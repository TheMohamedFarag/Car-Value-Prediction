"""Entry point of the project for local usage.

Examples::

    python run.py train
    python run.py evaluate
    python run.py robustness
    python run.py predict --make toyota --model camry --year 2015 --mileage 90000
    python run.py predict --csv cars.csv --out predictions.csv
"""
from __future__ import annotations

import argparse

from src.conf.config import get_config
from src.utils.logger import get_logger

log = get_logger("run")


def _train(_: argparse.Namespace) -> None:
    from src.main.model import train

    train()


def _evaluate(_: argparse.Namespace) -> None:
    from src.main.evaluation import run_evaluation

    run_evaluation()


def _robustness(_: argparse.Namespace) -> None:
    from src.main.robustness import run_robustness

    log.info("\n%s", run_robustness().to_string(index=False))


def _predict(args: argparse.Namespace) -> None:
    import pandas as pd

    from src.main.predict import predict_price

    columns = get_config()["data"]["input_columns"]
    if args.csv:
        records = pd.read_csv(args.csv)
    else:
        records = {c: getattr(args, c) for c in columns if getattr(args, c) is not None}
        if not records:
            raise SystemExit("Give car details (e.g. --make toyota) or --csv FILE.")
    result = predict_price(records)
    frame = result.to_frame()
    if args.out:
        frame.to_csv(args.out, index=False)
        log.info("Saved %d predictions to %s", len(frame), args.out)
    else:
        log.info("\n%s", frame[["predicted_price", "price_low", "price_high"]]
                 .head(20).to_string(index=False))


def build_parser() -> argparse.ArgumentParser:
    """Command-line interface."""
    parser = argparse.ArgumentParser(description="Car Value Prediction - local usage.")
    sub = parser.add_subparsers(dest="command", required=True)
    for name, func, help_text in (("train", _train, "train and export the final model"),
                                  ("evaluate", _evaluate, "metrics and diagnostic plots"),
                                  ("robustness", _robustness, "input robustness checks")):
        sub.add_parser(name, help=help_text).set_defaults(func=func)
    pred = sub.add_parser("predict", help="estimate prices")
    pred.set_defaults(func=_predict)
    pred.add_argument("--csv", help="CSV file of cars")
    pred.add_argument("--out", help="write predictions to this CSV")
    for column in get_config()["data"]["input_columns"]:
        pred.add_argument(f"--{column}")
    return parser


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the chosen command."""
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
