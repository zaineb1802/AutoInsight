"""Command line entry point.

Train:   python -m autoinsight --csv data.csv --goal "..."
Predict: python -m autoinsight predict --model outputs/<run>/model.pkl --data new.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

from autoinsight.config import Settings
from autoinsight.errors import InputValidationError
from autoinsight.llm import BACKENDS
from autoinsight.pipeline import run
from autoinsight.schemas import SplitPlan
from autoinsight.tools.inference import Predictor
from autoinsight.tools.io import load_file, load_google_sheet, load_url

logger = logging.getLogger("autoinsight.cli")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autoinsight", description="Self-correcting AutoML from a plain-English goal.")
    source = parser.add_mutually_exclusive_group(required=True)
    for kind in ("csv", "excel", "json", "parquet"):
        source.add_argument(f"--{kind}", metavar="PATH", help=f"{kind.capitalize()} file")
    source.add_argument("--url", help="URL of a dataset in any supported file format")
    source.add_argument("--gsheet", metavar="URL", help="Google Sheets URL (must be viewable by link)")
    parser.add_argument("--goal", required=True, help='for example "Predict crude oil price"')
    parser.add_argument("--target", metavar="COLUMN", help="target column, if the goal is ambiguous")
    parser.add_argument("--keep", metavar="COLUMN", action="append", default=[],
                        help="never drop this column as leakage or noise (repeatable)")
    parser.add_argument("--split", default="auto", choices=("auto", "random", "time", "group"),
                        help="how to hold out test rows: at random, the latest ones, or unseen entities")
    parser.add_argument("--split-column", metavar="COLUMN", help="the date or entity column for --split time or group")
    parser.add_argument("--miss-cost", type=float, metavar="N",
                        help="a missed positive costs as much as N false alarms (two-class targets)")
    parser.add_argument("--ask", action="store_true", help="ask before dropping a column suspected of leakage")
    parser.add_argument("--output", type=Path, metavar="PATH", help="report path (default: report.md in the run folder)")
    parser.add_argument("--llm", default="auto", choices=BACKENDS,
                        help="auto tries Groq then Gemini; none uses deterministic rules only")
    return parser


def build_predict_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="autoinsight predict", description="Predict new rows with an exported model.")
    parser.add_argument("--model", type=Path, required=True, metavar="PATH", help="model.pkl of a run; open only ones you trust")
    parser.add_argument("--data", type=Path, required=True, metavar="PATH", help="file with the original columns")
    parser.add_argument("--output", type=Path, default=Path("predictions.csv"), metavar="PATH")
    parser.add_argument("--threshold", type=float, metavar="P", help="replace the model's decision threshold")
    return parser


def split_plan(kind: str, column: str | None) -> SplitPlan | None:
    """None leaves the choice to the EDA reviewer."""
    if kind == "auto":
        return None
    if kind != "random" and not column:
        raise InputValidationError(f"A {kind} split needs the column to split by.")
    return SplitPlan(kind=kind, column=column if kind != "random" else None)


def ask_in_terminal(columns: dict[str, str], drops: list[str]) -> list[str] | None:
    print("\nThese columns may not be known when you predict:")
    for name, reason in columns.items():
        print(f"  {name}: {reason}")
    keep = []
    for name in columns:
        default = "n" if name in drops else "y"
        try:
            answer = input(f"Would '{name}' be known at that point? [{'Y/n' if default == 'y' else 'y/N'}] ").strip().lower()
        except EOFError:
            return None
        if (answer or default).startswith("y"):
            keep.append(name)
    return keep


def predict(argv: list[str]) -> None:
    args = build_predict_parser().parse_args(argv)
    try:
        if not args.model.is_file():
            raise InputValidationError(f"Model not found: {args.model}")
        result = Predictor(args.model).predict(load_file(args.data), args.threshold)
    except InputValidationError as exc:
        sys.exit(f"Error: {exc}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"{len(result)} predictions written to {args.output}")


def _configure_logging(log_file: Path) -> None:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to a legacy code page
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file, encoding="utf-8")],
    )
    logging.getLogger("autoinsight").setLevel(logging.INFO)


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["predict"]:
        return predict(argv[1:])
    args = build_parser().parse_args(argv)
    settings = Settings()
    output_dir = settings.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
    _configure_logging(output_dir / "run.log")

    try:
        if args.url:
            df = load_url(args.url)
        elif args.gsheet:
            df = load_google_sheet(args.gsheet)
        else:
            df = load_file(args.csv or args.excel or args.json or args.parquet)
        result = run(df, args.goal, output_dir, report_path=args.output, llm=args.llm, target=args.target,
                     keep_columns=args.keep, split=split_plan(args.split, args.split_column),
                     miss_cost=args.miss_cost, settings=settings, ask=ask_in_terminal if args.ask else None)
    except (InputValidationError, RuntimeError) as exc:
        logger.error("%s", exc)
        sys.exit(1)

    print(f"\nReport: {result.report_path}")
    if result.model_path:
        print(f"Model:  {result.model_path}")
    for problem in dict.fromkeys(result.state.get("degradations", [])):
        print(f"Unresolved: {problem}")


if __name__ == "__main__":
    main()
