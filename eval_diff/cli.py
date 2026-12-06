"""Command line entry point."""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from . import __version__
from .compare import compare, gate_failures
from .errors import EvalDiffError
from .records import load_records
from .report import render_html, render_json, render_markdown, render_table

EXIT_OK = 0
EXIT_INPUT = 1
EXIT_GATE = 2


class _Parser(argparse.ArgumentParser):
    """Argument errors are input errors (exit 1); exit 2 is reserved for the gate."""

    def error(self, message: str) -> None:  # type: ignore[override]
        self.print_usage(sys.stderr)
        self.exit(EXIT_INPUT, "%s: error: %s\n" % (self.prog, message))


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="eval-diff",
        description=(
            "Compare two LLM evaluation runs (baseline vs candidate) and fail CI on "
            "regressions, accuracy drops, latency or cost changes."
        ),
        epilog=(
            "Exit codes: 0 = ok, 1 = bad input or arguments, 2 = gate failed "
            "(--fail-on-regression / --max-drop)."
        ),
    )
    parser.add_argument("baseline", help="path to the baseline .jsonl results")
    parser.add_argument("candidate", help="path to the candidate .jsonl results")
    parser.add_argument(
        "--format",
        choices=["table", "markdown", "json", "html"],
        default="table",
        help=(
            "output format (default: table); markdown is made for PR comments, html is a "
            "self-contained report with KPI cards and a searchable sample table"
        ),
    )
    parser.add_argument("-o", "--out", metavar="PATH", help="also write the report to PATH")
    parser.add_argument(
        "--html-out",
        metavar="PATH",
        help="also write a self-contained HTML report to PATH (works with any --format)",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="exit 2 when at least one sample goes from pass to fail",
    )
    parser.add_argument(
        "--max-drop",
        type=float,
        metavar="PP",
        help="exit 2 when accuracy drops by more than PP percentage points",
    )
    parser.add_argument(
        "--show-regressions",
        type=int,
        default=5,
        metavar="N",
        help="regression rows to print; 0 hides them, -1 shows all (default: 5)",
    )
    parser.add_argument(
        "--show-improvements",
        type=int,
        default=3,
        metavar="N",
        help="improvement rows to print; 0 hides them (default: 3)",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=32,
        metavar="N",
        help="truncate expected/output text to N characters (default: 32)",
    )
    parser.add_argument("--id-key", metavar="KEY", help="field holding the sample id")
    parser.add_argument("--pass-key", metavar="KEY", help="field holding pass/fail")
    parser.add_argument("--score-key", metavar="KEY", help="field holding a numeric score")
    parser.add_argument("--latency-key", metavar="KEY", help="field holding latency")
    parser.add_argument("--cost-key", metavar="KEY", help="field holding per-sample cost")
    parser.add_argument("--token-key", metavar="KEY", help="field holding token counts")
    parser.add_argument(
        "--pass-threshold",
        type=float,
        metavar="VALUE",
        help="score at or above which a sample passes (default: 0.5 on a 0..1 scale, else 1.0)",
    )
    parser.add_argument(
        "--latency-unit",
        choices=["ms", "s"],
        default="ms",
        help="unit for latency fields without a suffix such as _ms or _s (default: ms)",
    )
    parser.add_argument("--version", action="version", version="eval-diff %s" % __version__)
    return parser


def _write(text: str, path: str) -> None:
    try:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    except OSError as exc:
        raise EvalDiffError("could not write %s: %s" % (path, exc)) from None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        baseline = load_records(
            args.baseline,
            id_key=args.id_key,
            pass_key=args.pass_key,
            score_key=args.score_key,
            latency_key=args.latency_key,
            cost_key=args.cost_key,
            token_key=args.token_key,
            pass_threshold=args.pass_threshold,
            latency_unit=args.latency_unit,
        )
        candidate = load_records(
            args.candidate,
            id_key=args.id_key,
            pass_key=args.pass_key,
            score_key=args.score_key,
            latency_key=args.latency_key,
            cost_key=args.cost_key,
            token_key=args.token_key,
            pass_threshold=args.pass_threshold,
            latency_unit=args.latency_unit,
        )
        comparison = compare(baseline, candidate)
        if args.pass_threshold is None:
            inferred = [
                (name, loaded.score_threshold)
                for name, loaded in (("baseline", baseline), ("candidate", candidate))
                if loaded.threshold_inferred
            ]
            if inferred:
                print(
                    "eval-diff: warning: no pass field and --pass-threshold was not given, so "
                    "pass/fail was inferred from the score (%s). Pass --pass-threshold VALUE "
                    "(0.5 on a 0..1 score, 70 on a 0..100 score) to set the cut explicitly."
                    % ", ".join("%s: score >= %g" % item for item in inferred),
                    file=sys.stderr,
                )
        reasons = gate_failures(comparison, args.fail_on_regression, args.max_drop)
        if comparison.matched == 0 and (args.fail_on_regression or args.max_drop is not None):
            reasons.append("no sample ids in common, so the gate cannot be evaluated")

        gate = {
            "failed": bool(reasons),
            "reasons": reasons,
            "fail_on_regression": bool(args.fail_on_regression),
            "max_drop_pp": args.max_drop,
        }

        if args.format == "markdown":
            text = render_markdown(
                comparison, args.show_regressions, args.show_improvements, args.max_width
            )
        elif args.format == "json":
            text = render_json(comparison, gate)
        elif args.format == "html":
            text = render_html(comparison, gate)
        else:
            text = render_table(
                comparison, args.show_regressions, args.show_improvements, args.max_width
            )

        if args.html_out:
            _write(render_html(comparison, gate), args.html_out)
        try:
            print(text)
        except BrokenPipeError:  # piping into head is fine
            return EXIT_OK
        if args.out:
            _write(text, args.out)
    except EvalDiffError as exc:
        print("eval-diff: error: %s" % exc, file=sys.stderr)
        return EXIT_INPUT

    if args.fail_on_regression or args.max_drop is not None:
        if reasons:
            for reason in reasons:
                print("eval-diff: gate failed: %s" % reason, file=sys.stderr)
        else:
            print("eval-diff: gate passed", file=sys.stderr)
    if reasons:
        return EXIT_GATE
    return EXIT_OK


def cli() -> None:
    """Console-script wrapper."""
    sys.exit(main())


if __name__ == "__main__":  # pragma: no cover
    cli()
