"""Render a :class:`~eval_diff.compare.Comparison` as a table, Markdown or JSON."""

from __future__ import annotations

import json
from typing import Dict, List, Optional, Sequence, Tuple

from . import __version__
from .compare import Comparison, DiffRow
from .formatting import (
    display_width,
    fmt_change,
    fmt_count,
    fmt_delta_ms,
    fmt_delta_usd,
    fmt_ms,
    fmt_pct,
    fmt_pp,
    fmt_usd,
    md_cell,
    pad,
    truncate,
)
from .stats import ContinuousTest


def _signed_int(value: int) -> str:
    return "%+d" % value


def _score_change(row: DiffRow) -> str:
    if row.score_baseline is not None and row.score_candidate is not None:
        return "%.2f -> %.2f" % (row.score_baseline, row.score_candidate)
    return "n/a"


def _latency_change(row: DiffRow) -> str:
    if row.latency_baseline is not None and row.latency_candidate is not None:
        return "%.0f -> %.0f ms" % (row.latency_baseline, row.latency_candidate)
    return "-"


def _metric_rows(comparison: Comparison) -> List[Tuple[str, str, str, str]]:
    base = comparison.base
    cand = comparison.cand
    rows: List[Tuple[str, str, str, str]] = [
        (
            "Accuracy",
            "%s (%d/%d)" % (fmt_pct(base.accuracy), base.passed, base.samples),
            "%s (%d/%d)" % (fmt_pct(cand.accuracy), cand.passed, cand.samples),
            fmt_pp(
                (cand.accuracy - base.accuracy)
                if (base.accuracy is not None and cand.accuracy is not None)
                else None
            ),
        ),
        ("Passed", str(base.passed), str(cand.passed), _signed_int(cand.passed - base.passed)),
        ("Regressions", "-", str(len(comparison.regressions)), "-"),
        ("Improvements", "-", str(len(comparison.improvements)), "-"),
    ]

    if base.latency_samples or cand.latency_samples:
        for label, field in (("Latency p50", "latency_p50"), ("Latency p95", "latency_p95")):
            base_value = getattr(base, field)
            cand_value = getattr(cand, field)
            delta = None
            if base_value is not None and cand_value is not None:
                delta = cand_value - base_value
            text = fmt_delta_ms(delta)
            if delta is not None:
                change = fmt_change(base_value, cand_value)
                text = ("%s %s" % (text, change)).strip()
            rows.append((label, fmt_ms(base_value), fmt_ms(cand_value), text))

    if base.cost_samples or cand.cost_samples:
        delta_total = None
        if base.cost_total is not None and cand.cost_total is not None:
            delta_total = cand.cost_total - base.cost_total
        total_delta = fmt_delta_usd(delta_total)
        if delta_total is not None:
            total_delta = (
                "%s %s" % (total_delta, fmt_change(base.cost_total, cand.cost_total))
            ).strip()
        mean_text = fmt_delta_usd(None)
        if base.cost_mean is not None and cand.cost_mean is not None:
            mean_text = (
                "%s %s"
                % (
                    fmt_delta_usd(cand.cost_mean - base.cost_mean),
                    fmt_change(base.cost_mean, cand.cost_mean),
                )
            ).strip()
        rows.append(("Total cost", fmt_usd(base.cost_total), fmt_usd(cand.cost_total), total_delta))
        rows.append(("Cost / sample", fmt_usd(base.cost_mean), fmt_usd(cand.cost_mean), mean_text))

    if base.token_samples or cand.token_samples:
        delta_tokens = None
        if base.tokens_total is not None and cand.tokens_total is not None:
            delta_tokens = cand.tokens_total - base.tokens_total
        rows.append(
            (
                "Total tokens",
                fmt_count(base.tokens_total),
                fmt_count(cand.tokens_total),
                "%+d" % delta_tokens if delta_tokens is not None else "n/a",
            )
        )
    return rows


def _table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    aligns: Optional[Sequence[str]] = None,
) -> str:
    if aligns is None:
        aligns = ["left"] + ["right"] * (len(headers) - 1)
    widths = []
    for index, header in enumerate(headers):
        width = display_width(header)
        for row in rows:
            width = max(width, display_width(row[index]))
        widths.append(width)

    def line(cells: Sequence[str]) -> str:
        parts = []
        for index, cell in enumerate(cells):
            parts.append(pad(cell, widths[index], aligns[index]))
        return "  ".join(parts).rstrip()

    output = [
        "  ".join(pad(cell, widths[index], "left") for index, cell in enumerate(headers)).rstrip()
    ]
    output.append("  ".join("-" * width for width in widths))
    for row in rows:
        output.append(line(row))
    return "\n".join(output)


def _regression_rows(
    comparison: Comparison, limit: int, max_width: int
) -> List[Tuple[str, str, str, str, str, str]]:
    rows = []
    for row in _limit(comparison.regressions, limit):
        rows.append(
            (
                truncate(row.id, 24),
                _score_change(row),
                _latency_change(row),
                truncate(row.expected, max_width),
                truncate(row.output_baseline, max_width),
                truncate(row.output_candidate, max_width),
            )
        )
    return rows


def _limit(rows: Sequence[DiffRow], limit: int) -> Sequence[DiffRow]:
    if limit < 0:
        return rows
    return rows[:limit]


def _header_lines(comparison: Comparison) -> List[str]:
    lines = [
        "eval-diff %s" % __version__,
        "  baseline   %s  (%d samples)" % (comparison.baseline_path, comparison.baseline_samples),
        "  candidate  %s  (%d samples)" % (comparison.candidate_path, comparison.candidate_samples),
        "  matched    %d samples" % comparison.matched,
    ]
    if comparison.matched == 0:
        lines.append("  warning    no sample ids in common; nothing to compare")
    return lines


def _paired_tests(comparison: Comparison) -> List[ContinuousTest]:
    return [comparison.latency_test, comparison.cost_test]


def _paired_lines(comparison: Comparison) -> List[str]:
    lines = []
    for test in _paired_tests(comparison):
        if test.n == 0:
            continue
        lines.append("  %-9s %s" % (test.label, test.summary()))
    return lines


def _outcome_line(comparison: Comparison) -> str:
    return "  outcomes   both pass %d | improved %d | regressed %d | both fail %d" % (
        comparison.both_pass,
        len(comparison.improvements),
        len(comparison.regressions),
        comparison.both_fail,
    )


def render_table(
    comparison: Comparison,
    show_regressions: int = 5,
    show_improvements: int = 3,
    max_width: int = 48,
) -> str:
    lines = _header_lines(comparison)
    for note in comparison.notes:
        lines.append("  note       %s" % note)
    lines.append("")
    metric_rows = _metric_rows(comparison)
    lines.append(_table(["Metric", "Baseline", "Candidate", "Delta"], metric_rows))
    lines.append("")
    lines.append(_outcome_line(comparison))
    lines.append("  significance  %s" % comparison.significance.summary())
    lines.extend(_paired_lines(comparison))

    if comparison.regressions and show_regressions != 0:
        shown = len(_limit(comparison.regressions, show_regressions))
        lines.append("")
        lines.append(
            "Regressions (pass -> fail): %d%s"
            % (
                len(comparison.regressions),
                "" if shown >= len(comparison.regressions) else " (showing %d)" % shown,
            )
        )
        rows = _regression_rows(comparison, show_regressions, max_width)
        lines.append(
            _table(
                ["ID", "Score", "Latency", "Expected", "Baseline output", "Candidate output"],
                rows,
                aligns=["left", "left", "right", "left", "left", "left"],
            )
        )
    elif comparison.regressions:
        lines.append("")
        lines.append("Regressions (pass -> fail): %d (hidden)" % len(comparison.regressions))
    else:
        lines.append("")
        lines.append("Regressions (pass -> fail): none")

    if comparison.improvements and show_improvements != 0:
        lines.append("")
        lines.append("Improvements (fail -> pass): %d" % len(comparison.improvements))
        for row in _limit(comparison.improvements, show_improvements):
            lines.append("  %s  %s" % (truncate(row.id, 24), _score_change(row)))
    elif comparison.improvements:
        lines.append("")
        lines.append("Improvements (fail -> pass): %d (hidden)" % len(comparison.improvements))

    missing = len(comparison.only_baseline) + len(comparison.only_candidate)
    if missing:
        lines.append("")
        if comparison.only_baseline:
            lines.append(
                "Only in baseline (%d): %s"
                % (
                    len(comparison.only_baseline),
                    ", ".join(truncate(rid, 24) for rid in comparison.only_baseline[:10]),
                )
            )
        if comparison.only_candidate:
            lines.append(
                "Only in candidate (%d): %s"
                % (
                    len(comparison.only_candidate),
                    ", ".join(truncate(rid, 24) for rid in comparison.only_candidate[:10]),
                )
            )
    return "\n".join(lines)


def _md_rows(rows: Sequence[Sequence[str]]) -> List[str]:
    return [
        "| " + " | ".join(md_cell(cell) if cell else " " for cell in row) + " |" for row in rows
    ]


def render_markdown(
    comparison: Comparison,
    show_regressions: int = 10,
    show_improvements: int = 5,
    max_width: int = 80,
) -> str:
    lines = ["## eval-diff"]
    lines.append("")
    lines.append(
        "`%s` (%d) -> `%s` (%d) — %d matched samples"
        % (
            comparison.baseline_path,
            comparison.baseline_samples,
            comparison.candidate_path,
            comparison.candidate_samples,
            comparison.matched,
        )
    )
    lines.append("")
    lines.append("| Metric | Baseline | Candidate | Delta |")
    lines.append("| :-- | --: | --: | --: |")
    for label, base, cand, delta in _metric_rows(comparison):
        lines.append(
            "| %s | %s | %s | %s |"
            % (md_cell(label), md_cell(base), md_cell(cand), md_cell(delta or " "))
        )
    lines.append("")
    lines.append(
        "Both pass: **%d** · Improved: **%d** · Regressed: **%d** · Both fail: **%d**"
        % (
            comparison.both_pass,
            len(comparison.improvements),
            len(comparison.regressions),
            comparison.both_fail,
        )
    )
    lines.append("")
    lines.append("_Significance: %s._" % comparison.significance.summary())
    for test in _paired_tests(comparison):
        if test.n == 0:
            continue
        lines.append("")
        lines.append("_Paired %s: %s._" % (test.label, test.summary()))

    for note in comparison.notes:
        lines.append("")
        lines.append("> %s" % note)

    if comparison.regressions:
        lines.append("")
        lines.append("### Regressions (pass -> fail): %d" % len(comparison.regressions))
        lines.append("")
        lines.append("| ID | Score | Latency | Expected | Baseline output | Candidate output |")
        lines.append("| :-- | :-- | --: | :-- | :-- | :-- |")
        rows = []
        for row in _limit(comparison.regressions, show_regressions):
            rows.append(
                [
                    "`%s`" % truncate(row.id, 60),
                    _score_change(row),
                    _latency_change(row),
                    truncate(row.expected, max_width),
                    truncate(row.output_baseline, max_width),
                    truncate(row.output_candidate, max_width),
                ]
            )
        lines.extend(_md_rows(rows))
        if show_regressions >= 0 and len(comparison.regressions) > show_regressions:
            lines.append("")
            lines.append(
                "_%d more regression(s) not shown._"
                % (len(comparison.regressions) - show_regressions)
            )
    else:
        lines.append("")
        lines.append("No regressions.")

    if comparison.improvements and show_improvements != 0:
        lines.append("")
        lines.append("### Improvements (fail -> pass): %d" % len(comparison.improvements))
        lines.append("")
        for row in _limit(comparison.improvements, show_improvements):
            lines.append("- `%s` %s" % (row.id, _score_change(row)))

    if comparison.only_baseline or comparison.only_candidate:
        lines.append("")
        lines.append(
            "Missing samples: %d only in baseline, %d only in candidate."
            % (len(comparison.only_baseline), len(comparison.only_candidate))
        )
    return "\n".join(lines)


def _row_dict(row: DiffRow) -> Dict[str, Optional[str]]:
    return {
        "id": row.id,
        "score_baseline": row.score_baseline,
        "score_candidate": row.score_candidate,
        "latency_ms_baseline": row.latency_baseline,
        "latency_ms_candidate": row.latency_candidate,
        "expected": row.expected,
        "input": row.input,
        "baseline_output": row.output_baseline,
        "candidate_output": row.output_candidate,
    }


def _ci(value: Optional[Tuple[float, float]]) -> Optional[List[float]]:
    return None if value is None else [value[0], value[1]]


def _significance_dict(comparison: Comparison) -> Dict[str, object]:
    significance = comparison.significance
    return {
        "significance": {
            "test": "mcnemar-exact-2sided",
            "alpha": significance.alpha,
            "discordant": {
                "baseline_pass_candidate_fail": significance.b,
                "baseline_fail_candidate_pass": significance.c,
            },
            "p_value": significance.p_value,
            "significant": significance.significant,
            "verdict": significance.verdict,
        },
        "accuracy_ci95": {
            "method": "wilson",
            "baseline": _ci(comparison.baseline_ci),
            "candidate": _ci(comparison.candidate_ci),
        },
    }


def to_dict(comparison: Comparison, gate: Optional[Dict[str, object]] = None) -> Dict[str, object]:
    base = comparison.base
    cand = comparison.cand
    payload: Dict[str, object] = {
        "tool": "eval-diff",
        "version": __version__,
        "schema": 1,
        "baseline": {
            "path": comparison.baseline_path,
            "samples": comparison.baseline_samples,
            "detected_keys": comparison.baseline_keys,
        },
        "candidate": {
            "path": comparison.candidate_path,
            "samples": comparison.candidate_samples,
            "detected_keys": comparison.candidate_keys,
        },
        "matched": comparison.matched,
        "only_in_baseline": comparison.only_baseline,
        "only_in_candidate": comparison.only_candidate,
        "outcomes": {
            "both_pass": comparison.both_pass,
            "improved": len(comparison.improvements),
            "regressed": len(comparison.regressions),
            "both_fail": comparison.both_fail,
        },
        "metrics": {
            "accuracy": {
                "baseline": base.accuracy,
                "candidate": cand.accuracy,
                "delta_pp": comparison.delta_pp,
            },
            "passed": {
                "baseline": base.passed,
                "candidate": cand.passed,
                "delta": cand.passed - base.passed,
            },
            "latency_ms": {
                "p50": {"baseline": base.latency_p50, "candidate": cand.latency_p50},
                "p95": {"baseline": base.latency_p95, "candidate": cand.latency_p95},
                "mean": {"baseline": base.latency_mean, "candidate": cand.latency_mean},
                "samples": {"baseline": base.latency_samples, "candidate": cand.latency_samples},
            },
            "cost_usd": {
                "total": {"baseline": base.cost_total, "candidate": cand.cost_total},
                "mean": {"baseline": base.cost_mean, "candidate": cand.cost_mean},
                "samples": {"baseline": base.cost_samples, "candidate": cand.cost_samples},
            },
            "tokens": {
                "total": {"baseline": base.tokens_total, "candidate": cand.tokens_total},
                "mean": {"baseline": base.tokens_mean, "candidate": cand.tokens_mean},
            },
        },
        **_significance_dict(comparison),
        "paired_tests": {test.label: test.as_dict() for test in _paired_tests(comparison)},
        "regressions": [_row_dict(row) for row in comparison.regressions],
        "improvements": [_row_dict(row) for row in comparison.improvements],
        "notes": comparison.notes,
    }
    if gate is not None:
        payload["gate"] = gate
    return payload


def render_json(comparison: Comparison, gate: Optional[Dict[str, object]] = None) -> str:
    return json.dumps(to_dict(comparison, gate), indent=2, ensure_ascii=False)
