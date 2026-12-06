"""Render a :class:`~eval_diff.compare.Comparison` as a table, Markdown or JSON."""

from __future__ import annotations

import html
import json
from typing import Dict, List, Optional, Sequence, Tuple

from . import __version__
from .compare import Comparison, DiffRow, format_p_value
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
from .stats import ContinuousTest, describe_effect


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


# --------------------------------------------------------------------------- HTML report --


def _esc(value: object) -> str:
    """Escape any value for HTML text and attribute context (XSS-safe)."""
    if value is None:
        return ""
    return html.escape(str(value), quote=True)


def _html_p(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return "p = %s" % format_p_value(value)


def _html_ci(interval: Optional[Tuple[float, float]]) -> str:
    if interval is None:
        return "n/a"
    return "%.1f%% - %.1f%%" % (interval[0] * 100.0, interval[1] * 100.0)


def _html_delta_ms(baseline: Optional[float], candidate: Optional[float]) -> str:
    if baseline is None or candidate is None:
        return ""
    return "%s %s" % (fmt_delta_ms(candidate - baseline), fmt_change(baseline, candidate))


def _html_delta_usd(baseline: Optional[float], candidate: Optional[float]) -> str:
    if baseline is None or candidate is None:
        return ""
    return "%s %s" % (fmt_delta_usd(candidate - baseline), fmt_change(baseline, candidate))


def _card(label: str, value: str, sub: str = "", tone: str = "") -> str:
    css = "card" + (" " + tone if tone else "")
    return (
        '<div class="%s"><div class="label">%s</div><div class="value">%s</div>'
        '<div class="sub">%s</div></div>' % (css, _esc(label), value, sub)
    )


def _continuous_card(test: ContinuousTest) -> str:
    if test.n == 0:
        return _card("%s (Wilcoxon)" % test.label.capitalize(), "n/a", "no paired samples")
    if test.unit == "ms":
        effect = fmt_delta_ms(test.hl)
        ci = (
            "%s to %s" % (fmt_delta_ms(test.ci95[0]), fmt_delta_ms(test.ci95[1]))
            if test.ci95
            else "n/a"
        )
    else:
        effect = fmt_delta_usd(test.hl)
        ci = (
            "%s to %s" % (fmt_delta_usd(test.ci95[0]), fmt_delta_usd(test.ci95[1]))
            if test.ci95
            else "n/a"
        )
    magnitude = describe_effect(test.rank_biserial)
    sub = "%s. Hodges-Lehmann %s, bootstrap 95%% CI %s, rank-biserial %s (%s), n=%d." % (
        _esc(test.p_method or "wilcoxon"),
        _esc(effect),
        _esc(ci),
        _esc("%+.2f" % test.rank_biserial if test.rank_biserial is not None else "n/a"),
        _esc(magnitude),
        test.n,
    )
    tone = "bad" if test.significant and (test.hl or 0) > 0 else ""
    return _card("%s (Wilcoxon)" % test.label.capitalize(), _html_p(test.p_value), sub, tone)


def _status_badge(kind: str) -> str:
    if kind == "regressed":
        return '<span class="badge regressed">regressed</span>'
    return '<span class="badge improved">improved</span>'


def _score_cell(row: DiffRow) -> str:
    if row.score_baseline is None or row.score_candidate is None:
        return '<span class="muted">n/a</span>'
    return "%.2f &rarr; %.2f" % (row.score_baseline, row.score_candidate)


def _clip_html(text: Optional[str], limit: int = 2000) -> str:
    if not text:
        return '<span class="muted">-</span>'
    if len(text) <= limit:
        return _esc(text)
    return _esc(text[:limit]) + '<span class="muted">&hellip; (truncated)</span>'


def _sample_row(row: DiffRow, kind: str) -> str:
    cost = '<span class="muted">-</span>'
    if row.cost_baseline is not None or row.cost_candidate is not None:
        cost = "%s &rarr; %s" % (
            _esc(fmt_usd(row.cost_baseline)),
            _esc(fmt_usd(row.cost_candidate)),
        )
    return (
        '<tr data-status="%s">'
        "<td><code>%s</code></td>"
        "<td>%s</td>"
        "<td>%s</td>"
        "<td>%s</td>"
        "<td>%s</td>"
        '<td class="text">%s</td>'
        '<td class="text">%s</td>'
        '<td class="text">%s</td>'
        "</tr>"
        % (
            kind,
            _esc(row.id),
            _status_badge(kind),
            _score_cell(row),
            _esc(_latency_change(row)),
            cost,
            _clip_html(row.expected),
            _clip_html(row.output_baseline),
            _clip_html(row.output_candidate),
        )
    )


_HTML_STYLE = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0; padding: 24px; font: 14px/1.45 -apple-system, BlinkMacSystemFont, "Segoe UI",
       Roboto, "Helvetica Neue", Arial, sans-serif; background: #f6f7f9; color: #1c1f23; }
h1 { font-size: 22px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 28px 0 10px; }
a { color: #0b62c4; }
.meta { color: #5b6470; margin: 0 0 18px; }
.paths { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.5px;
         word-break: break-all; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
.card { background: #fff; border: 1px solid #e2e5ea; border-radius: 10px; padding: 12px 14px; }
.card .label { font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em;
               color: #6a737d; }
.card .value { font-size: 22px; font-weight: 650; margin: 4px 0 2px; }
.card .sub { color: #5b6470; font-size: 12px; }
.card.bad { border-color: #e7b4b4; background: #fff7f7; }
.gate { margin: 18px 0 0; padding: 10px 14px; border-radius: 8px; font-weight: 600; }
.gate.pass { background: #e9f7ee; color: #17663a; border: 1px solid #b9e3c8; }
.gate.fail { background: #fdecec; color: #9c1c1c; border: 1px solid #f2c0c0; }
.controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 8px 0 10px; }
.controls input, .controls select { padding: 7px 10px; border: 1px solid #cfd4db;
  border-radius: 7px;
  font: inherit; background: #fff; color: inherit; }
.controls input { min-width: 260px; }
.count { color: #5b6470; font-size: 12.5px; }
table { width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #e2e5ea;
        border-radius: 10px; overflow: hidden; }
th, td { padding: 8px 10px; text-align: left; vertical-align: top;
         border-bottom: 1px solid #eceff2; }
th { background: #f1f3f6; font-size: 11.5px; text-transform: uppercase; letter-spacing: .04em;
     color: #5b6470; white-space: nowrap; }
tbody tr:last-child td { border-bottom: 0; }
tbody tr:hover { background: #fafbfc; }
td.text { max-width: 320px; }
td.text > div, td.text { overflow-wrap: anywhere; }
.badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px;
         font-weight: 650; }
.badge.regressed { background: #fdecec; color: #9c1c1c; }
.badge.improved { background: #e9f7ee; color: #17663a; }
.muted { color: #8b939c; }
.empty { color: #6a737d; text-align: center; padding: 18px; }
.notes ul { margin: 6px 0 0; padding-left: 20px; }
.notes li { margin: 2px 0; }
footer { margin-top: 28px; color: #8b939c; font-size: 12px; }
@media print { body { background: #fff; padding: 0; } .controls { display: none; }
  .card, table { break-inside: avoid; } }
"""

_HTML_SCRIPT = """
(function () {
  var search = document.getElementById('sample-search');
  var status = document.getElementById('sample-status');
  var count = document.getElementById('sample-count');
  var rows = Array.prototype.slice.call(document.querySelectorAll('#samples tbody tr'));
  if (!search || !status || !count) { return; }
  function apply() {
    var needle = search.value.toLowerCase();
    var wanted = status.value;
    var shown = 0;
    rows.forEach(function (row) {
      var text = row.textContent.toLowerCase();
      var visible = (needle === '' || text.indexOf(needle) !== -1) &&
                    (wanted === '' || row.getAttribute('data-status') === wanted);
      row.hidden = !visible;
      if (visible) { shown += 1; }
    });
    count.textContent = shown + ' / ' + rows.length + ' samples';
  }
  search.addEventListener('input', apply);
  status.addEventListener('change', apply);
  apply();
})();
"""


def render_html(
    comparison: Comparison,
    gate: Optional[Dict[str, object]] = None,
) -> str:
    """Render a self-contained HTML report: KPI cards plus a searchable sample table.

    Every value that comes from the input files (paths, ids, expected and generated text,
    notes) goes through :func:`html.escape`, so a sample that contains ``<script>`` is shown
    as text and never executed. The small filter script is inline and the stylesheet is
    embedded, so the file works offline with no dependencies.
    """
    base = comparison.base
    cand = comparison.cand
    significance = comparison.significance

    accuracy_value = "%s &rarr; %s" % (_esc(fmt_pct(base.accuracy)), _esc(fmt_pct(cand.accuracy)))
    accuracy_sub = "%d/%d matched samples%s" % (
        cand.passed,
        cand.samples,
        " &middot; "
        + _esc(fmt_pp(comparison.delta_pp / 100.0 if comparison.delta_pp is not None else None))
        if comparison.delta_pp is not None
        else "",
    )
    cards = [
        _card(
            "Accuracy",
            accuracy_value,
            accuracy_sub,
            "bad" if (comparison.delta_pp or 0) < 0 else "",
        ),
        _card(
            "McNemar exact p",
            _html_p(significance.p_value),
            _esc(significance.verdict)
            + " &middot; %d regression(s) vs %d improvement(s)" % (significance.b, significance.c),
            "bad" if significance.significant and significance.b > significance.c else "",
        ),
        _card(
            "Accuracy 95% CI",
            _html_ci(comparison.candidate_ci),
            "Wilson &middot; baseline %s, candidate %s"
            % (_esc(_html_ci(comparison.baseline_ci)), _esc(_html_ci(comparison.candidate_ci))),
        ),
        _card(
            "Latency p50",
            _esc(fmt_ms(cand.latency_p50)),
            "baseline %s &middot; %s"
            % (
                _esc(fmt_ms(base.latency_p50)),
                _esc(_html_delta_ms(base.latency_p50, cand.latency_p50)),
            ),
        ),
        _card(
            "Latency p95",
            _esc(fmt_ms(cand.latency_p95)),
            "baseline %s &middot; %s"
            % (
                _esc(fmt_ms(base.latency_p95)),
                _esc(_html_delta_ms(base.latency_p95, cand.latency_p95)),
            ),
        ),
        _card(
            "Total cost",
            _esc(fmt_usd(cand.cost_total)),
            "baseline %s &middot; %s"
            % (
                _esc(fmt_usd(base.cost_total)),
                _esc(_html_delta_usd(base.cost_total, cand.cost_total)),
            ),
        ),
        _card(
            "Cost / sample",
            _esc(fmt_usd(cand.cost_mean)),
            "baseline %s &middot; %s"
            % (
                _esc(fmt_usd(base.cost_mean)),
                _esc(_html_delta_usd(base.cost_mean, cand.cost_mean)),
            ),
        ),
        _continuous_card(comparison.latency_test),
        _continuous_card(comparison.cost_test),
        _card(
            "Outcomes",
            "%d matched" % comparison.matched,
            "both pass %d &middot; improved %d &middot; regressed %d &middot; both fail %d"
            % (
                comparison.both_pass,
                len(comparison.improvements),
                len(comparison.regressions),
                comparison.both_fail,
            ),
            "bad" if comparison.regressions else "",
        ),
    ]

    rows = [_sample_row(row, "regressed") for row in comparison.regressions]
    rows += [_sample_row(row, "improved") for row in comparison.improvements]
    if not rows:
        rows = ['<tr><td colspan="8" class="empty">No regressions or improvements.</td></tr>']

    gate_html = ""
    if gate is not None:
        if gate.get("failed"):
            reasons = ", ".join(_esc(reason) for reason in gate.get("reasons") or [])
            gate_html = '<div class="gate fail">Gate failed: %s</div>' % reasons
        else:
            gate_html = '<div class="gate pass">Gate passed</div>'

    notes_html = ""
    if comparison.notes:
        notes_html = '<section class="notes"><h2>Notes</h2><ul>%s</ul></section>' % "".join(
            "<li>%s</li>" % _esc(note) for note in comparison.notes
        )

    missing_html = ""
    if comparison.only_baseline or comparison.only_candidate:
        missing_html = "<p>Missing samples: %d only in baseline, %d only in candidate.</p>" % (
            len(comparison.only_baseline),
            len(comparison.only_candidate),
        )

    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        "<title>eval-diff report</title>\n<style>%s</style>\n</head>\n<body>\n"
        "<h1>eval-diff report</h1>\n"
        '<p class="meta">baseline <span class="paths">%s</span> (%d samples) '
        '&rarr; candidate <span class="paths">%s</span> (%d samples) &middot; '
        "%d matched &middot; eval-diff %s</p>\n"
        '<section class="cards">%s</section>\n%s\n'
        "<h2>Samples</h2>\n%s\n"
        '<div class="controls">'
        '<input id="sample-search" type="search" placeholder="Search id, output, expected..." '
        'aria-label="Search samples">'
        '<select id="sample-status" aria-label="Filter by status">'
        '<option value="">All statuses</option>'
        '<option value="regressed">Regressed</option>'
        '<option value="improved">Improved</option>'
        "</select>"
        '<span class="count" id="sample-count">%d samples</span>'
        "</div>\n"
        '<table id="samples"><thead><tr>'
        "<th>ID</th><th>Status</th><th>Score</th><th>Latency</th><th>Cost</th>"
        "<th>Expected</th><th>Baseline output</th><th>Candidate output</th>"
        "</tr></thead><tbody>\n%s\n</tbody></table>\n"
        "%s\n"
        "<footer>Generated by eval-diff %s. Inputs are escaped as text; this file has no "
        "external requests.</footer>\n"
        "<script>%s</script>\n</body>\n</html>"
        % (
            _HTML_STYLE,
            _esc(comparison.baseline_path),
            comparison.baseline_samples,
            _esc(comparison.candidate_path),
            comparison.candidate_samples,
            comparison.matched,
            _esc(__version__),
            "".join(cards),
            gate_html,
            missing_html,
            len(rows),
            "\n".join(rows),
            notes_html,
            _esc(__version__),
            _HTML_SCRIPT,
        )
    )
