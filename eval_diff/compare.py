"""Compare two loaded runs and compute the numbers eval-diff reports."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .records import LoadedFile, Record


def percentile(values: Sequence[float], q: float) -> Optional[float]:
    """Linear-interpolated percentile (same definition as numpy's default)."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * (q / 100.0)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


@dataclass
class SideStats:
    samples: int = 0
    passed: int = 0
    failed: int = 0

    latency_samples: int = 0
    latency_mean: Optional[float] = None
    latency_p50: Optional[float] = None
    latency_p95: Optional[float] = None

    cost_samples: int = 0
    cost_total: Optional[float] = None
    cost_mean: Optional[float] = None

    token_samples: int = 0
    tokens_total: Optional[float] = None
    tokens_mean: Optional[float] = None

    @property
    def accuracy(self) -> Optional[float]:
        if self.samples == 0:
            return None
        return self.passed / self.samples


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / float(len(values))


def summarise(records: Sequence[Record]) -> SideStats:
    stats = SideStats(samples=len(records))
    latencies = [r.latency_ms for r in records if r.latency_ms is not None]
    costs = [r.cost for r in records if r.cost is not None]
    tokens = [r.tokens for r in records if r.tokens is not None]

    stats.passed = sum(1 for r in records if r.passed)
    stats.failed = stats.samples - stats.passed

    stats.latency_samples = len(latencies)
    stats.latency_mean = _mean(latencies)
    stats.latency_p50 = percentile(latencies, 50)
    stats.latency_p95 = percentile(latencies, 95)

    stats.cost_samples = len(costs)
    stats.cost_total = sum(costs) if costs else None
    stats.cost_mean = _mean(costs)

    stats.token_samples = len(tokens)
    stats.tokens_total = sum(tokens) if tokens else None
    stats.tokens_mean = _mean(tokens)
    return stats


@dataclass
class DiffRow:
    id: str
    score_baseline: Optional[float] = None
    score_candidate: Optional[float] = None
    latency_baseline: Optional[float] = None
    latency_candidate: Optional[float] = None
    expected: Optional[str] = None
    output_baseline: Optional[str] = None
    output_candidate: Optional[str] = None
    input: Optional[str] = None


@dataclass
class Comparison:
    baseline_path: str
    candidate_path: str
    baseline_samples: int
    candidate_samples: int
    matched: int
    only_baseline: List[str] = field(default_factory=list)
    only_candidate: List[str] = field(default_factory=list)
    base: SideStats = field(default_factory=SideStats)
    cand: SideStats = field(default_factory=SideStats)
    regressions: List[DiffRow] = field(default_factory=list)
    improvements: List[DiffRow] = field(default_factory=list)
    both_pass: int = 0
    both_fail: int = 0
    baseline_keys: Dict[str, Optional[str]] = field(default_factory=dict)
    candidate_keys: Dict[str, Optional[str]] = field(default_factory=dict)
    notes: List[str] = field(default_factory=list)

    @property
    def delta_pp(self) -> Optional[float]:
        if self.base.accuracy is None or self.cand.accuracy is None:
            return None
        return (self.cand.accuracy - self.base.accuracy) * 100.0


def _row(record_id: str, base: Record, cand: Record) -> DiffRow:
    return DiffRow(
        id=record_id,
        score_baseline=base.score,
        score_candidate=cand.score,
        latency_baseline=base.latency_ms,
        latency_candidate=cand.latency_ms,
        expected=base.expected or cand.expected,
        output_baseline=base.output,
        output_candidate=cand.output,
        input=base.input or cand.input,
    )


def _score_drop(row: DiffRow) -> float:
    if row.score_baseline is None or row.score_candidate is None:
        return 0.0
    return row.score_baseline - row.score_candidate


def _score_gain(row: DiffRow) -> float:
    return -_score_drop(row)


def _latency_rise(row: DiffRow) -> float:
    if row.latency_baseline is None or row.latency_candidate is None:
        return 0.0
    return row.latency_candidate - row.latency_baseline


def compare(baseline: LoadedFile, candidate: LoadedFile) -> Comparison:
    baseline_ids = set(baseline.order)
    candidate_ids = set(candidate.order)
    matched_ids = [rid for rid in baseline.order if rid in candidate_ids]

    comparison = Comparison(
        baseline_path=baseline.path,
        candidate_path=candidate.path,
        baseline_samples=baseline.count,
        candidate_samples=candidate.count,
        matched=len(matched_ids),
        only_baseline=[rid for rid in baseline.order if rid not in candidate_ids],
        only_candidate=[rid for rid in candidate.order if rid not in baseline_ids],
        baseline_keys=baseline.keys.as_dict(),
        candidate_keys=candidate.keys.as_dict(),
    )

    base_records: List[Record] = []
    cand_records: List[Record] = []
    for record_id in matched_ids:
        base_record = baseline.records[record_id]
        cand_record = candidate.records[record_id]
        base_records.append(base_record)
        cand_records.append(cand_record)
        if base_record.passed and cand_record.passed:
            comparison.both_pass += 1
        elif not base_record.passed and not cand_record.passed:
            comparison.both_fail += 1
        elif base_record.passed and not cand_record.passed:
            comparison.regressions.append(_row(record_id, base_record, cand_record))
        else:
            comparison.improvements.append(_row(record_id, base_record, cand_record))

    comparison.base = summarise(base_records)
    comparison.cand = summarise(cand_records)

    comparison.regressions.sort(key=lambda row: (-_score_drop(row), -_latency_rise(row), row.id))
    comparison.improvements.sort(key=lambda row: (-_score_gain(row), -_latency_rise(row), row.id))

    if baseline.id_source == "row order" or candidate.id_source == "row order":
        comparison.notes.append(
            "no id field found in %s; samples were matched by row order"
            % " and ".join(
                [
                    name
                    for name, loaded in (("baseline", baseline), ("candidate", candidate))
                    if loaded.id_source == "row order"
                ]
            )
        )
    for name, loaded in (("baseline", baseline), ("candidate", candidate)):
        if loaded.score_threshold is not None:
            if loaded.score_fallback_count:
                comparison.notes.append(
                    "%s: %d sample(s) had no usable pass field, so pass = score >= %g"
                    % (name, loaded.score_fallback_count, loaded.score_threshold)
                )
            else:
                comparison.notes.append(
                    "%s: pass = score >= %g (no pass field)" % (name, loaded.score_threshold)
                )
    if comparison.only_baseline or comparison.only_candidate:
        comparison.notes.append(
            "metrics use the %d samples present in both files; %d only in baseline, "
            "%d only in candidate"
            % (
                comparison.matched,
                len(comparison.only_baseline),
                len(comparison.only_candidate),
            )
        )
    return comparison


def gate_failures(
    comparison: Comparison,
    fail_on_regression: bool = False,
    max_drop: Optional[float] = None,
) -> List[str]:
    """Return the reasons the CI gate fails (empty list means it passed)."""
    reasons: List[str] = []
    if fail_on_regression and comparison.regressions:
        reasons.append(
            "%d regression%s (pass -> fail)"
            % (
                len(comparison.regressions),
                "" if len(comparison.regressions) == 1 else "s",
            )
        )
    if max_drop is not None and comparison.delta_pp is not None:
        if comparison.delta_pp < -abs(max_drop):
            reasons.append(
                "accuracy dropped %.2f pp, more than the allowed %.2f pp"
                % (-comparison.delta_pp, abs(max_drop))
            )
    return reasons
