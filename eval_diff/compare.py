"""Compare two loaded runs and compute the numbers eval-diff reports."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .records import LoadedFile, Record
from .stats import ContinuousTest, continuous_test

ALPHA = 0.05
Z_95 = 1.959963984540054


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


def wilson_interval(successes: int, samples: int, z: float = Z_95) -> Optional[Tuple[float, float]]:
    """Wilson score interval for a binomial proportion, or ``None`` without samples.

    Unlike the textbook normal interval it stays inside ``[0, 1]`` and still says something
    useful at 100% or 0% accuracy, which is the usual state of a small eval set.
    """
    if samples <= 0:
        return None
    p = successes / float(samples)
    denominator = 1.0 + z * z / samples
    centre = (p + z * z / (2.0 * samples)) / denominator
    margin = z * math.sqrt(p * (1.0 - p) / samples + z * z / (4.0 * samples * samples))
    margin /= denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def mcnemar_exact_p(b: int, c: int) -> Optional[float]:
    """Two-sided exact McNemar p-value from the two discordant pair counts.

    ``b`` is baseline-pass/candidate-fail and ``c`` is baseline-fail/candidate-pass.  Under
    the null hypothesis the discordant pairs split 50/50, so the two-sided p-value is
    ``2 * P(X <= min(b, c))`` for ``X ~ Binomial(b + c, 1/2)``, computed exactly with
    ``math.comb`` instead of a chi-square approximation that breaks down below ~25 pairs.
    Returns ``None`` when there is no discordant pair (nothing to test).
    """
    total = b + c
    if total <= 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(total, index) for index in range(k + 1))
    return min(1.0, 2.0 * tail / float(2**total))


@dataclass
class Significance:
    """McNemar exact test on the paired pass/fail outcomes of the matched samples."""

    b: int = 0
    c: int = 0
    p_value: Optional[float] = None
    alpha: float = ALPHA

    @property
    def discordant(self) -> int:
        return self.b + self.c

    @property
    def significant(self) -> bool:
        return self.p_value is not None and self.p_value < self.alpha

    @property
    def verdict(self) -> str:
        if self.p_value is None:
            return "no discordant pairs, so there is nothing to test"
        if self.significant:
            return "statistically significant (p < %g)" % self.alpha
        return "not significant (p >= %g)" % self.alpha

    def summary(self) -> str:
        """One line for the table and the Markdown report."""
        if self.p_value is None:
            return "p = n/a (McNemar exact, no discordant pairs); no difference to test"
        text = "p = %s (McNemar exact, %d regression%s vs %d improvement%s); %s" % (
            format_p_value(self.p_value),
            self.b,
            "" if self.b == 1 else "s",
            self.c,
            "" if self.c == 1 else "s",
            self.verdict,
        )
        if not self.significant and 0 < self.discordant < 6:
            text += "; only %d discordant pair%s, too few to reach p < %g" % (
                self.discordant,
                "" if self.discordant == 1 else "s",
                self.alpha,
            )
        return text


def format_p_value(value: float) -> str:
    if value < 0.0001:
        return "< 0.0001"
    return "%.4f" % value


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
    cost_baseline: Optional[float] = None
    cost_candidate: Optional[float] = None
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
    significance: Significance = field(default_factory=Significance)
    latency_test: ContinuousTest = field(
        default_factory=lambda: ContinuousTest(label="latency", unit="ms")
    )
    cost_test: ContinuousTest = field(
        default_factory=lambda: ContinuousTest(label="cost", unit="usd")
    )
    baseline_ci: Optional[Tuple[float, float]] = None
    candidate_ci: Optional[Tuple[float, float]] = None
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
        cost_baseline=base.cost,
        cost_candidate=cand.cost,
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
    comparison.baseline_ci = wilson_interval(comparison.base.passed, comparison.base.samples)
    comparison.candidate_ci = wilson_interval(comparison.cand.passed, comparison.cand.samples)
    comparison.significance = Significance(
        b=len(comparison.regressions),
        c=len(comparison.improvements),
        p_value=mcnemar_exact_p(len(comparison.regressions), len(comparison.improvements)),
    )
    comparison.latency_test = continuous_test(
        [
            cand_record.latency_ms - base_record.latency_ms
            for base_record, cand_record in zip(base_records, cand_records)
            if base_record.latency_ms is not None and cand_record.latency_ms is not None
        ],
        label="latency",
        unit="ms",
    )
    comparison.cost_test = continuous_test(
        [
            cand_record.cost - base_record.cost
            for base_record, cand_record in zip(base_records, cand_records)
            if base_record.cost is not None and cand_record.cost is not None
        ],
        label="cost",
        unit="usd",
    )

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
        if loaded.score_threshold is None:
            continue
        if loaded.threshold_inferred:
            range_note = ""
            if loaded.score_max is not None:
                range_note = " (scores run up to %g)" % loaded.score_max
            if loaded.keys.passed is None:
                lead = "%s: no pass field and no --pass-threshold was given" % name
            else:
                lead = (
                    "%s: %d sample(s) had no usable pass field and no --pass-threshold was given"
                    % (name, loaded.score_fallback_count)
                )
            comparison.notes.append(
                "%s, so pass was inferred as score >= %g%s; pass --pass-threshold to "
                "choose the cut yourself" % (lead, loaded.score_threshold, range_note)
            )
        elif loaded.score_fallback_count:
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
