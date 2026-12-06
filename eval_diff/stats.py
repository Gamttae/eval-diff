"""Paired, distribution-free tests for the continuous metrics (latency and cost).

Accuracy has McNemar; the continuous metrics get a matching pair here so the report does
not mix a tested accuracy delta with untested latency and cost deltas.  Everything is
standard library only:

* **Wilcoxon signed-rank** on the per-sample differences, exact when the number of
  non-zero pairs is small enough to enumerate, normal approximation with a tie correction
  above that.
* **Sign test** as a robustness check that only counts which side each pair fell on, so a
  few huge outliers cannot carry it.
* **Hodges-Lehmann** estimate (median of the Walsh averages) as the effect size in the
  metric's own unit, plus a deterministic **paired bootstrap** 95% interval for the mean
  difference.
* **Rank-biserial correlation** and Cohen's d_z as standardised effect sizes.

All tests are two-sided.  A positive difference means the candidate value is larger than
the baseline (slower, or more expensive).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from .formatting import fmt_delta_ms, fmt_delta_usd, fmt_ms, fmt_usd

ALPHA = 0.05

# Above these sizes the exact enumeration is replaced by its asymptotic counterpart.
EXACT_WILCOXON_MAX_N = 25
EXACT_SIGN_MAX_N = 500
HODGES_LEHMANN_MAX_N = 400

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_CONFIDENCE = 0.95
BOOTSTRAP_SEED = 20240517


def _clean(values: Sequence[Optional[float]]) -> List[float]:
    return [float(value) for value in values if value is not None]


def median(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / float(len(values))


def _sample_sd(values: Sequence[float]) -> Optional[float]:
    if len(values) < 2:
        return None
    centre = sum(values) / float(len(values))
    variance = sum((value - centre) ** 2 for value in values) / float(len(values) - 1)
    return math.sqrt(variance)


def _two_sided_normal_p(z: float) -> float:
    """Two-sided p-value of a standard normal statistic (``erfc`` avoids a table)."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def average_ranks(values: Sequence[float]) -> List[float]:
    """Ranks 1..n, with tied values sharing the average of their ranks."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start
        while end + 1 < len(order) and values[order[end + 1]] == values[order[start]]:
            end += 1
        shared = (start + end) / 2.0 + 1.0
        for position in range(start, end + 1):
            ranks[order[position]] = shared
        start = end + 1
    return ranks


def _tie_correction(ranks: Sequence[float]) -> float:
    counts: Dict[float, int] = {}
    for rank in ranks:
        counts[rank] = counts.get(rank, 0) + 1
    return sum(count**3 - count for count in counts.values()) / 48.0


def _exact_signed_rank_p(ranks: Sequence[float], target: float) -> float:
    """Exact two-sided p from the null distribution of the positive rank sum.

    Ranks are doubled so the half-integer average ranks stay integral; the distribution of
    the sum of a random subset of the ranks is then built by dynamic programming over a
    dictionary of ``sum -> number of subsets``, which handles ties without a special case.
    """
    doubled = [int(round(rank * 2)) for rank in ranks]
    counts: Dict[int, int] = {0: 1}
    for weight in doubled:
        updated = dict(counts)
        for total, ways in counts.items():
            updated[total + weight] = updated.get(total + weight, 0) + ways
        counts = updated
    limit = int(round(target * 2))
    tail = sum(ways for total, ways in counts.items() if total <= limit)
    return min(1.0, 2.0 * tail / float(2 ** len(doubled)))


def wilcoxon_signed_rank(
    diffs: Sequence[float], alpha: float = ALPHA
) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
    """Two-sided Wilcoxon signed-rank test on paired differences.

    Returns ``(w_plus, w_minus, p_value, method)``.  Zero differences are dropped, as the
    standard test does; the caller reports how many there were.  ``p_value`` is ``None``
    when no pair differs.
    """
    non_zero = [value for value in _clean(diffs) if value != 0.0]
    if not non_zero:
        return None, None, None, ""
    ranks = average_ranks([abs(value) for value in non_zero])
    w_plus = sum(rank for rank, value in zip(ranks, non_zero) if value > 0)
    w_minus = sum(rank for rank, value in zip(ranks, non_zero) if value < 0)
    count = len(non_zero)
    if count <= EXACT_WILCOXON_MAX_N:
        p_value = _exact_signed_rank_p(ranks, min(w_plus, w_minus))
        method = "exact"
    else:
        centre = count * (count + 1) / 4.0
        variance = count * (count + 1) * (2 * count + 1) / 24.0 - _tie_correction(ranks)
        if variance <= 0:
            return w_plus, w_minus, None, ""
        z = (abs(w_plus - centre) - 0.5) / math.sqrt(variance)
        p_value = _two_sided_normal_p(z)
        method = "normal approximation"
    return w_plus, w_minus, min(1.0, p_value), method


def sign_test(diffs: Sequence[float]) -> Tuple[Optional[float], int, int, int, str]:
    """Two-sided sign test. Returns ``(p_value, positive, negative, zeros, method)``."""
    cleaned = _clean(diffs)
    positive = sum(1 for value in cleaned if value > 0)
    negative = sum(1 for value in cleaned if value < 0)
    zeros = len(cleaned) - positive - negative
    count = positive + negative
    if count == 0:
        return None, positive, negative, zeros, ""
    if count <= EXACT_SIGN_MAX_N:
        k = min(positive, negative)
        tail = sum(math.comb(count, index) for index in range(k + 1))
        return min(1.0, 2.0 * tail / float(2**count)), positive, negative, zeros, "exact"
    z = (abs(positive - negative) - 1.0) / math.sqrt(count)
    return min(1.0, _two_sided_normal_p(z)), positive, negative, zeros, "normal approximation"


def hodges_lehmann(diffs: Sequence[float]) -> Optional[float]:
    """Median of the Walsh averages ``(d_i + d_j) / 2`` for ``i <= j``.

    This is the shift estimate that goes with the signed-rank test.  For very large paired
    sets the quadratic Walsh set is skipped in favour of the plain median difference.
    """
    cleaned = _clean(diffs)
    if not cleaned:
        return None
    if len(cleaned) > HODGES_LEHMANN_MAX_N:
        return median(cleaned)
    walsh = [
        (cleaned[first] + cleaned[second]) / 2.0
        for first in range(len(cleaned))
        for second in range(first, len(cleaned))
    ]
    return median(walsh)


def bootstrap_mean_ci(
    diffs: Sequence[float],
    resamples: int = BOOTSTRAP_RESAMPLES,
    confidence: float = BOOTSTRAP_CONFIDENCE,
    seed: int = BOOTSTRAP_SEED,
) -> Optional[Tuple[float, float]]:
    """Percentile bootstrap interval for the mean paired difference.

    The RNG is seeded so the same input always produces the same interval: a CI that moves
    between two runs on the same data would be worse than no CI in a CI log.
    """
    cleaned = _clean(diffs)
    if len(cleaned) < 2 or resamples <= 0:
        return None
    generator = random.Random(seed)
    count = len(cleaned)
    means: List[float] = []
    for _ in range(resamples):
        total = 0.0
        for _ in range(count):
            total += cleaned[generator.randrange(count)]
        means.append(total / float(count))
    means.sort()

    def quantile(q: float) -> float:
        position = (len(means) - 1) * q
        lower = int(position)
        upper = min(lower + 1, len(means) - 1)
        fraction = position - lower
        return means[lower] + (means[upper] - means[lower]) * fraction

    tail = (1.0 - confidence) / 2.0
    return (quantile(tail), quantile(1.0 - tail))


def rank_biserial(w_plus: Optional[float], w_minus: Optional[float]) -> Optional[float]:
    if w_plus is None or w_minus is None:
        return None
    total = w_plus + w_minus
    if total <= 0:
        return None
    return (w_plus - w_minus) / total


def cohens_dz(diffs: Sequence[float]) -> Optional[float]:
    """Cohen's d_z: mean paired difference over its standard deviation."""
    cleaned = _clean(diffs)
    spread = _sample_sd(cleaned)
    centre = mean(cleaned)
    if spread is None or centre is None or spread == 0:
        return None
    return centre / spread


def describe_effect(value: Optional[float]) -> str:
    """Conventional magnitude label for a rank-biserial correlation."""
    if value is None:
        return "n/a"
    size = abs(value)
    if size < 0.1:
        return "negligible"
    if size < 0.3:
        return "small"
    if size < 0.5:
        return "medium"
    return "large"


def format_p_value(value: float) -> str:
    if value < 0.0001:
        return "< 0.0001"
    return "%.4f" % value


def _fmt(value: Optional[float], unit: str, signed: bool = True) -> str:
    if value is None:
        return "n/a"
    if unit == "ms":
        return fmt_delta_ms(value) if signed else fmt_ms(value)
    return fmt_delta_usd(value) if signed else fmt_usd(value)


@dataclass
class ContinuousTest:
    """Result of the paired tests on one continuous metric."""

    label: str = ""
    unit: str = "ms"
    alpha: float = ALPHA

    n: int = 0
    mean_diff: Optional[float] = None
    median_diff: Optional[float] = None
    hl: Optional[float] = None
    ci95: Optional[Tuple[float, float]] = None

    w_plus: Optional[float] = None
    w_minus: Optional[float] = None
    p_value: Optional[float] = None
    p_method: str = ""

    sign_p: Optional[float] = None
    sign_positive: int = 0
    sign_negative: int = 0
    zeros: int = 0

    rank_biserial: Optional[float] = None
    cohens_dz: Optional[float] = None

    def as_dict(self) -> Dict[str, object]:
        return {
            "label": self.label,
            "unit": self.unit,
            "n": self.n,
            "mean_diff": self.mean_diff,
            "median_diff": self.median_diff,
            "hodges_lehmann": self.hl,
            "bootstrap_ci95": (
                None
                if self.ci95 is None
                else {
                    "method": "paired-percentile-bootstrap",
                    "resamples": BOOTSTRAP_RESAMPLES,
                    "seed": BOOTSTRAP_SEED,
                    "low": self.ci95[0],
                    "high": self.ci95[1],
                }
            ),
            "wilcoxon_signed_rank": {
                "p_value": self.p_value,
                "method": self.p_method or None,
                "w_plus": self.w_plus,
                "w_minus": self.w_minus,
                "alpha": self.alpha,
            },
            "sign_test": {
                "p_value": self.sign_p,
                "positive": self.sign_positive,
                "negative": self.sign_negative,
                "zeros": self.zeros,
            },
            "effect_size": {
                "rank_biserial": self.rank_biserial,
                "cohens_dz": self.cohens_dz,
                "magnitude": describe_effect(self.rank_biserial),
            },
            "significant": self.significant,
            "verdict": self.verdict,
        }

    @property
    def significant(self) -> bool:
        return self.p_value is not None and self.p_value < self.alpha

    @property
    def verdict(self) -> str:
        if self.n < 2:
            return "too few paired samples to test"
        if self.p_value is None:
            return "every paired difference is zero, so there is nothing to test"
        if self.significant:
            return "statistically significant (p < %g)" % self.alpha
        if self.sign_p is not None and self.sign_p < self.alpha:
            return "not significant on the signed-rank test, but the sign test is (p < %g)" % (
                self.alpha
            )
        return "not significant (p >= %g)" % self.alpha

    def summary(self) -> str:
        """One line for the table and the Markdown report."""
        if self.n == 0:
            return "no paired samples"
        if self.n < 2:
            return "n = 1 paired sample, too few to test"
        parts = [
            "n = %d paired" % self.n,
            "median %s" % _fmt(self.median_diff, self.unit),
            "Hodges-Lehmann %s" % _fmt(self.hl, self.unit),
        ]
        if self.ci95 is not None:
            parts.append(
                "bootstrap 95%% CI %s to %s"
                % (_fmt(self.ci95[0], self.unit), _fmt(self.ci95[1], self.unit))
            )
        if self.p_value is None:
            parts.append("Wilcoxon signed-rank p = n/a (all differences are zero)")
        else:
            parts.append(
                "Wilcoxon signed-rank p = %s (%s)" % (format_p_value(self.p_value), self.p_method)
            )
        if self.sign_p is not None:
            parts.append(
                "sign test p = %s (%d up, %d down)"
                % (format_p_value(self.sign_p), self.sign_positive, self.sign_negative)
            )
        parts.append(self.verdict)
        if self.rank_biserial is not None:
            parts.append(
                "rank-biserial r = %+.2f (%s)"
                % (self.rank_biserial, describe_effect(self.rank_biserial))
            )
        return "; ".join(parts)


def continuous_test(
    diffs: Sequence[Optional[float]], label: str, unit: str, alpha: float = ALPHA
) -> ContinuousTest:
    """Run every paired test on ``candidate - baseline`` differences."""
    cleaned = _clean(diffs)
    test = ContinuousTest(label=label, unit=unit, alpha=alpha, n=len(cleaned))
    if not cleaned:
        return test
    test.mean_diff = mean(cleaned)
    test.median_diff = median(cleaned)
    test.hl = hodges_lehmann(cleaned)
    test.ci95 = bootstrap_mean_ci(cleaned)
    if len(cleaned) >= 2:
        test.w_plus, test.w_minus, test.p_value, test.p_method = wilcoxon_signed_rank(
            cleaned, alpha=alpha
        )
        test.sign_p, test.sign_positive, test.sign_negative, test.zeros, _ = sign_test(cleaned)
    test.rank_biserial = rank_biserial(test.w_plus, test.w_minus)
    test.cohens_dz = cohens_dz(cleaned)
    return test
