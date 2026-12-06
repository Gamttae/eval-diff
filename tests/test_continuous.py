"""Paired signed-rank, sign test, Hodges-Lehmann, bootstrap CI and their report hooks."""

from __future__ import annotations

import json

import pytest

from eval_diff.compare import compare
from eval_diff.records import load_records
from eval_diff.report import render_json, render_markdown, render_table
from eval_diff.stats import (
    bootstrap_mean_ci,
    cohens_dz,
    continuous_test,
    describe_effect,
    hodges_lehmann,
    mean,
    median,
    rank_biserial,
    sign_test,
    wilcoxon_signed_rank,
)


def pair(write_jsonl, base_records, cand_records):
    base = load_records(write_jsonl(base_records, name="base.jsonl"))
    cand = load_records(write_jsonl(cand_records, name="cand.jsonl"))
    return compare(base, cand)


def timed(passes, latencies, costs=None):
    records = []
    for index, (passed, latency) in enumerate(zip(passes, latencies)):
        record = {"id": "s%d" % index, "pass": passed, "latency_ms": latency}
        if costs is not None:
            record["cost"] = costs[index]
        records.append(record)
    return records


# ---------------------------------------------------------------- helpers


def test_median_handles_even_and_odd_counts():
    assert median([3.0, 1.0, 2.0]) == pytest.approx(2.0)
    assert median([4.0, 1.0, 3.0, 2.0]) == pytest.approx(2.5)
    assert median([]) is None


def test_mean_of_empty_is_none():
    assert mean([]) is None
    assert mean([1.0, 2.0]) == pytest.approx(1.5)


# ---------------------------------------------------------------- Wilcoxon


def test_wilcoxon_all_positive_is_two_over_two_to_the_n():
    _, _, p_value, method = wilcoxon_signed_rank([1.0] * 8)
    assert p_value == pytest.approx(2.0 / 256.0)
    assert method == "exact"


def test_wilcoxon_balanced_signs_has_p_one():
    w_plus, w_minus, p_value, method = wilcoxon_signed_rank([1.0, -1.0, 2.0, -2.0])
    assert (w_plus, w_minus) == (5.0, 5.0)
    assert p_value == pytest.approx(1.0)
    assert method == "exact"


def test_wilcoxon_ties_use_average_ranks():
    w_plus, w_minus, p_value, method = wilcoxon_signed_rank([1.0, 1.0, 1.0, -1.0, -1.0])
    assert (w_plus, w_minus) == (9.0, 6.0)
    assert p_value == pytest.approx(1.0)


def test_wilcoxon_drops_zero_differences():
    _, _, p_value, _ = wilcoxon_signed_rank([0.0, 0.0, 5.0, 5.0])
    assert p_value == pytest.approx(0.5)


def test_wilcoxon_without_non_zero_differences():
    assert wilcoxon_signed_rank([0.0, 0.0])[2] is None


def test_wilcoxon_with_no_samples():
    assert wilcoxon_signed_rank([])[2] is None


def test_wilcoxon_switches_to_normal_approximation_above_25_pairs():
    _, _, p_value, method = wilcoxon_signed_rank([1.0] * 30)
    assert method == "normal approximation"
    assert p_value < 0.0001


def test_wilcoxon_is_symmetric_under_sign_flip():
    first = wilcoxon_signed_rank([1.0, 4.0, 9.0, 16.0, 2.0, 3.0])[2]
    second = wilcoxon_signed_rank([-1.0, -4.0, -9.0, -16.0, -2.0, -3.0])[2]
    assert first == pytest.approx(second)


# ---------------------------------------------------------------- sign test


def test_sign_test_known_exact_value():
    p_value, positive, negative, zeros, method = sign_test([1.0] * 9 + [-1.0])
    assert (positive, negative, zeros) == (9, 1, 0)
    assert p_value == pytest.approx(2.0 * 11 / 1024.0)
    assert method == "exact"


def test_sign_test_counts_zeros_separately():
    p_value, positive, negative, zeros, _ = sign_test([1.0, -1.0, 0.0, 0.0])
    assert (positive, negative, zeros) == (1, 1, 2)
    assert p_value == pytest.approx(1.0)


def test_sign_test_without_non_zero_pairs():
    assert sign_test([0.0, 0.0])[0] is None


def test_sign_test_large_sample_uses_normal_approximation():
    diffs = [1.0] * 400 + [-1.0] * 200
    p_value, _, _, _, method = sign_test(diffs)
    assert method == "normal approximation"
    assert p_value < 0.0001


# ---------------------------------------------------------------- effect size


def test_hodges_lehmann_is_the_median_walsh_average():
    assert hodges_lehmann([1.0, 2.0, 3.0, 4.0]) == pytest.approx(2.5)


def test_hodges_lehmann_of_a_constant_shift():
    assert hodges_lehmann([7.0, 7.0, 7.0]) == pytest.approx(7.0)


def test_hodges_lehmann_without_samples():
    assert hodges_lehmann([]) is None


def test_rank_biserial_extremes():
    assert rank_biserial(6.0, 0.0) == pytest.approx(1.0)
    assert rank_biserial(0.0, 6.0) == pytest.approx(-1.0)
    assert rank_biserial(0.0, 0.0) is None


def test_cohens_dz_is_none_without_spread():
    assert cohens_dz([1.0, 1.0, 1.0]) is None
    assert cohens_dz([1.0]) is None


def test_cohens_dz_of_balanced_pairs_is_zero():
    assert cohens_dz([1.0, -1.0, 1.0, -1.0]) == pytest.approx(0.0)


def test_effect_magnitude_labels():
    assert describe_effect(0.05) == "negligible"
    assert describe_effect(-0.2) == "small"
    assert describe_effect(0.4) == "medium"
    assert describe_effect(-0.8) == "large"
    assert describe_effect(None) == "n/a"


# ---------------------------------------------------------------- bootstrap


def test_bootstrap_ci_is_deterministic():
    diffs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert bootstrap_mean_ci(diffs) == bootstrap_mean_ci(diffs)


def test_bootstrap_ci_brackets_the_mean():
    diffs = [-1.0, 0.5, 2.0, 3.5, 4.0, 8.0, 9.5, 10.0]
    low, high = bootstrap_mean_ci(diffs, resamples=500)
    assert low < mean(diffs) < high


def test_bootstrap_ci_needs_two_samples():
    assert bootstrap_mean_ci([1.0]) is None
    assert bootstrap_mean_ci([]) is None


# ---------------------------------------------------------------- comparison


def test_comparison_pairs_latency_and_cost(write_jsonl):
    result = pair(
        write_jsonl,
        timed([True] * 4, [100, 200, 300, 400], [0.01, 0.02, 0.03, 0.04]),
        timed([True] * 4, [110, 220, 330, 440], [0.02, 0.04, 0.06, 0.08]),
    )
    assert result.latency_test.n == 4
    assert result.latency_test.mean_diff == pytest.approx(25.0)
    assert result.cost_test.n == 4
    assert result.cost_test.mean_diff == pytest.approx(0.025)


def test_comparison_skips_pairs_missing_either_side(write_jsonl):
    base = [
        {"id": "a", "pass": True, "latency_ms": 100, "cost": 0.01},
        {"id": "b", "pass": True, "latency_ms": 200},
        {"id": "c", "pass": True},
    ]
    cand = [
        {"id": "a", "pass": True, "latency_ms": 120, "cost": 0.03},
        {"id": "b", "pass": True, "cost": 0.02},
        {"id": "c", "pass": True, "latency_ms": 500, "cost": 0.05},
    ]
    result = pair(write_jsonl, base, cand)
    assert result.latency_test.n == 1
    assert result.cost_test.n == 1


def test_comparison_flags_a_significant_latency_regression(write_jsonl):
    result = pair(
        write_jsonl,
        timed([True] * 8, [100] * 8),
        timed([True] * 8, [130] * 8),
    )
    assert result.latency_test.p_value is not None
    assert result.latency_test.significant is True
    assert result.latency_test.hl == pytest.approx(30.0)
    assert result.latency_test.rank_biserial == pytest.approx(1.0)


def test_comparison_without_latency_has_no_paired_test(write_jsonl):
    base = [{"id": "s0", "pass": True}, {"id": "s1", "pass": False}]
    result = pair(write_jsonl, base, base)
    assert result.latency_test.n == 0
    assert result.cost_test.n == 0
    assert result.latency_test.summary() == "no paired samples"


# ---------------------------------------------------------------- reports


def test_table_prints_paired_latency_and_cost(write_jsonl):
    result = pair(
        write_jsonl,
        timed([True] * 8, [100] * 8, [0.01] * 8),
        timed([True] * 8, [130] * 8, [0.02] * 8),
    )
    text = render_table(result)
    assert "latency   n = 8 paired" in text
    assert "Wilcoxon signed-rank p = 0.0078 (exact)" in text
    assert "cost      n = 8 paired" in text
    assert "statistically significant (p < 0.05)" in text


def test_table_omits_paired_lines_without_continuous_metrics(write_jsonl):
    base = [{"id": "s0", "pass": True}]
    text = render_table(pair(write_jsonl, base, base))
    assert "Wilcoxon" not in text
    assert "no paired samples" not in text


def test_markdown_prints_paired_tests(write_jsonl):
    result = pair(
        write_jsonl,
        timed([True] * 8, [100] * 8, [0.01] * 8),
        timed([True] * 8, [130] * 8, [0.02] * 8),
    )
    text = render_markdown(result)
    assert "_Paired latency: n = 8 paired" in text
    assert "_Paired cost: n = 8 paired" in text
    assert "rank-biserial r = +1.00 (large)" in text


def test_json_carries_paired_tests(write_jsonl):
    result = pair(
        write_jsonl,
        timed([True] * 8, [100, 110, 120, 130, 140, 150, 160, 170], [0.01] * 8),
        timed([True] * 8, [130, 145, 150, 165, 170, 185, 190, 205], [0.02] * 8),
    )
    payload = json.loads(render_json(result))
    latency = payload["paired_tests"]["latency"]
    assert latency["n"] == 8
    assert latency["hodges_lehmann"] == pytest.approx(32.5)
    assert latency["wilcoxon_signed_rank"]["p_value"] == pytest.approx(0.0078125)
    assert latency["wilcoxon_signed_rank"]["method"] == "exact"
    assert latency["sign_test"]["positive"] == 8
    assert latency["bootstrap_ci95"]["low"] < latency["bootstrap_ci95"]["high"]
    assert latency["effect_size"]["rank_biserial"] == pytest.approx(1.0)
    assert latency["effect_size"]["magnitude"] == "large"
    assert latency["significant"] is True
    assert payload["paired_tests"]["cost"]["unit"] == "usd"


def test_json_paired_tests_are_empty_but_present_without_metrics(write_jsonl):
    base = [{"id": "s0", "pass": True}]
    payload = json.loads(render_json(pair(write_jsonl, base, base)))
    assert payload["paired_tests"]["latency"]["n"] == 0
    assert payload["paired_tests"]["latency"]["verdict"] == "too few paired samples to test"


def test_summary_reports_a_single_pair_as_untestable():
    test = continuous_test([5.0], label="latency", unit="ms")
    assert test.n == 1
    assert "too few" in test.summary()
    assert test.p_value is None


def test_summary_explains_all_zero_differences():
    test = continuous_test([0.0, 0.0, 0.0], label="latency", unit="ms")
    assert "nothing to test" in test.verdict


def test_summary_surfaces_a_disagreeing_sign_test():
    diffs = [1.0] * 6 + [0.001] * 6 + [-0.001]
    test = continuous_test(diffs, label="latency", unit="ms")
    text = test.summary()
    assert "sign test p =" in text
