"""McNemar exact test, Wilson intervals and the threshold-inference warning."""

from __future__ import annotations

import json

import pytest

from eval_diff.cli import EXIT_OK, main
from eval_diff.compare import (
    compare,
    mcnemar_exact_p,
    wilson_interval,
)
from eval_diff.records import load_records
from eval_diff.report import render_json, render_markdown, render_table


def pair(write_jsonl, base_records, cand_records):
    base = load_records(write_jsonl(base_records, name="base.jsonl"))
    cand = load_records(write_jsonl(cand_records, name="cand.jsonl"))
    return compare(base, cand)


def outcomes(passes):
    return [{"id": "s%d" % index, "pass": passed} for index, passed in enumerate(passes)]


# ---------------------------------------------------------------- McNemar


def test_mcnemar_no_discordant_pairs():
    assert mcnemar_exact_p(0, 0) is None


def test_mcnemar_all_regressions():
    # b=10, c=0: two-sided p = 2 * (1/2)^10
    assert mcnemar_exact_p(10, 0) == pytest.approx(2.0 / 1024.0)


def test_mcnemar_five_one_sided_is_not_significant():
    assert mcnemar_exact_p(5, 0) == pytest.approx(0.0625)


def test_mcnemar_six_one_sided_is_significant():
    assert mcnemar_exact_p(6, 0) == pytest.approx(0.03125)
    assert mcnemar_exact_p(6, 0) < 0.05


def test_mcnemar_is_symmetric():
    assert mcnemar_exact_p(7, 2) == mcnemar_exact_p(2, 7)


def test_mcnemar_balanced_pairs_p_is_one():
    assert mcnemar_exact_p(3, 2) == pytest.approx(1.0)


def test_mcnemar_never_exceeds_one():
    for b in range(0, 12):
        for c in range(0, 12):
            value = mcnemar_exact_p(b, c)
            assert value is None or 0.0 <= value <= 1.0


# ---------------------------------------------------------------- Wilson


def test_wilson_interval_matches_known_value():
    low, high = wilson_interval(15, 18)
    assert (low, high) == pytest.approx((0.60778, 0.94163), abs=1e-4)


def test_wilson_interval_stays_inside_unit_range():
    low, high = wilson_interval(10, 10)
    assert low > 0.6 and high == pytest.approx(1.0)
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and high < 0.4


def test_wilson_interval_without_samples():
    assert wilson_interval(0, 0) is None


# ---------------------------------------------------------------- comparison


def test_comparison_counts_discordant_pairs(write_jsonl):
    result = pair(
        write_jsonl,
        outcomes([True, True, True, False, False]),
        outcomes([False, False, False, True, True]),
    )
    assert result.significance.b == 3
    assert result.significance.c == 2
    assert result.significance.discordant == 5
    assert result.significance.p_value is not None
    assert result.significance.significant is False


def test_comparison_flags_a_clear_regression_as_significant(write_jsonl):
    result = pair(
        write_jsonl,
        outcomes([True] * 10 + [False] * 2),
        outcomes([False] * 10 + [False] * 2),
    )
    assert result.significance.p_value == pytest.approx(2.0 / 1024.0)
    assert result.significance.significant is True


def test_comparison_without_discordant_pairs_has_no_p_value(write_jsonl):
    result = pair(write_jsonl, outcomes([True, False]), outcomes([True, False]))
    assert result.significance.p_value is None
    assert "nothing to test" in result.significance.verdict


def test_comparison_exposes_wilson_intervals(write_jsonl):
    result = pair(
        write_jsonl,
        outcomes([True, True, False, False]),
        outcomes([True, False, False, False]),
    )
    assert result.baseline_ci is not None and result.candidate_ci is not None
    assert result.baseline_ci[0] < result.base.accuracy < result.baseline_ci[1]


# ---------------------------------------------------------------- reports


def test_table_prints_significance_line(write_jsonl):
    result = pair(write_jsonl, outcomes([True, True, False]), outcomes([False, True, False]))
    text = render_table(result)
    assert "significance  p = 1.0000 (McNemar exact, 1 regression vs 0 improvements)" in text


def test_table_marks_clear_significance(write_jsonl):
    result = pair(write_jsonl, outcomes([True] * 8), outcomes([False] * 8))
    text = render_table(result)
    assert "statistically significant (p < 0.05)" in text


def test_markdown_prints_significance(write_jsonl):
    result = pair(write_jsonl, outcomes([True] * 8), outcomes([False] * 8))
    assert "_Significance: p = 0.0078" in render_markdown(result)


def test_json_carries_significance_and_intervals(write_jsonl):
    result = pair(write_jsonl, outcomes([True] * 8), outcomes([False] * 8))
    payload = json.loads(render_json(result))
    assert payload["significance"]["test"] == "mcnemar-exact-2sided"
    assert payload["significance"]["discordant"]["baseline_pass_candidate_fail"] == 8
    assert payload["significance"]["p_value"] == pytest.approx(0.0078125)
    assert payload["significance"]["significant"] is True
    assert payload["accuracy_ci95"]["method"] == "wilson"
    assert payload["accuracy_ci95"]["baseline"][1] == pytest.approx(1.0)


def test_json_significance_is_null_without_discordant_pairs(write_jsonl):
    result = pair(write_jsonl, outcomes([True, False]), outcomes([True, False]))
    payload = json.loads(render_json(result))
    assert payload["significance"]["p_value"] is None
    assert payload["significance"]["significant"] is False


# ---------------------------------------------------------------- threshold


def test_inferred_threshold_sets_the_flag(write_jsonl):
    loaded = load_records(write_jsonl([{"id": "a", "score": 90}, {"id": "b", "score": 40}]))
    assert loaded.threshold_inferred is True
    assert loaded.score_threshold == 1.0
    assert loaded.score_max == 90.0


def test_explicit_threshold_is_not_inferred(write_jsonl):
    loaded = load_records(write_jsonl([{"id": "a", "score": 0.9}]), pass_threshold=0.8)
    assert loaded.threshold_inferred is False


def test_pass_field_is_not_inferred(write_jsonl):
    loaded = load_records(write_jsonl([{"id": "a", "pass": True, "score": 0.9}]))
    assert loaded.threshold_inferred is False
    assert loaded.score_threshold is None


def test_note_explains_inferred_threshold(write_jsonl):
    result = pair(write_jsonl, [{"id": "a", "score": 90}], [{"id": "a", "score": 90}])
    note = next(note for note in result.notes if "inferred" in note)
    assert "no pass field and no --pass-threshold was given" in note
    assert "score >= 1" in note
    assert "scores run up to 90" in note
    assert "--pass-threshold" in note


def test_cli_warns_on_stderr_when_threshold_is_inferred(write_jsonl, capsys):
    base = write_jsonl([{"id": "a", "score": 0.9}, {"id": "b", "score": 0.1}], name="b.jsonl")
    cand = write_jsonl([{"id": "a", "score": 0.9}, {"id": "b", "score": 0.1}], name="c.jsonl")
    assert main([base, cand]) == EXIT_OK
    captured = capsys.readouterr()
    assert "warning:" in captured.err
    assert "score >= 0.5" in captured.err
    assert "--pass-threshold" in captured.err
    assert "note" in captured.out


def test_cli_is_quiet_when_threshold_is_given(write_jsonl, capsys):
    base = write_jsonl([{"id": "a", "score": 0.9}], name="b.jsonl")
    cand = write_jsonl([{"id": "a", "score": 0.9}], name="c.jsonl")
    assert main([base, cand, "--pass-threshold", "0.8"]) == EXIT_OK
    assert capsys.readouterr().err == ""
