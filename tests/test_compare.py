import pytest

from eval_diff.compare import compare, gate_failures, percentile, summarise
from eval_diff.records import load_records


def pair(write_jsonl, baseline, candidate):
    return (
        load_records(write_jsonl(baseline, name="baseline.jsonl")),
        load_records(write_jsonl(candidate, name="candidate.jsonl")),
    )


class TestPercentile:
    def test_empty(self):
        assert percentile([], 50) is None

    def test_single(self):
        assert percentile([7], 95) == 7

    def test_median_interpolates(self):
        assert percentile([10, 20, 30, 40], 50) == 25

    def test_p95_interpolates(self):
        assert percentile([10, 20, 30, 40], 95) == pytest.approx(38.5)

    def test_extremes(self):
        values = [3, 1, 2]
        assert percentile(values, 0) == 1
        assert percentile(values, 100) == 3


class TestSummarise:
    def test_counts_and_accuracy(self, simple_records, write_jsonl):
        loaded = load_records(write_jsonl(simple_records))
        stats = summarise(list(loaded.records.values()))
        assert stats.samples == 4
        assert stats.passed == 2
        assert stats.failed == 2
        assert stats.accuracy == 0.5

    def test_latency_stats(self, simple_records, write_jsonl):
        loaded = load_records(write_jsonl(simple_records))
        stats = summarise(list(loaded.records.values()))
        assert stats.latency_samples == 4
        assert stats.latency_mean == 250
        assert stats.latency_p50 == 250
        assert stats.latency_p95 == pytest.approx(385)

    def test_cost_totals(self, simple_records, write_jsonl):
        loaded = load_records(write_jsonl(simple_records))
        stats = summarise(list(loaded.records.values()))
        assert stats.cost_total == pytest.approx(0.1)
        assert stats.cost_mean == pytest.approx(0.025)

    def test_token_totals(self, simple_records, write_jsonl):
        loaded = load_records(write_jsonl(simple_records))
        stats = summarise(list(loaded.records.values()))
        assert stats.tokens_total == 100
        assert stats.tokens_mean == 25

    def test_empty_run(self):
        stats = summarise([])
        assert stats.samples == 0
        assert stats.accuracy is None
        assert stats.latency_p50 is None
        assert stats.cost_total is None

    def test_missing_latency_is_skipped(self, write_jsonl):
        loaded = load_records(
            write_jsonl([{"id": "a", "pass": True, "latency_ms": 10}, {"id": "b", "pass": True}])
        )
        stats = summarise(list(loaded.records.values()))
        assert stats.latency_samples == 1
        assert stats.latency_p50 == 10


class TestCompare:
    def test_classifies_every_outcome(self, write_jsonl):
        baseline = [
            {"id": "keep", "pass": True},
            {"id": "regress", "pass": True},
            {"id": "improve", "pass": False},
            {"id": "fail", "pass": False},
        ]
        candidate = [
            {"id": "keep", "pass": True},
            {"id": "regress", "pass": False},
            {"id": "improve", "pass": True},
            {"id": "fail", "pass": False},
        ]
        base, cand = pair(write_jsonl, baseline, candidate)
        result = compare(base, cand)
        assert result.matched == 4
        assert [row.id for row in result.regressions] == ["regress"]
        assert [row.id for row in result.improvements] == ["improve"]
        assert result.both_pass == 1
        assert result.both_fail == 1
        assert result.base.accuracy == 0.5
        assert result.cand.accuracy == 0.5

    def test_delta_pp(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}, {"id": "b", "pass": False}],
            [{"id": "a", "pass": True}, {"id": "b", "pass": True}],
        )
        result = compare(base, cand)
        assert result.delta_pp == pytest.approx(50.0)

    def test_metrics_use_only_matched_samples(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}, {"id": "b", "pass": True}],
            [{"id": "b", "pass": False}, {"id": "c", "pass": True}],
        )
        result = compare(base, cand)
        assert result.matched == 1
        assert result.only_baseline == ["a"]
        assert result.only_candidate == ["c"]
        assert result.base.accuracy == 1.0
        assert result.cand.accuracy == 0.0
        assert any("present in both files" in note for note in result.notes)

    def test_no_overlapping_ids(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}],
            [{"id": "b", "pass": True}],
        )
        result = compare(base, cand)
        assert result.matched == 0
        assert result.base.accuracy is None
        assert result.delta_pp is None

    def test_regressions_sorted_by_score_drop(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [
                {"id": "small", "pass": True, "score": 1.0},
                {"id": "big", "pass": True, "score": 1.0},
            ],
            [
                {"id": "small", "pass": False, "score": 0.6},
                {"id": "big", "pass": False, "score": 0.0},
            ],
        )
        result = compare(base, cand)
        assert [row.id for row in result.regressions] == ["big", "small"]

    def test_regressions_fall_back_to_latency(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [
                {"id": "a", "pass": True, "latency_ms": 100},
                {"id": "b", "pass": True, "latency_ms": 100},
            ],
            [
                {"id": "a", "pass": False, "latency_ms": 120},
                {"id": "b", "pass": False, "latency_ms": 400},
            ],
        )
        result = compare(base, cand)
        assert [row.id for row in result.regressions] == ["b", "a"]

    def test_improvements_sorted_by_gain(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [
                {"id": "small", "pass": False, "score": 0.4},
                {"id": "big", "pass": False, "score": 0.0},
            ],
            [
                {"id": "small", "pass": True, "score": 0.7},
                {"id": "big", "pass": True, "score": 1.0},
            ],
        )
        result = compare(base, cand)
        assert [row.id for row in result.improvements] == ["big", "small"]

    def test_rows_carry_comparison_material(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [
                {
                    "id": "a",
                    "pass": True,
                    "score": 1.0,
                    "latency_ms": 100,
                    "expected": "Paris",
                    "output": "Paris",
                    "input": "capital of France?",
                }
            ],
            [
                {
                    "id": "a",
                    "pass": False,
                    "score": 0.0,
                    "latency_ms": 300,
                    "expected": "Paris",
                    "output": "Lyon",
                }
            ],
        )
        row = compare(base, cand).regressions[0]
        assert row.expected == "Paris"
        assert row.output_baseline == "Paris"
        assert row.output_candidate == "Lyon"
        assert row.latency_baseline == 100
        assert row.latency_candidate == 300
        assert row.input == "capital of France?"

    def test_expected_falls_back_to_candidate(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True, "output": "x"}],
            [{"id": "a", "pass": False, "output": "y", "expected": "z"}],
        )
        assert compare(base, cand).regressions[0].expected == "z"

    def test_notes_row_order_matching(self, write_jsonl):
        text = [{"pass": True}, {"pass": False}]
        base = load_records(write_jsonl(text, name="b.jsonl"))
        cand = load_records(write_jsonl(text, name="c.jsonl"))
        result = compare(base, cand)
        assert result.matched == 2
        assert any("row order" in note for note in result.notes)

    def test_notes_score_threshold(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "score": 0.9}],
            [{"id": "a", "score": 0.9}],
        )
        result = compare(base, cand)
        assert any("pass was inferred as score >= 0.5" in note for note in result.notes)

    def test_notes_score_fallback(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True, "score": 1.0}, {"id": "b", "score": 0.9}],
            [{"id": "a", "pass": True, "score": 1.0}, {"id": "b", "score": 0.9}],
        )
        result = compare(base, cand)
        assert any("no usable pass field" in note for note in result.notes)
        assert result.both_pass == 2

    def test_detected_keys_are_exposed(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "passed": True}],
            [{"id": "a", "passed": True}],
        )
        result = compare(base, cand)
        assert result.baseline_keys["passed"] == "passed"
        assert result.candidate_keys["id"] == "id"

    def test_latency_direction(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True, "latency_ms": 100}],
            [{"id": "a", "pass": True, "latency_ms": 200}],
        )
        result = compare(base, cand)
        assert result.base.latency_p50 == 100
        assert result.cand.latency_p50 == 200


class TestGate:
    def test_passes_without_flags(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}],
            [{"id": "a", "pass": False}],
        )
        assert gate_failures(compare(base, cand)) == []

    def test_fails_on_regression(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}],
            [{"id": "a", "pass": False}],
        )
        reasons = gate_failures(compare(base, cand), fail_on_regression=True)
        assert len(reasons) == 1
        assert "1 regression" in reasons[0]

    def test_regression_reason_plural(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}, {"id": "b", "pass": True}],
            [{"id": "a", "pass": False}, {"id": "b", "pass": False}],
        )
        assert "2 regressions" in gate_failures(compare(base, cand), True)[0]

    def test_no_regression_passes(self, write_jsonl):
        base, cand = pair(write_jsonl, [{"id": "a", "pass": True}], [{"id": "a", "pass": True}])
        assert gate_failures(compare(base, cand), fail_on_regression=True) == []

    def test_max_drop_fails(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}, {"id": "b", "pass": True}],
            [{"id": "a", "pass": True}, {"id": "b", "pass": False}],
        )
        reasons = gate_failures(compare(base, cand), max_drop=40)
        assert len(reasons) == 1
        assert "50.00 pp" in reasons[0]
        assert "allowed 40.00 pp" in reasons[0]

    def test_max_drop_at_the_limit_passes(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}, {"id": "b", "pass": True}],
            [{"id": "a", "pass": True}, {"id": "b", "pass": False}],
        )
        assert gate_failures(compare(base, cand), max_drop=50) == []

    def test_improvement_never_trips_max_drop(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": False}],
            [{"id": "a", "pass": True}],
        )
        assert gate_failures(compare(base, cand), max_drop=0) == []

    def test_both_reasons_reported(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}, {"id": "b", "pass": True}],
            [{"id": "a", "pass": False}, {"id": "b", "pass": False}],
        )
        reasons = gate_failures(compare(base, cand), fail_on_regression=True, max_drop=1)
        assert len(reasons) == 2
