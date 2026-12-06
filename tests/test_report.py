import json
import os

import pytest

from eval_diff import __version__
from eval_diff.compare import compare
from eval_diff.formatting import display_width, fmt_change, fmt_pp, pct_change, truncate
from eval_diff.records import load_records
from eval_diff.report import render_json, render_markdown, render_table, to_dict

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")


@pytest.fixture
def comparison():
    base = load_records(os.path.join(EXAMPLES, "baseline.jsonl"))
    cand = load_records(os.path.join(EXAMPLES, "candidate.jsonl"))
    return compare(base, cand)


def pair(write_jsonl, baseline, candidate):
    return (
        load_records(write_jsonl(baseline, name="baseline.jsonl")),
        load_records(write_jsonl(candidate, name="candidate.jsonl")),
    )


class TestFormatting:
    def test_fmt_pp(self):
        assert fmt_pp(0.0556) == "+5.6 pp"
        assert fmt_pp(-0.1) == "-10.0 pp"

    def test_fmt_change(self):
        assert fmt_change(0.8, 0.9) == "(+12.5%)"
        assert fmt_change(0.0, 0.9) == ""
        assert fmt_change(None, 1) == ""

    def test_pct_change(self):
        assert pct_change(100, 50) == -50.0
        assert pct_change(0, 50) is None
        assert pct_change(1, None) is None

    def test_truncate_short(self):
        assert truncate("hello", 10) == "hello"

    def test_truncate_long(self):
        assert truncate("hello world", 8) == "hello..."

    def test_truncate_flat_width(self):
        assert truncate("a\nb", 10) == "a b"

    def test_truncate_none(self):
        assert truncate(None, 5) == ""

    def test_display_width_cjk(self):
        assert display_width("한글") == 4
        assert display_width("abc") == 3

    def test_truncate_cjk_by_width(self):
        assert truncate("한글한글", 6) == "한..."


class TestTable:
    def test_header_and_metrics(self, comparison):
        text = render_table(comparison)
        assert text.startswith("eval-diff %s" % __version__)
        assert "baseline" in text
        assert "Accuracy" in text
        assert "83.3% (15/18)" in text
        assert "77.8% (14/18)" in text
        assert "-5.6 pp" in text
        assert "Latency p50" in text
        assert "Total cost" in text
        assert "outcomes" in text

    def test_regressions_listed(self, comparison):
        text = render_table(comparison)
        assert "Regressions (pass -> fail): 3" in text
        assert "summ-009" in text
        assert "Isaac Asimov" in text

    def test_improvements_listed(self, comparison):
        text = render_table(comparison)
        assert "Improvements (fail -> pass): 2" in text
        assert "qa-016" in text

    def test_no_regressions_wording(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}],
            [{"id": "a", "pass": True}],
        )
        text = render_table(compare(base, cand))
        assert "Regressions (pass -> fail): none" in text

    def test_hides_regressions(self, comparison):
        text = render_table(comparison, show_regressions=0)
        assert "(hidden)" in text
        assert "summ-009" not in text

    def test_limits_regressions(self, comparison):
        text = render_table(comparison, show_regressions=1)
        assert "showing 1" in text
        assert "summ-009" in text
        assert "qa-004" not in text

    def test_shows_all_with_minus_one(self, comparison):
        text = render_table(comparison, show_regressions=-1)
        assert "qa-004" in text
        assert "code-007" in text

    def test_max_width_truncates(self, comparison):
        text = render_table(comparison, max_width=10)
        assert "The cou..." in text

    def test_notes_are_printed(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "score": 0.9}],
            [{"id": "a", "score": 0.9}],
        )
        text = render_table(compare(base, cand))
        assert "note" in text
        assert "pass was inferred as score >= 0.5" in text

    def test_missing_samples_listed(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}, {"id": "b", "pass": True}],
            [{"id": "b", "pass": True}, {"id": "c", "pass": True}],
        )
        text = render_table(compare(base, cand))
        assert "Only in baseline (1): a" in text
        assert "Only in candidate (1): c" in text

    def test_no_overlap_warning(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}],
            [{"id": "b", "pass": True}],
        )
        assert "no sample ids in common" in render_table(compare(base, cand))

    def test_metrics_absent_when_no_data(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True}],
            [{"id": "a", "pass": True}],
        )
        text = render_table(compare(base, cand))
        assert "Latency p50" not in text
        assert "Total cost" not in text


class TestMarkdown:
    def test_structure(self, comparison):
        text = render_markdown(comparison)
        assert text.startswith("## eval-diff")
        assert "| Metric | Baseline | Candidate | Delta |" in text
        assert "| :-- | --: | --: | --: |" in text
        assert "### Regressions (pass -> fail): 3" in text

    def test_no_regressions_line(self, write_jsonl):
        base, cand = pair(write_jsonl, [{"id": "a", "pass": True}], [{"id": "a", "pass": True}])
        assert "No regressions." in render_markdown(compare(base, cand))

    def test_escapes_pipes(self, write_jsonl):
        base, cand = pair(
            write_jsonl,
            [{"id": "a", "pass": True, "output": "a|b"}],
            [{"id": "a", "pass": False, "output": "c|d"}],
        )
        text = render_markdown(compare(base, cand))
        assert "a\\|b" in text

    def test_more_regressions_note(self, comparison):
        text = render_markdown(comparison, show_regressions=1)
        assert "2 more regression(s) not shown." in text

    def test_hides_improvements(self, comparison):
        text = render_markdown(comparison, show_improvements=0)
        assert "Improvements (fail -> pass)" not in text


class TestJson:
    def test_schema(self, comparison):
        payload = json.loads(render_json(comparison))
        assert payload["tool"] == "eval-diff"
        assert payload["version"] == __version__
        assert payload["schema"] == 1
        assert payload["matched"] == 18

    def test_metrics(self, comparison):
        payload = to_dict(comparison)
        accuracy = payload["metrics"]["accuracy"]
        assert accuracy["baseline"] == pytest.approx(15 / 18)
        assert accuracy["candidate"] == pytest.approx(14 / 18)
        assert accuracy["delta_pp"] == pytest.approx(-100 / 18)
        assert payload["metrics"]["latency_ms"]["p50"]["baseline"] == 472

    def test_regressions_payload(self, comparison):
        payload = to_dict(comparison)
        assert len(payload["regressions"]) == 3
        row = payload["regressions"][0]
        assert row["id"] == "summ-009"
        assert row["candidate_output"].startswith("The council debated")
        assert row["score_baseline"] == 1.0
        assert row["score_candidate"] == 0.0

    def test_gate_payload(self, comparison):
        payload = to_dict(comparison, {"failed": True, "reasons": ["x"]})
        assert payload["gate"]["failed"] is True

    def test_outcomes(self, comparison):
        payload = to_dict(comparison)
        assert payload["outcomes"] == {
            "both_pass": 12,
            "improved": 2,
            "regressed": 3,
            "both_fail": 1,
        }

    def test_unicode_is_preserved(self, comparison):
        text = render_json(comparison)
        assert "Stanisław Lem" in text
