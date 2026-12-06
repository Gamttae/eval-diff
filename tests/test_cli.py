import json
import os

import pytest

from eval_diff import __version__
from eval_diff.cli import main

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
BASELINE = os.path.join(EXAMPLES, "baseline.jsonl")
CANDIDATE = os.path.join(EXAMPLES, "candidate.jsonl")


def run(capsys, *args):
    code = main(list(args))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


class TestExitCodes:
    def test_ok_by_default(self, capsys):
        code, out, err = run(capsys, BASELINE, CANDIDATE)
        assert code == 0
        assert "eval-diff %s" % __version__ in out
        assert err == ""

    def test_gate_fails_on_regression(self, capsys):
        code, out, err = run(capsys, BASELINE, CANDIDATE, "--fail-on-regression")
        assert code == 2
        assert "gate failed: 3 regressions" in err
        assert "Accuracy" in out

    def test_gate_passes_without_regressions(self, capsys, write_jsonl):
        base = write_jsonl([{"id": "a", "pass": True}], name="b.jsonl")
        cand = write_jsonl([{"id": "a", "pass": True}], name="c.jsonl")
        code, _out, err = run(capsys, base, cand, "--fail-on-regression")
        assert code == 0
        assert "gate passed" in err

    def test_max_drop_fails(self, capsys):
        code, _out, err = run(capsys, BASELINE, CANDIDATE, "--max-drop", "5")
        assert code == 2
        assert "accuracy dropped 5.56 pp" in err

    def test_max_drop_within_budget(self, capsys):
        code, _out, err = run(capsys, BASELINE, CANDIDATE, "--max-drop", "6")
        assert code == 0
        assert "gate passed" in err

    def test_no_common_ids_fails_the_gate(self, capsys, write_jsonl):
        base = write_jsonl([{"id": "a", "pass": True}], name="b.jsonl")
        cand = write_jsonl([{"id": "b", "pass": True}], name="c.jsonl")
        code, _out, err = run(capsys, base, cand, "--fail-on-regression")
        assert code == 2
        assert "no sample ids in common" in err

    def test_missing_file(self, capsys):
        code, _out, err = run(capsys, "/no/such/file.jsonl", CANDIDATE)
        assert code == 1
        assert "file not found" in err

    def test_bad_arguments_exit_one(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main([BASELINE])
        assert excinfo.value.code == 1

    def test_unknown_option_exit_one(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main([BASELINE, CANDIDATE, "--nope"])
        assert excinfo.value.code == 1

    def test_version(self, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main(["--version"])
        assert excinfo.value.code == 0
        assert "eval-diff %s" % __version__ in capsys.readouterr().out

    def test_invalid_json_exit_one(self, capsys, write_text):
        bad = write_text("{oops\n")
        code, _out, err = run(capsys, bad, CANDIDATE)
        assert code == 1
        assert "not valid JSON" in err


class TestFormats:
    def test_markdown(self, capsys):
        code, out, _ = run(capsys, BASELINE, CANDIDATE, "--format", "markdown")
        assert code == 0
        assert out.startswith("## eval-diff")

    def test_json(self, capsys):
        code, out, _ = run(capsys, BASELINE, CANDIDATE, "--format", "json", "--fail-on-regression")
        assert code == 2
        payload = json.loads(out)
        assert payload["gate"]["failed"] is True
        assert payload["gate"]["fail_on_regression"] is True
        assert payload["matched"] == 18

    def test_out_file(self, capsys, tmp_path):
        path = os.path.join(str(tmp_path), "report.md")
        code, out, _ = run(capsys, BASELINE, CANDIDATE, "--format", "markdown", "-o", path)
        assert code == 0
        assert out.startswith("## eval-diff")
        with open(path, encoding="utf-8") as handle:
            written = handle.read()
        assert written.startswith("## eval-diff")
        assert written == out

    def test_unwritable_out(self, capsys):
        code, _out, err = run(capsys, BASELINE, CANDIDATE, "-o", "/no/such/dir/report.txt")
        assert code == 1
        assert "could not write" in err

    def test_hide_regressions(self, capsys):
        _code, out, _ = run(capsys, BASELINE, CANDIDATE, "--show-regressions", "0")
        assert "summ-009" not in out
        assert "(hidden)" in out

    def test_max_width(self, capsys):
        _code, out, _ = run(capsys, BASELINE, CANDIDATE, "--max-width", "8")
        assert "The co..." in out or "The c..." in out


class TestFieldOptions:
    def test_custom_keys(self, capsys, write_jsonl):
        base = write_jsonl([{"sample_id": "x", "status": "PASS", "ms": 10}], name="b.jsonl")
        cand = write_jsonl([{"sample_id": "x", "status": "FAIL", "ms": 20}], name="c.jsonl")
        code, out, _ = run(
            capsys,
            base,
            cand,
            "--id-key",
            "sample_id",
            "--pass-key",
            "status",
            "--latency-key",
            "ms",
            "--fail-on-regression",
        )
        assert code == 2
        assert "0.0% (0/1)" in out
        assert "10.0 ms" in out
        assert "20.0 ms" in out

    def test_latency_unit_seconds(self, capsys, write_jsonl):
        base = write_jsonl([{"id": "a", "pass": True, "latency": 1.5}], name="b.jsonl")
        cand = write_jsonl([{"id": "a", "pass": True, "latency": 2}], name="c.jsonl")
        _code, out, _ = run(capsys, base, cand, "--latency-unit", "s")
        assert "1500 ms" in out
        assert "2000 ms" in out

    def test_pass_threshold(self, capsys, write_jsonl):
        base = write_jsonl([{"id": "a", "score": 0.8}], name="b.jsonl")
        cand = write_jsonl([{"id": "a", "score": 0.8}], name="c.jsonl")
        code, out, _ = run(capsys, base, cand, "--pass-threshold", "0.9")
        assert code == 0
        assert "0.0% (0/1)" in out

    def test_cost_key(self, capsys, write_jsonl):
        base = write_jsonl([{"id": "a", "pass": True, "usd": 0.5}], name="b.jsonl")
        cand = write_jsonl([{"id": "a", "pass": True, "usd": 0.75}], name="c.jsonl")
        _code, out, _ = run(capsys, base, cand, "--cost-key", "usd")
        assert "$0.50" in out
        assert "$0.75" in out

    def test_token_key(self, capsys, write_jsonl):
        base = write_jsonl([{"id": "a", "pass": True, "tok": 100}], name="b.jsonl")
        cand = write_jsonl([{"id": "a", "pass": True, "tok": 150}], name="c.jsonl")
        _code, out, _ = run(capsys, base, cand, "--token-key", "tok")
        assert "Total tokens" in out
        assert "+50" in out
