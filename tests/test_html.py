import os

from eval_diff import __version__
from eval_diff.cli import main
from eval_diff.compare import compare
from eval_diff.records import load_records
from eval_diff.report import render_html

EXAMPLES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples")
BASELINE = os.path.join(EXAMPLES, "baseline.jsonl")
CANDIDATE = os.path.join(EXAMPLES, "candidate.jsonl")


def sample_records(prompt_text="answer", output_text="answer"):
    base = [
        {
            "id": "a",
            "pass": True,
            "score": 1.0,
            "latency_ms": 100,
            "cost": 0.001,
            "expected": prompt_text,
            "output": output_text,
        },
        {
            "id": "b",
            "pass": True,
            "score": 1.0,
            "latency_ms": 200,
            "cost": 0.002,
            "expected": prompt_text,
            "output": output_text,
        },
        {
            "id": "c",
            "pass": False,
            "score": 0.0,
            "latency_ms": 300,
            "cost": 0.003,
            "expected": "three",
            "output": "not three",
        },
    ]
    cand = [
        {
            "id": "a",
            "pass": True,
            "score": 1.0,
            "latency_ms": 110,
            "cost": 0.0011,
            "expected": prompt_text,
            "output": output_text,
        },
        {
            "id": "b",
            "pass": False,
            "score": 0.0,
            "latency_ms": 260,
            "cost": 0.0024,
            "expected": prompt_text,
            "output": output_text,
        },
        {
            "id": "c",
            "pass": True,
            "score": 1.0,
            "latency_ms": 290,
            "cost": 0.0031,
            "expected": "three",
            "output": "three",
        },
    ]
    return base, cand


def build(write_jsonl, **kwargs):
    base, cand = sample_records(**kwargs)
    base_path = write_jsonl(base, name="baseline.jsonl")
    cand_path = write_jsonl(cand, name="candidate.jsonl")
    return compare(load_records(base_path), load_records(cand_path))


def test_html_has_kpi_cards(write_jsonl):
    html = render_html(build(write_jsonl))
    for needle in [
        "Accuracy",
        "McNemar exact p",
        "Accuracy 95% CI",
        "Latency p50",
        "Latency p95",
        "Total cost",
        "Cost / sample",
        "Latency (Wilcoxon)",
        "Cost (Wilcoxon)",
        "Outcomes",
    ]:
        assert needle in html
    assert "Wilson" in html
    assert "Hodges-Lehmann" in html


def test_html_lists_regressions_and_improvements(write_jsonl):
    html = render_html(build(write_jsonl))
    assert 'data-status="regressed"' in html
    assert 'data-status="improved"' in html
    assert "<code>b</code>" in html
    assert "<code>c</code>" in html
    assert "$0.0020 &rarr; $0.0024" in html
    assert 'id="sample-search"' in html
    assert 'id="sample-status"' in html


def test_html_escapes_untrusted_text(write_jsonl):
    payload = "<script>alert('x')</script>"
    html = render_html(build(write_jsonl, prompt_text=payload, output_text=payload))
    assert "<script>alert" not in html
    assert "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt;" in html


def test_html_escapes_ids_and_paths(write_jsonl):
    base, cand = sample_records()
    base[1]["id"] = '"><img src=x onerror=alert(1)>'
    cand[1]["id"] = '"><img src=x onerror=alert(1)>'
    base_path = write_jsonl(base, name="base<&>.jsonl")
    cand_path = write_jsonl(cand, name="cand<&>.jsonl")
    html = render_html(compare(load_records(base_path), load_records(cand_path)))
    assert "<img src=x onerror=alert(1)>" not in html
    assert "&lt;img src=x onerror=alert(1)&gt;" in html
    assert "base&lt;&amp;&gt;.jsonl" in html


def test_html_gate_banner():
    base = load_records(BASELINE)
    cand = load_records(CANDIDATE)
    comparison = compare(base, cand)
    failed = render_html(comparison, {"failed": True, "reasons": ["3 regressions"]})
    assert 'class="gate fail"' in failed
    assert "Gate failed: 3 regressions" in failed
    passed = render_html(comparison, {"failed": False, "reasons": []})
    assert 'class="gate pass"' in passed


def test_html_is_self_contained():
    html = render_html(compare(load_records(BASELINE), load_records(CANDIDATE)))
    assert html.startswith("<!DOCTYPE html>")
    assert "<style>" in html
    assert "<script>" in html
    assert "http://" not in html and "https://" not in html
    assert "src=" not in html and "@import" not in html


def test_cli_format_html(capsys):
    code = main([BASELINE, CANDIDATE, "--format", "html"])
    out = capsys.readouterr().out
    assert code == 0
    assert out.startswith("<!DOCTYPE html>")
    assert "eval-diff %s" % __version__ in out
    assert "summ-009" in out


def test_cli_html_out_alongside_table(tmp_path, capsys):
    target = tmp_path / "report.html"
    code = main([BASELINE, CANDIDATE, "--html-out", str(target)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Metric" in out
    assert target.exists()
    assert target.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")


def test_cli_html_out_alongside_json(tmp_path, capsys):
    target = tmp_path / "report.html"
    code = main([BASELINE, CANDIDATE, "--html-out", str(target), "--format", "json"])
    out = capsys.readouterr().out
    assert code == 0
    assert out.lstrip().startswith("{")
    assert "Accuracy" in target.read_text(encoding="utf-8")


def test_cli_html_out_with_failing_gate_still_written(tmp_path, capsys):
    target = tmp_path / "report.html"
    code = main([BASELINE, CANDIDATE, "--html-out", str(target), "--fail-on-regression"])
    captions = capsys.readouterr()
    assert code == 2
    assert "gate failed" in captions.err
    assert "Gate failed" in target.read_text(encoding="utf-8")


def test_cli_html_out_bad_path_exits_one(tmp_path, capsys):
    code = main([BASELINE, CANDIDATE, "--html-out", str(tmp_path)])
    captured = capsys.readouterr()
    assert code == 1
    assert "could not write" in captured.err
