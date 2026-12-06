# eval-diff

**Point it at two LLM evaluation runs. It tells you exactly what broke.**

`eval-diff` compares a baseline run and a candidate run of the same eval set — accuracy,
latency, cost, and the individual samples that went from **pass to fail** — then exits
non-zero so CI can block the change. Standard library only, Python 3.9+.

Aggregate accuracy hides the damage: a prompt tweak can fix ten easy cases and break the
three that matter. `eval-diff` shows both sides of that trade, sample by sample.

```console
$ eval-diff examples/baseline.jsonl examples/candidate.jsonl --fail-on-regression
eval-diff 0.1.3
  baseline   examples/baseline.jsonl  (18 samples)
  candidate  examples/candidate.jsonl  (18 samples)
  matched    18 samples

Metric         Baseline       Candidate      Delta
-------------  -------------  -------------  ---------------------
Accuracy       83.3% (15/18)  77.8% (14/18)                -5.6 pp
Passed                    15             14                     -1
Regressions                -              3                      -
Improvements               -              2                      -
Latency p50           472 ms         490 ms       +18.5 ms (+3.9%)
Latency p95          1122 ms        1179 ms       +56.7 ms (+5.1%)
Total cost           $0.0103        $0.0106    +0.0003 USD (+3.1%)
Cost / sample        $0.0006        $0.0006  +0.000018 USD (+3.1%)
Total tokens            1172           1207                    +35

  outcomes   both pass 12 | improved 2 | regressed 3 | both fail 1
  significance  p = 1.0000 (McNemar exact, 3 regressions vs 2 improvements); not significant (p >= 0.05); only 5 discordant pairs, too few to reach p < 0.05
  latency   n = 18 paired; median +20.0 ms; Hodges-Lehmann +24.0 ms; bootstrap 95% CI +14.7 ms to +38.3 ms; Wilcoxon signed-rank p = 0.0002 (exact); sign test p = 0.0013 (16 up, 2 down); statistically significant (p < 0.05); rank-biserial r = +0.90 (large)
  cost      n = 18 paired; median +0.000015 USD; Hodges-Lehmann +0.000015 USD; bootstrap 95% CI +0.000009 USD to +0.000027 USD; Wilcoxon signed-rank p = 0.0014 (exact); sign test p = 0.0023 (15 up, 2 down); statistically significant (p < 0.05); rank-biserial r = +0.82 (large)

Regressions (pass -> fail): 3
ID        Score         Latency          Expected                          Baseline output                   Candidate output
--------  ------------  ---------------  --------------------------------  --------------------------------  --------------------------------
summ-009  1.00 -> 0.00  1204 -> 1310 ms  The council approved the budg...  The council approved the budg...  The council debated the libra...
qa-004    1.00 -> 0.00    611 -> 655 ms  Stanisław Lem                     Stanisław Lem                     Isaac Asimov
code-007  1.00 -> 0.00    468 -> 502 ms  [0, 1, 2]                         [0, 1, 2]                         [1, 2, 3]

Improvements (fail -> pass): 2
  qa-016  0.00 -> 1.00
  extract-011  0.50 -> 1.00
eval-diff: gate failed: 3 regressions (pass -> fail)
```

The two files are in [`examples/`](examples). Regenerate them with
`python examples/make_examples.py`.

## Install

```bash
pip install git+https://github.com/Gamttae/eval-diff.git
```

No dependencies. Or run it straight from a checkout: `python -m eval_diff a.jsonl b.jsonl`.

## Input: your own field names

One JSON object per line. A JSON array also works, and both plain `.jsonl` and `.jsonl.gz` are
read. Fields are detected from the records themselves, so most harnesses work without flags:

```json
{"id": "qa-004", "input": "Who wrote Solaris?", "expected": "Stanisław Lem", "output": "Isaac Asimov", "pass": false, "score": 0.0, "latency_ms": 655, "cost_usd": 0.00061, "tokens": 68}
```

| Concept | Recognised keys (first match wins) |
| --- | --- |
| sample id | `id`, `sample_id`, `case_id`, `example_id`, `test_id`, `item_id`, `key`, `name` |
| pass/fail | `pass`, `passed`, `correct`, `is_correct`, `success`, `ok`, `is_pass` |
| score | `score`, `grade`, `accuracy`, `value`, `reward` |
| latency | `latency_ms`, `duration_ms`, `elapsed_ms`, `time_ms`, `latency`, `duration`, `elapsed`, `time`, `latency_s`, `duration_s` |
| cost | `cost`, `cost_usd`, `price_usd`, `price`, `usd`, `total_cost` |
| tokens | `tokens`, `total_tokens`, `token_count`, `completion_tokens`, `output_tokens`, `tokens_used` |
| expected | `expected`, `reference`, `gold`, `target`, `label`, `answer`, `expected_output` |
| model output | `output`, `prediction`, `completion`, `response`, `actual`, `model_output` |
| input | `input`, `prompt`, `question`, `query`, `messages` |

When several keys are present the one appearing in the most records wins, with the order above
as the tie-break. Override any of them:

```bash
eval-diff base.jsonl cand.jsonl \
  --id-key sample_id --pass-key status --latency-key ms --cost-key usd
```

**Scores without a pass field.** If a file has a score but no boolean — or an individual record
is missing the boolean — a sample passes when `score >= --pass-threshold`. The default is `0.5`
when every score sits in `0..1`, otherwise `1.0` (0..100 scales).

That default is a guess, so when it is used and you did not pass `--pass-threshold`, `eval-diff`
says so twice: a `warning:` line on stderr (so a CI log shows it) and a `note` line in the report
that names the threshold and the largest score seen, for example

```console
eval-diff: warning: no pass field and --pass-threshold was not given, so pass/fail was inferred
from the score (baseline: score >= 1, candidate: score >= 1). Pass --pass-threshold VALUE
(0.5 on a 0..1 score, 70 on a 0..100 score) to set the cut explicitly.
```

A 0..100 score file with no `--pass-threshold` therefore reads as "score >= 1", which is almost
never what you meant — pass the threshold. Once `--pass-threshold` is given, the warning stops and
the note only lists records where the pass field itself was unusable.

## Significance

Accuracy on a small eval set moves by luck. The report adds one line for the paired outcomes of
the matched samples — a two-sided **exact McNemar test**:

- `b` = baseline pass, candidate fail (a regression)
- `c` = baseline fail, candidate pass (an improvement)
- Under "no real change", `b` and `c` split 50/50, so `p = 2 * P(X <= min(b, c))` with
  `X ~ Binomial(b + c, 1/2)` — exact, via `math.comb`, no chi-square approximation.

```text
  significance  p = 0.0078 (McNemar exact, 8 regressions vs 0 improvements); statistically significant (p < 0.05)
```

It is shown in the table (`significance` line), in the Markdown report (`_Significance: ..._`) and
in `--format json` as `significance` (`test`, `alpha`, `discordant`, `p_value`, `significant`,
`verdict`). The JSON also carries a 95% **Wilson** interval per side in `accuracy_ci95`, which stays
inside 0–100% where a normal interval would not.

Read it honestly:

- With no discordant pairs (`b + c == 0`) there is nothing to test: `p = n/a`, and the line says so.
- Fewer than 6 one-sided discordant pairs can never reach `p < 0.05`; the line says the count so a
  "not significant" on 18 samples is not mistaken for "no effect".
- The test is about *pass/fail flips*, not score size: ten samples drifting from 1.00 to 0.99 are
  invisible to it. Latency and cost have their own paired tests, described next.
- Significance is reported, not gated. `--fail-on-regression` and `--max-drop` stay literal: one
  pass-to-fail sample fails the gate whether or not the test calls it significant.

## Paired latency and cost

McNemar answers "did pass/fail change?". Latency and cost are continuous, so each gets its own
paired tests on the same matched samples, computed on `candidate - baseline` (positive means the
candidate is slower or more expensive). Still standard library only:

- **Wilcoxon signed-rank**, two-sided — exact below 26 non-zero pairs, normal approximation with a
  tie correction above. This is the primary test.
- **Sign test** next to it: it only counts how many pairs moved up and how many moved down, so a
  couple of huge outliers cannot carry it. When the two disagree the line says so.
- **Hodges-Lehmann** estimate (the median of the Walsh averages) in ms or USD — the typical shift,
  in the metric's own unit, which is what people actually want to know.
- **Paired bootstrap 95% CI** for the mean difference — 2000 resamples with a fixed seed, so the
  same data always yields the same interval.
- **Rank-biserial correlation** as the standardised effect size, labelled negligible / small /
  medium / large; `cohens_dz` is in the JSON for readers who prefer it.

```text
  latency   n = 18 paired; median +20.0 ms; Hodges-Lehmann +24.0 ms; bootstrap 95% CI +14.7 ms to +38.3 ms; Wilcoxon signed-rank p = 0.0002 (exact); sign test p = 0.0013 (16 up, 2 down); statistically significant (p < 0.05); rank-biserial r = +0.90 (large)
```

Power and honesty:

- Pairs where either side lacks the metric are skipped, so `n` can be smaller than `matched`.
  `n = 0` hides the line; `n = 1` says it cannot be tested.
- With fewer than 6 non-zero pairs the test cannot reach `p < 0.05`; the line reports `n` so a
  "not significant" is read as "not enough data", not "no slowdown".
- Zero differences are dropped by the signed-rank test (reported as part of the sign-test counts)
  and kept by the bootstrap.
- These tests are reported, not gated: latency and cost never fail the build by themselves.
- Cost tests are at the sample-cost scale, so look at the bootstrap interval in USD rather than the
  p-value alone when the per-sample amounts are tiny.

In `--format json` the block is `paired_tests.latency` / `paired_tests.cost`:

```json
"paired_tests": {
  "latency": {
    "label": "latency", "unit": "ms", "n": 18,
    "mean_diff": 25.56, "median_diff": 20.0, "hodges_lehmann": 24.0,
    "bootstrap_ci95": {"method": "paired-percentile-bootstrap", "resamples": 2000,
                       "seed": 20240517, "low": 14.72, "high": 38.28},
    "wilcoxon_signed_rank": {"p_value": 0.000221, "method": "exact",
                            "w_plus": 162.5, "w_minus": 8.5, "alpha": 0.05},
    "sign_test": {"p_value": 0.001312, "positive": 16, "negative": 2, "zeros": 0},
    "effect_size": {"rank_biserial": 0.90, "cohens_dz": 0.97, "magnitude": "large"},
    "significant": true,
    "verdict": "statistically significant (p < 0.05)"
  }
}
```

## CI gate

Exit codes are the contract:

| Code | Meaning |
| --- | --- |
| `0` | compared, gate passed (or no gate flags given) |
| `1` | bad arguments or unreadable input |
| `2` | gate failed |

```yaml
- name: Regression gate
  run: |
    pip install git+https://github.com/Gamttae/eval-diff.git
    eval-diff runs/baseline.jsonl runs/candidate.jsonl \
      --fail-on-regression --max-drop 2 \
      --format markdown -o regression-report.md
```

`--max-drop` is in **percentage points** of accuracy: `2` allows 83.3% to fall to 78.9%, but
not to 77.8%. Improvements never trip it. `--fail-on-regression` fails on a *single*
pass-to-fail sample even when overall accuracy rises — that is usually the gate you want for
prompt changes.

Post the report on the pull request:

```bash
eval-diff base.jsonl cand.jsonl --format markdown > report.md
gh pr comment "$PR" --body-file report.md
```

The Markdown table is plain GitHub-flavoured Markdown with the regression table truncated to
`--show-regressions` rows (default 5; `-1` shows all).

## Output formats

```bash
eval-diff base.jsonl cand.jsonl                          # terminal table (default)
eval-diff base.jsonl cand.jsonl --format markdown        # PR comment
eval-diff base.jsonl cand.jsonl --format json | jq .metrics.accuracy.delta_pp
eval-diff base.jsonl cand.jsonl --format json -o diff.json
eval-diff base.jsonl cand.jsonl --format html > report.html         # self-contained report
eval-diff base.jsonl cand.jsonl --html-out report.html              # table in CI + HTML artifact
```

The JSON report carries the raw numbers (no pre-formatted strings), the detected key map, both
runs' sample counts, every regression and improvement with expected/baseline/candidate text,
the `significance` block, the `paired_tests` blocks for latency and cost, the `accuracy_ci95`
intervals described above, and a `gate` object with `failed` and `reasons`.

### HTML report

`--format html` prints a single self-contained page and `--html-out PATH` writes it next to
whatever format you asked for, so a CI job can keep its terminal table, post the Markdown and
upload the HTML in one run:

```bash
eval-diff base.jsonl cand.jsonl --format markdown -o pr-comment.md --html-out report.html
```

The page is one file with no external requests (no CDN, fonts or images), so it opens offline
and can be attached to a PR, a release or a ticket:

- **KPI cards** for accuracy (baseline -> candidate and pp delta), the McNemar exact p-value
  and verdict, the Wilson 95% CI for both sides, latency p50/p95 with deltas, total and
  per-sample cost, the paired Wilcoxon signed-rank result for latency and cost (p-value,
  method, Hodges-Lehmann estimate, bootstrap 95% CI, rank-biserial effect size) and the
  outcome counts.
- **A sample table** of every regression and improvement with id, status badge, score,
  latency, per-sample cost, and the expected / baseline / candidate text side by side.
- **Live filter and search** (inline vanilla JavaScript, no framework): type to narrow by id or
  any output text, or filter to regressions or improvements. The match count updates as you
  type, and the controls are hidden when printing.
- **Gate banner** when `--fail-on-regression` or `--max-drop` fails, plus the same run notes
  (inferred thresholds, row-order matching, missing samples) the other formats show.
- **XSS-safe by construction.** Every id, path, expected value, model output and note goes
  through `html.escape`, so a sample containing `<script>` is rendered as text.

## How the comparison works

- Samples are matched by id, exactly as strings. Duplicate ids are an error, because silently
  keeping one of them is how wrong numbers get published. A file with no id field falls back to
  row order and says so.
- All metrics are computed on the **samples present in both files**. Extra samples on one side
  are listed separately instead of inflating or deflating the comparison.
- *Regression* = baseline pass, candidate fail. *Improvement* = baseline fail, candidate pass.
  Both are shown with score and latency per side, sorted by score drop (then latency rise).
- Latency p50/p95 are linear-interpolated percentiles of the per-sample values that are present.
- Cost is summed from a per-sample cost field. If a file only has token counts, total tokens are
  reported instead.

## Caveats and limits

- **Pass/fail is taken from your file.** `eval-diff` does not grade outputs, run an LLM judge, or
  compare `expected` with `output` itself. Whatever wrote `pass` is the authority.
- **String equality only for matching ids.** `"1"` and `1` are the same id; `"sample-1"` and
  `"sample-01"` are not.
- **Percentiles are descriptive.** With 18 samples, p95 is an interpolation between the top two
  values, not a stable tail estimate. Use more samples before reading much into p95.
- **Every sample weighs the same** in accuracy, regardless of token count or cost. It is task
  accuracy, not a weighted score.
- **Missing fields are skipped, not imputed.** If half the records lack `latency_ms`, the latency
  rows use the half that has it; `--format json` reports the counts per side.
- **The whole file is held in memory.** Fine for tens of thousands of samples; not built for
  multi-gigabyte traces.
- **Field detection is heuristic.** Two files with differently named fields are handled
  independently, which is usually helpful — but pass `--id-key` and friends when the guess is
  wrong, and check `detected_keys` in the JSON output.
- **One pass/fail test, two continuous tests, all reported only.** The exact McNemar test compares
  the pass/fail outcomes of matched samples. The Wilcoxon signed-rank and sign tests cover paired
  latency and cost. None of them look at score magnitude or run a multiple-comparison correction,
  and none of them can rescue an eval set that is too small or too easy.

## Development

```bash
python -m pytest        # 225 tests
python -m ruff check .
```

MIT licensed.
