"""Load evaluation result files and map their fields onto a common shape.

Evaluation harnesses disagree on almost every field name: ``id`` or ``sample_id``,
``pass`` or ``passed`` or ``correct``, ``latency_ms`` or ``duration_ms``, and so on.
This module inspects the records that are actually there, picks the best key for each
concept, and normalises the values into :class:`Record` objects.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .errors import EvalDiffError

ID_KEYS: Tuple[str, ...] = (
    "id",
    "sample_id",
    "case_id",
    "example_id",
    "test_id",
    "item_id",
    "key",
    "name",
)
PASS_KEYS: Tuple[str, ...] = (
    "pass",
    "passed",
    "correct",
    "is_correct",
    "success",
    "ok",
    "is_pass",
)
SCORE_KEYS: Tuple[str, ...] = ("score", "grade", "accuracy", "value", "reward")
LATENCY_KEYS: Tuple[str, ...] = (
    "latency_ms",
    "duration_ms",
    "elapsed_ms",
    "time_ms",
    "latency",
    "duration",
    "elapsed",
    "time",
    "latency_s",
    "duration_s",
)
COST_KEYS: Tuple[str, ...] = (
    "cost",
    "cost_usd",
    "price_usd",
    "price",
    "usd",
    "total_cost",
)
TOKEN_KEYS: Tuple[str, ...] = (
    "tokens",
    "total_tokens",
    "token_count",
    "completion_tokens",
    "output_tokens",
    "tokens_used",
)
EXPECTED_KEYS: Tuple[str, ...] = (
    "expected",
    "reference",
    "gold",
    "target",
    "label",
    "answer",
    "expected_output",
)
OUTPUT_KEYS: Tuple[str, ...] = (
    "output",
    "prediction",
    "completion",
    "response",
    "actual",
    "model_output",
)
INPUT_KEYS: Tuple[str, ...] = ("input", "prompt", "question", "query", "messages")

TRUTHY = {"pass", "passed", "true", "yes", "y", "1", "correct", "ok", "success"}
FALSY = {"fail", "failed", "false", "no", "n", "0", "incorrect", "error", "wrong"}


def _present(docs: Sequence[Mapping[str, Any]], key: str) -> int:
    count = 0
    for doc in docs:
        if key in doc and doc[key] is not None:
            count += 1
    return count


def _pick_key(
    docs: Sequence[Mapping[str, Any]], candidates: Sequence[str], override: Optional[str] = None
) -> Optional[str]:
    """Return the key present in the most records, breaking ties by priority order."""
    if override is not None:
        if _present(docs, override) == 0:
            raise EvalDiffError(
                "the key %r was requested but does not appear in any record" % override
            )
        return override
    best: Optional[str] = None
    best_count = 0
    for key in candidates:
        count = _present(docs, key)
        if count > best_count:
            best = key
            best_count = count
    return best


def read_documents(path: str) -> List[Tuple[int, Dict[str, Any]]]:
    """Read a JSONL file (optionally gzipped) as ``(line number, object)`` pairs.

    A file holding a single JSON array is accepted too, because some harnesses dump
    their whole run as one list. Blank lines are skipped.
    """
    if not os.path.exists(path):
        raise EvalDiffError("file not found: %s" % path)
    try:
        if path.endswith(".gz"):
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                text = handle.read()
        else:
            with open(path, encoding="utf-8") as handle:
                text = handle.read()
    except UnicodeDecodeError as exc:
        raise EvalDiffError("%s is not UTF-8 text: %s" % (path, exc)) from None
    except OSError as exc:
        raise EvalDiffError("could not read %s: %s" % (path, exc)) from None

    stripped = text.lstrip("\ufeff \t\r\n")
    if not stripped:
        raise EvalDiffError("%s is empty; expected one JSON object per line" % path)

    if stripped.startswith("["):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise EvalDiffError("%s is not valid JSON: %s" % (path, exc)) from None
        if not isinstance(payload, list):
            raise EvalDiffError(
                "%s holds a JSON %s, expected a list" % (path, type(payload).__name__)
            )
        docs: List[Tuple[int, Dict[str, Any]]] = []
        for index, item in enumerate(payload, start=1):
            if not isinstance(item, dict):
                raise EvalDiffError(
                    "%s: array item %d is a %s, expected an object"
                    % (path, index, type(item).__name__)
                )
            docs.append((index, item))
        if not docs:
            raise EvalDiffError("%s holds an empty array" % path)
        return docs

    docs = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalDiffError("%s:%d is not valid JSON: %s" % (path, line_no, exc)) from None
        if not isinstance(item, dict):
            raise EvalDiffError(
                "%s:%d holds a JSON %s, expected an object" % (path, line_no, type(item).__name__)
            )
        docs.append((line_no, item))
    if not docs:
        raise EvalDiffError("%s has no records" % path)
    return docs


def to_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        text = value.strip().replace(",", "").replace("$", "")
        if not text:
            return None
        try:
            number = float(text)
        except ValueError:
            return None
    else:
        return None
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def to_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in TRUTHY:
            return True
        if text in FALSY:
            return False
        number = to_float(text)
        if number is not None:
            return number != 0
    return None


def to_text(value: Any, limit: int = 2000) -> Optional[str]:
    """Flatten a field into a single line of readable text."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value
    elif isinstance(value, (dict, list)):
        try:
            text = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            text = str(value)
    else:
        text = str(value)
    text = " ".join(text.split())
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def latency_to_ms(key: Optional[str], value: Any, unit: str = "ms") -> Optional[float]:
    number = to_float(value)
    if number is None:
        return None
    if key is None:
        return number if unit == "ms" else number * 1000.0
    lowered = key.lower()
    if lowered.endswith("_ms") or lowered.endswith("_msec"):
        return number
    if lowered.endswith("_s") or lowered.endswith("_sec") or lowered.endswith("_seconds"):
        return number * 1000.0
    if unit == "s":
        return number * 1000.0
    return number


@dataclass
class Record:
    """One evaluation sample, normalised."""

    id: str
    passed: bool
    score: Optional[float] = None
    latency_ms: Optional[float] = None
    cost: Optional[float] = None
    tokens: Optional[float] = None
    expected: Optional[str] = None
    output: Optional[str] = None
    input: Optional[str] = None
    line: int = 0
    raw: Dict[str, Any] = field(default_factory=dict)


@dataclass
class KeyMap:
    id: Optional[str] = None
    passed: Optional[str] = None
    score: Optional[str] = None
    latency: Optional[str] = None
    cost: Optional[str] = None
    tokens: Optional[str] = None
    expected: Optional[str] = None
    output: Optional[str] = None
    input: Optional[str] = None
    pass_threshold: Optional[float] = None

    def as_dict(self) -> Dict[str, Optional[str]]:
        return {
            "id": self.id,
            "passed": self.passed,
            "score": self.score,
            "latency": self.latency,
            "cost": self.cost,
            "tokens": self.tokens,
            "expected": self.expected,
            "output": self.output,
            "input": self.input,
        }


@dataclass
class LoadedFile:
    path: str
    records: Dict[str, Record]
    order: List[str]
    keys: KeyMap
    id_source: str
    score_threshold: Optional[float]
    score_fallback_count: int = 0
    threshold_inferred: bool = False
    score_max: Optional[float] = None

    @property
    def count(self) -> int:
        return len(self.records)


def detect_keys(
    docs: Sequence[Mapping[str, Any]],
    id_key: Optional[str] = None,
    pass_key: Optional[str] = None,
    score_key: Optional[str] = None,
    latency_key: Optional[str] = None,
    cost_key: Optional[str] = None,
    token_key: Optional[str] = None,
) -> KeyMap:
    id_field = _pick_key(docs, ID_KEYS, id_key)
    pass_field = _pick_key(docs, PASS_KEYS, pass_key)
    score_field = _pick_key(docs, SCORE_KEYS, score_key)
    keys = KeyMap(
        id=id_field,
        passed=pass_field,
        score=score_field,
        latency=_pick_key(docs, LATENCY_KEYS, latency_key),
        cost=_pick_key(docs, COST_KEYS, cost_key),
        tokens=_pick_key(docs, TOKEN_KEYS, token_key),
        expected=_pick_key(docs, EXPECTED_KEYS),
        output=_pick_key(docs, OUTPUT_KEYS),
        input=_pick_key(docs, INPUT_KEYS),
    )
    return keys


def default_threshold(score_values: Iterable[Optional[float]]) -> float:
    """Pick a pass threshold: 0.5 on a 0..1 scale, otherwise 1.0."""
    values = [value for value in score_values if value is not None]
    if values and max(values) <= 1.0 and min(values) >= 0.0:
        return 0.5
    return 1.0


def load_records(
    path: str,
    id_key: Optional[str] = None,
    pass_key: Optional[str] = None,
    score_key: Optional[str] = None,
    latency_key: Optional[str] = None,
    cost_key: Optional[str] = None,
    token_key: Optional[str] = None,
    pass_threshold: Optional[float] = None,
    latency_unit: str = "ms",
) -> LoadedFile:
    """Load one results file into an id-keyed mapping."""
    docs = read_documents(path)
    raw_docs = [doc for _, doc in docs]
    keys = detect_keys(
        raw_docs,
        id_key=id_key,
        pass_key=pass_key,
        score_key=score_key,
        latency_key=latency_key,
        cost_key=cost_key,
        token_key=token_key,
    )

    if keys.passed is None and keys.score is None:
        raise EvalDiffError(
            "%s: no pass/fail or score field found; expected one of %s or pass --pass-key"
            % (path, ", ".join(sorted(set(PASS_KEYS + SCORE_KEYS))))
        )

    scores = [to_float(doc.get(keys.score)) for _, doc in docs] if keys.score else []
    threshold = pass_threshold
    threshold_inferred = False
    if threshold is None:
        threshold = default_threshold(scores) if keys.score else 1.0
        threshold_inferred = keys.score is not None and keys.passed is None
    usable_scores = [value for value in scores if value is not None]
    score_max = max(usable_scores) if usable_scores else None

    uses_row_ids = keys.id is None
    records: Dict[str, Record] = {}
    order: List[str] = []
    fallback_count = 0
    for index, (line_no, doc) in enumerate(docs, start=1):
        if uses_row_ids:
            record_id = "row:%d" % index
            id_source = "row order"
        else:
            raw_id = doc.get(keys.id)  # type: ignore[arg-type]
            if raw_id is None or str(raw_id).strip() == "":
                raise EvalDiffError("%s:%d has no id (key %r)" % (path, line_no, keys.id))
            record_id = str(raw_id).strip()
            id_source = keys.id or ""

        score = to_float(doc.get(keys.score)) if keys.score else None
        passed = to_bool(doc.get(keys.passed)) if keys.passed else None
        if passed is None and score is not None:
            passed = score >= threshold
            fallback_count += 1
        if passed is None:
            raise EvalDiffError(
                "%s:%d: could not read pass/fail from %r=%r and there is no usable score"
                % (path, line_no, keys.passed, doc.get(keys.passed) if keys.passed else None)
            )

        if record_id in records:
            raise EvalDiffError(
                "%s:%d repeats the id %r (first seen on line %d)"
                % (path, line_no, record_id, records[record_id].line)
            )

        record = Record(
            id=record_id,
            passed=passed,
            score=score,
            latency_ms=latency_to_ms(
                keys.latency, doc.get(keys.latency) if keys.latency else None, latency_unit
            ),
            cost=to_float(doc.get(keys.cost)) if keys.cost else None,
            tokens=to_float(doc.get(keys.tokens)) if keys.tokens else None,
            expected=to_text(doc.get(keys.expected)) if keys.expected else None,
            output=to_text(doc.get(keys.output)) if keys.output else None,
            input=to_text(doc.get(keys.input)) if keys.input else None,
            line=line_no,
            raw=doc,
        )
        records[record_id] = record
        order.append(record_id)

    if pass_threshold is None and fallback_count:
        threshold_inferred = True

    return LoadedFile(
        path=path,
        records=records,
        order=order,
        keys=keys,
        id_source=id_source,
        score_threshold=threshold if keys.score and (not keys.passed or fallback_count) else None,
        score_fallback_count=fallback_count,
        threshold_inferred=threshold_inferred and threshold is not None,
        score_max=score_max,
    )
