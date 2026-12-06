import pytest

from eval_diff.errors import EvalDiffError
from eval_diff.records import (
    default_threshold,
    detect_keys,
    latency_to_ms,
    load_records,
    read_documents,
    to_bool,
    to_float,
    to_text,
)


class TestReading:
    def test_reads_one_object_per_line(self, write_jsonl):
        path = write_jsonl([{"id": "a"}, {"id": "b"}])
        docs = read_documents(path)
        assert [line for line, _ in docs] == [1, 2]
        assert docs[0][1]["id"] == "a"

    def test_skips_blank_lines(self, write_text):
        path = write_text('{"id": "a"}\n\n   \n{"id": "b"}\n')
        assert len(read_documents(path)) == 2

    def test_accepts_a_json_array(self, write_text):
        path = write_text('[{"id": "a"}, {"id": "b"}]')
        docs = read_documents(path)
        assert [doc["id"] for _, doc in docs] == ["a", "b"]

    def test_accepts_a_json_array_with_bom(self, write_text):
        path = write_text('\ufeff[{"id": "a"}]')
        assert len(read_documents(path)) == 1

    def test_rejects_empty_array(self, write_text):
        with pytest.raises(EvalDiffError, match="empty array"):
            read_documents(write_text("[]"))

    def test_reads_gzip(self, write_jsonl):
        path = write_jsonl([{"id": "a"}], name="run.jsonl.gz", gzip=True)
        assert read_documents(path)[0][1]["id"] == "a"

    def test_missing_file(self):
        with pytest.raises(EvalDiffError, match="file not found"):
            read_documents("/definitely/not/here.jsonl")

    def test_empty_file(self, write_text):
        with pytest.raises(EvalDiffError, match="empty"):
            read_documents(write_text(""))

    def test_invalid_json_reports_the_line(self, write_text):
        path = write_text('{"id": "a"}\nnot json\n')
        with pytest.raises(EvalDiffError, match=":2 is not valid JSON"):
            read_documents(path)

    def test_line_must_be_an_object(self, write_text):
        with pytest.raises(EvalDiffError, match="expected an object"):
            read_documents(write_text('["a"]\n'))

    def test_array_item_must_be_an_object(self, write_text):
        with pytest.raises(EvalDiffError, match="array item 2"):
            read_documents(write_text('[{"id": "a"}, 3]'))

    def test_whitespace_only_file(self, write_text):
        with pytest.raises(EvalDiffError, match="empty"):
            read_documents(write_text("  \n\n"))


class TestValueParsing:
    @pytest.mark.parametrize(
        "value,expected",
        [
            (True, True),
            (False, False),
            (1, True),
            (0, False),
            ("pass", True),
            ("PASS", True),
            ("passed", True),
            ("yes", True),
            ("fail", False),
            ("failed", False),
            ("FALSE", False),
            ("0", False),
            ("1", True),
            ("1.0", True),
            (None, None),
            ("maybe", None),
        ],
    )
    def test_to_bool(self, value, expected):
        assert to_bool(value) is expected

    @pytest.mark.parametrize(
        "value,expected",
        [
            (1, 1.0),
            (0.25, 0.25),
            ("0.5", 0.5),
            ("$0.0123", 0.0123),
            ("1,200", 1200.0),
            (True, 1.0),
            (False, 0.0),
            ("", None),
            ("n/a", None),
            (None, None),
            (float("nan"), None),
            (float("inf"), None),
        ],
    )
    def test_to_float(self, value, expected):
        assert to_float(value) == expected

    def test_to_text_flattens_whitespace(self):
        assert to_text("a\n\n b\tc") == "a b c"

    def test_to_text_serialises_objects(self):
        assert to_text({"b": 1, "a": 2}) == '{"a": 2, "b": 1}'

    def test_to_text_truncates(self):
        assert to_text("x" * 50, limit=10) == "xxxxxxx..."

    @pytest.mark.parametrize(
        "key,value,unit,expected",
        [
            ("latency_ms", 120, "ms", 120.0),
            ("duration_ms", 120, "s", 120.0),
            ("latency_s", 1.5, "ms", 1500.0),
            ("duration_s", 2, "ms", 2000.0),
            ("latency", 2, "s", 2000.0),
            ("latency", 2, "ms", 2.0),
            (None, 5, "s", 5000.0),
            ("latency_ms", "n/a", "ms", None),
        ],
    )
    def test_latency_to_ms(self, key, value, unit, expected):
        assert latency_to_ms(key, value, unit) == expected

    def test_default_threshold_unit_scale(self):
        assert default_threshold([0.0, 0.5, 1.0]) == 0.5

    def test_default_threshold_percent_scale(self):
        assert default_threshold([0.0, 0.75, 1.0, 60.0]) == 1.0

    def test_default_threshold_without_scores(self):
        assert default_threshold([]) == 1.0


class TestKeyDetection:
    def test_detects_common_field_names(self):
        docs = [
            {"sample_id": "a", "passed": True, "duration_ms": 10, "cost_usd": 0.1},
            {"sample_id": "b", "passed": False, "duration_ms": 20, "cost_usd": 0.2},
        ]
        keys = detect_keys(docs)
        assert keys.id == "sample_id"
        assert keys.passed == "passed"
        assert keys.latency == "duration_ms"
        assert keys.cost == "cost_usd"

    def test_custom_keys_win(self):
        docs = [{"key": "a", "correct": True, "ms": 5}]
        keys = detect_keys(docs, id_key="key", latency_key="ms")
        assert keys.id == "key"
        assert keys.latency == "ms"
        assert keys.passed == "correct"

    def test_unknown_custom_key_is_an_error(self):
        docs = [{"id": "a", "pass": True}]
        with pytest.raises(EvalDiffError, match="does not appear"):
            detect_keys(docs, id_key="sample")

    def test_most_common_key_wins(self):
        docs = [{"id": f"x{i}", "pass": True, "passed": False} for i in range(5)]
        assert detect_keys(docs).passed == "pass"

    def test_tie_goes_to_priority_order(self):
        docs = [{"id": "a", "pass": True, "correct": True}]
        assert detect_keys(docs).passed == "pass"

    def test_id_stays_none_without_id_field(self):
        docs = [{"input": "q", "pass": True}]
        assert detect_keys(docs).id is None

    def test_expected_and_output_detection(self):
        docs = [{"id": "a", "pass": True, "reference": "x", "prediction": "y", "prompt": "z"}]
        keys = detect_keys(docs)
        assert keys.expected == "reference"
        assert keys.output == "prediction"
        assert keys.input == "prompt"


class TestLoadRecords:
    def test_loads_normalised_records(self, write_jsonl):
        path = write_jsonl(
            [
                {"id": "a", "passed": "true", "latency_ms": 12, "cost_usd": "$0.5", "output": "x"},
                {"id": "b", "passed": "false", "latency_ms": 30, "cost_usd": 0.25},
            ]
        )
        loaded = load_records(path)
        assert loaded.count == 2
        assert loaded.order == ["a", "b"]
        assert loaded.records["a"].passed is True
        assert loaded.records["b"].passed is False
        assert loaded.records["a"].latency_ms == 12.0
        assert loaded.records["a"].cost == 0.5
        assert loaded.records["a"].output == "x"

    def test_ids_are_stringified(self, write_jsonl):
        path = write_jsonl([{"id": 42, "pass": True}])
        assert "42" in load_records(path).records

    def test_duplicate_ids_are_rejected(self, write_jsonl):
        path = write_jsonl([{"id": "a", "pass": True}, {"id": "a", "pass": False}])
        with pytest.raises(EvalDiffError, match="repeats the id"):
            load_records(path)

    def test_missing_id_is_rejected(self, write_jsonl):
        path = write_jsonl([{"id": "a", "pass": True}, {"pass": True}])
        with pytest.raises(EvalDiffError, match="has no id"):
            load_records(path)

    def test_blank_id_is_rejected(self, write_jsonl):
        path = write_jsonl([{"id": "  ", "pass": True}])
        with pytest.raises(EvalDiffError, match="has no id"):
            load_records(path)

    def test_row_order_ids_when_no_id_field(self, write_jsonl):
        path = write_jsonl([{"pass": True}, {"pass": False}])
        loaded = load_records(path)
        assert loaded.order == ["row:1", "row:2"]
        assert loaded.id_source == "row order"

    def test_missing_pass_falls_back_to_score(self, write_jsonl):
        path = write_jsonl(
            [
                {"id": "a", "pass": True, "score": 1.0},
                {"id": "b", "score": 0.9},
                {"id": "c", "score": 0.1},
            ]
        )
        loaded = load_records(path)
        assert loaded.records["b"].passed is True
        assert loaded.records["c"].passed is False
        assert loaded.score_fallback_count == 2
        assert loaded.score_threshold == 0.5

    def test_score_alone_becomes_pass_fail(self, write_jsonl):
        path = write_jsonl([{"id": "a", "score": 0.9}, {"id": "b", "score": 0.1}])
        loaded = load_records(path)
        assert loaded.records["a"].passed is True
        assert loaded.records["b"].passed is False
        assert loaded.score_threshold == 0.5

    def test_score_threshold_override(self, write_jsonl):
        path = write_jsonl([{"id": "a", "score": 0.9}])
        assert load_records(path, pass_threshold=0.95).records["a"].passed is False

    def test_percent_scores_use_one_as_threshold(self, write_jsonl):
        path = write_jsonl([{"id": "a", "score": 85}, {"id": "b", "score": 0}])
        loaded = load_records(path)
        assert loaded.records["a"].passed is True
        assert loaded.score_threshold == 1.0

    def test_no_pass_or_score_field_is_an_error(self, write_jsonl):
        path = write_jsonl([{"id": "a"}])
        with pytest.raises(EvalDiffError, match="no pass/fail or score field"):
            load_records(path)

    def test_unreadable_pass_value_is_an_error(self, write_jsonl):
        path = write_jsonl([{"id": "a", "pass": "maybe"}])
        with pytest.raises(EvalDiffError, match="could not read pass/fail"):
            load_records(path)

    def test_custom_pass_key(self, write_jsonl):
        path = write_jsonl([{"id": "a", "okay": "yes"}])
        loaded = load_records(path, pass_key="okay")
        assert loaded.records["a"].passed is True

    def test_latency_unit_applies_to_bare_keys(self, write_jsonl):
        path = write_jsonl([{"id": "a", "pass": True, "latency": 1.25}])
        assert load_records(path, latency_unit="s").records["a"].latency_ms == 1250.0

    def test_tokens_and_input_are_kept(self, write_jsonl):
        path = write_jsonl([{"id": "a", "pass": True, "total_tokens": 9, "prompt": "hi"}])
        record = load_records(path).records["a"]
        assert record.tokens == 9
        assert record.input == "hi"

    def test_records_keep_the_raw_document(self, write_jsonl):
        path = write_jsonl([{"id": "a", "pass": True, "extra": 1}])
        assert load_records(path).records["a"].raw["extra"] == 1
