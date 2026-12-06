import json
import os

import pytest


@pytest.fixture
def write_jsonl(tmp_path):
    def _write(records, name="run.jsonl", gzip=False):
        path = os.path.join(str(tmp_path), name)
        if gzip:
            import gzip as gzip_module

            with gzip_module.open(path, "wt", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")
        else:
            with open(path, "w", encoding="utf-8") as handle:
                for record in records:
                    handle.write(json.dumps(record) + "\n")
        return path

    return _write


@pytest.fixture
def write_text(tmp_path):
    def _write(text, name="run.jsonl"):
        path = os.path.join(str(tmp_path), name)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
        return path

    return _write


@pytest.fixture
def simple_records():
    return [
        {"id": "a", "pass": True, "score": 1.0, "latency_ms": 100, "cost": 0.01, "tokens": 10},
        {"id": "b", "pass": True, "score": 0.9, "latency_ms": 200, "cost": 0.02, "tokens": 20},
        {"id": "c", "pass": False, "score": 0.1, "latency_ms": 300, "cost": 0.03, "tokens": 30},
        {"id": "d", "pass": False, "score": 0.0, "latency_ms": 400, "cost": 0.04, "tokens": 40},
    ]
