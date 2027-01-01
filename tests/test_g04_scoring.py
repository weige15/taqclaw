"""Synthetic CPU checks. No G04 artifacts or upstream installation required."""

import json

import pytest

from taqclaw.g04_scoring import CONFIGS, extract, read_rows, replay, verdict
from taqclaw.questions import G04_QUOTAS, TASK_BY_METHOD, TEMPLATE, Question
from taqclaw.scoring import Prediction, grade


def item(method, i=0):
    key = f"{method}-{i}"
    gold = {"number": "42", "choice": "(B)", "boolean": "True", "yes_no": "Yes"}
    prompt = TEMPLATE.format(
        question=f"{key}\n(A) red\n(B) red fox\n(C) blue", form="A, B or C"
    )
    return Question(
        key, key, "development", TASK_BY_METHOD[method], method, prompt, gold[method]
    )


@pytest.mark.parametrize(
    "text,strict,flex",
    [
        ("Final answer: 42", "no_match", "correct"),
        ("#### 41\n#### 42", "wrong", "correct"),
        ("#### 42.0", "wrong", "wrong"),
        ("#### $42.", "no_match", "correct"),
        ("#### 4,2.", "correct", "correct"),
        ("#### -42", "wrong", "wrong"),
        ("42 ...", "no_match", "wrong"),
        ("", "no_match", "no_match"),
    ],
)
def test_math(text, strict, flex):
    q = item("number")
    assert verdict(q, text, False) == strict
    assert verdict(q, text, True) == flex


def test_fraction_and_repeated_marker():
    q = item("number")
    assert grade(q, Prediction(q.id, "84/2")) == "correct"
    assert verdict(q, "84/2", True) == "wrong"
    assert grade(q, Prediction(q.id, "#### 42\n#### 42")) == "malformed"


@pytest.mark.parametrize(
    "method,text,expected",
    [
        ("boolean", "False\nFinal answer: True", "False"),
        ("boolean", "true", None),
        ("yes_no", "NO, yes", "no"),
        ("yes_no", "is telling the truth", "yes"),
        ("yes_no", "does not tell the truth", "no"),
        ("choice", "(C) then Final answer: B", "(C)"),
        ("choice", "RED FOX! Final answer: C", "(B)"),
        ("choice", "Final answer: C", "(C)"),
        ("choice", "B", None),
    ],
)
def test_bbh_first_match(method, text, expected):
    assert extract(item(method), text, True) == expected


def test_bbh_strict_whole_string():
    q = item("boolean")
    assert verdict(q, '"TRUE".\n', False) == "correct"
    assert verdict(q, " True", False) == "wrong"
    assert verdict(q, "Final answer: True", False) == "wrong"


@pytest.fixture
def sample():
    qs = [item(m, i) for m, n in G04_QUOTAS.items() for i in range(n)]
    rows = [
        {
            "configuration": name,
            "id": q.id,
            "task": q.task,
            "text": "Final answer: " + q.gold,
            "input_truncated": False,
            "output_truncated": False,
        }
        for q in qs
        for name in CONFIGS
    ]
    return qs, rows


def test_groups_and_truncation(sample):
    qs, rows = sample
    rows[0]["output_truncated"] = True
    rows[1]["input_truncated"] = True
    rows[-1]["text"] = "unparsed"
    report = replay(qs, rows[::-1])
    for name, flag in zip(
        CONFIGS, ["output_truncated", "input_truncated", "malformed"], strict=True
    ):
        r = report[name]
        assert r["current"]["counts"] == {"correct": 15, flag: 1}
        assert r["current"]["accuracy"]["macro"] == 15 / 16
        assert len(r["strict-match"]["lost"]) == 15
        if flag != "malformed":
            assert r[flag] == r["flexible-extract"]["gained"] == [qs[0].id]
    assert "Final answer:" not in json.dumps(report)


def test_reject_incomplete_or_duplicate(sample):
    qs, rows = sample
    with pytest.raises(ValueError, match="缺少"):
        replay(qs, rows[:-1])
    with pytest.raises(ValueError, match="重複"):
        replay(qs, rows[:-1] + rows[:1])


@pytest.mark.parametrize("field", ["configuration", "id", "task"])
def test_invalid_key(sample, field):
    qs, rows = sample
    rows[0][field] = "unknown"
    with pytest.raises(ValueError, match="不符"):
        replay(qs, rows)


def test_hash_before_parse(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        read_rows(path, "0" * 64)
