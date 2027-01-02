import json
from collections import Counter
from dataclasses import replace
from hashlib import sha256
from itertools import combinations

import pytest

from taqclaw import questions
from taqclaw.comparison import PairedBootstrap, compare
from taqclaw.evaluation import evaluate, read_predictions
from taqclaw.questions import (
    DATASETS,
    SPLITS,
    balanced_splits,
    g04_questions,
    make_question,
    read_public,
    source_overlap,
    validate,
)
from taqclaw.scoring import Prediction, grade, normalize, score


def item(i=0):
    return replace(
        make_question(DATASETS[0], f"Compute {i} + 1", str(i + 1)), split="development"
    )


def test_source_groups_and_router():
    rows = [
        make_question(DATASETS[-1], f"Story {i}\nOptions: {choice}", "(A)")
        for i in range(100)
        for choice in ("first", "second")
    ]
    validate(rows)
    assert source_overlap(rows) == 0
    assert len({q.id for q in rows}) == 200
    sets = [{q.source for q in rows if q.split == split} for split in SPLITS]
    assert all(sets) and sum(map(len, sets)) == 100
    assert all(a.isdisjoint(b) for a, b in combinations(sets, 2))
    assert rows[0] == make_question(DATASETS[-1], "Story 0\nOptions: first", "(A)")
    calls = []
    rows[0].route(calls.append)
    assert calls == [
        "Story 0\nOptions: first\n\nEnd with a separate line: Final answer: <A, B or C>"
    ]


def test_leaks_fail_even_with_changed_ids():
    q = item()
    other = replace(item(1), split="validation")
    with pytest.raises(ValueError, match="來源跨切分"):
        validate([q, replace(other, source=q.source)])
    with pytest.raises(ValueError, match="題目跨切分"):
        validate([q, replace(other, prompt="  " + q.prompt.swapcase())])
    with pytest.raises(ValueError, match="重複題號"):
        validate([q, replace(other, id=q.id)])


@pytest.mark.parametrize(
    "method,raw,expected",
    [
        ("number", "$1,200.50.", "2401/2"),
        ("number", "−0.25", "-1/4"),
        ("number", "+4/8", "1/2"),
        ("number", "1,20", None),
        ("number", "1/0", None),
        ("number", "2 or 3", None),
        ("number", "NaN", None),
        ("number", "1e6", None),
        ("boolean", " TRUE. ", "true"),
        ("boolean", "yes", None),
        ("yes_no", "nO.", "no"),
        ("yes_no", "false", None),
        ("choice", "(b).", "b"),
        ("choice", "C", "c"),
        ("choice", "D", None),
        ("choice", "(A", None),
        ("choice", "A or B", None),
    ],
)
def test_normalization(method, raw, expected):
    assert normalize(method, raw) == expected


@pytest.mark.parametrize(
    "text,status",
    [
        ("reason 2\nFinal answer: 1", "correct"),
        ("#### 1.0", "correct"),
        ("reason 1", "malformed"),
        ("reason\n   Final answer: 1", "correct"),
        ("reason\n  #### 2\nFinal answer: 1", "malformed"),
        ("Final answer: 1\nFinal answer: 1", "malformed"),
        ("Final answer: 2", "wrong"),
        ("  ", "missing"),
        ("Final answer:", "malformed"),
    ],
)
def test_grading(text, status):
    assert grade(item(), Prediction(item().id, text)) == status


def test_full_denominator_and_first_replay():
    rows = [item(i) for i in range(6)]
    replies = [
        Prediction(rows[0].id, "0"),
        Prediction(rows[0].id, "1"),
        Prediction(rows[1].id, "2", input_truncated=True),
        Prediction(rows[2].id, "3", output_truncated=True),
        Prediction(rows[3].id, "4"),
        Prediction(rows[4].id, "?"),
    ]
    result = score(rows, replies)
    assert result.summary() == {
        "items": 6,
        "correct": 1,
        "replays": 1,
        "errors": {
            "wrong": 1,
            "input_truncated": 1,
            "output_truncated": 1,
            "malformed": 1,
            "missing": 1,
        },
    }
    with pytest.raises(ValueError, match="題號"):
        score(rows, [Prediction("unknown")])
    with pytest.raises(ValueError, match="型別"):
        score(rows, [Prediction(rows[0].id, "1", "false")])
    with pytest.raises(ValueError, match="標準答案"):
        score([replace(rows[0], gold="?")], [])


def test_paired_bootstrap():
    a, b, c = [item(i) for i in range(3)]
    b = replace(b, source=a.source)
    logic = replace(make_question(DATASETS[1], "True and True", "True"), split=a.split)
    rows = [a, b, c, logic]
    left = score(rows, [Prediction(a.id, "1"), Prediction(logic.id, "True")])
    right = score(rows, [Prediction(c.id, "3")])
    for entry in compare(rows, left, left).values():
        assert entry["delta_pp"] == entry["lower95_pp"] == 0
        assert entry["ci95_pp"] == [0, 0]
    result = compare(rows, left, right)
    assert result == compare(rows[::-1], left, right)
    assert result["Math"] == {
        "items": 3,
        "sources": 2,
        "delta_pp": 0,
        "ci95_pp": [-100, 50],
        "lower95_pp": -100,
    }
    assert result["macro"]["delta_pp"] == 50
    assert result["macro"]["ci95_pp"] == [0, 75]
    with pytest.raises(ValueError, match="不一致"):
        compare(rows, left, score([a], []))
    with pytest.raises(ValueError, match="單一"):
        compare([a, b, replace(c, split="validation"), logic], left, right)


@pytest.mark.parametrize("one_source", [False, True])
def test_fractional_router_scores_keep_original_rounding(one_source):
    rows = [item(i) for i in range(10)]
    if one_source:
        rows = [replace(q, source=rows[0].source) for q in rows]
    scores = {
        "random": {q.id: 0.1 for q in rows},
        "zero": {q.id: 0 for q in rows},
    }
    result = PairedBootstrap(rows, scores).compare("random", "zero")["Math"]
    # Match the archived Python 3.11 left-to-right sum within and across sources.
    expected = 100 * 0.9999999999999999 / 10
    assert result["delta_pp"] == result["lower95_pp"] == expected
    assert result["ci95_pp"] == [expected, expected]


def test_file_verification(tmp_path, monkeypatch):
    path = tmp_path / "train.jsonl"
    data = b'{"question":"How many?", "answer":"Reason 10. #### 5"}'
    path.write_bytes(data)
    with pytest.raises(ValueError, match="SHA-256"):
        read_public(tmp_path)
    monkeypatch.setattr(
        questions, "DATASETS", (replace(DATASETS[0], digest=sha256(data).hexdigest()),)
    )
    assert read_public(tmp_path) == [make_question(DATASETS[0], "How many?", "5")]


@pytest.fixture
def pool():
    return [
        replace(
            make_question(d, f"{split} {d.method} {i} Options: A B C", gold),
            split=split,
        )
        for split in SPLITS
        for d, gold, n in zip(DATASETS, ("42", "True", "No", "(B)"), (20, 4, 4, 4))
        for i in range(n)
    ]


def test_selection_is_balanced_and_stable(pool):
    selected = balanced_splits(pool)
    assert selected == balanced_splits(pool[::-1])
    for split, rows in selected.items():
        assert {q.split for q in rows} == {split}
        assert Counter(q.task for q in rows) == {"Math": 12, "Logic": 12}
    dev = selected["development"]
    small = g04_questions(dev)
    assert small == g04_questions(dev[::-1])
    assert set(small) <= set(dev)
    assert len({q.source for q in small}) == 16
    assert Counter(q.method for q in small) == {
        "number": 8,
        "boolean": 3,
        "yes_no": 3,
        "choice": 2,
    }


def test_selection_rejects_invalid_pool(pool):
    with pytest.raises(ValueError, match="重複題號"):
        balanced_splits([*pool, replace(pool[0], split="validation")])
    with pytest.raises(ValueError, match="validation"):
        balanced_splits(
            [q for q in pool if q.split != "validation" or q.task == "Math"]
        )
    with pytest.raises(ValueError, match="開發題"):
        g04_questions(pool)
    dev = balanced_splits(pool)["development"]
    with pytest.raises(ValueError, match="來源不足"):
        g04_questions(
            [replace(q, source="common") if q.method == "choice" else q for q in dev]
        )


def test_offline_checkpoint(tmp_path, monkeypatch, pool):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("taqclaw.evaluation.read_public", lambda *_: pool)
    report = evaluate(False, None, None)
    run = tmp_path / "local/runs" / report["run_id"]
    assert json.loads((run / "report.json").read_text()) == report
    assert (
        sha256((run / "questions.jsonl").read_bytes()).hexdigest()
        == report["manifest_sha256"]
    )
    assert (
        sha256((run / "config.json").read_bytes()).hexdigest()
        == report["config_sha256"]
    )
    assert len(report["parser_check"]) == 4
    assert report["g04_sha256"] == sha256((run / "g04.jsonl").read_bytes()).hexdigest()
    assert report["source_overlap"] == 0
    for name in (*SPLITS, "g04"):
        filename = name + ".jsonl"
        private = [
            json.loads(line) for line in (run / filename).read_text().splitlines()
        ]
        router = [
            json.loads(line)
            for line in (run / "router" / filename).read_text().splitlines()
        ]
        assert router == [{"prompt": q["prompt"]} for q in private]
    for line in (run / "manifest.sha256").read_text().splitlines():
        digest, filename = line.split()
        assert digest == sha256((run / filename).read_bytes()).hexdigest()
    rows = balanced_splits(pool)["development"]
    first = next(q for q in rows if q.task == "Math")
    path = tmp_path / "answers.jsonl"
    path.write_text(json.dumps({"id": first.id, "text": "42"}))
    result = evaluate(False, path, path)
    assert result["run_id"] != report["run_id"]
    assert result["g04_sha256"] == report["g04_sha256"]
    assert result["candidate"]["errors"] == {"missing": 23}
    assert result["candidate"]["macro_accuracy"] == 1 / 24
    assert result["development"]["macro"]["ci95_pp"] == [0, 0]
    with pytest.raises(ValueError, match="第 2 行"):
        list(read_predictions(path.read_bytes() + b"\n{}"))


def test_public_cache_and_bbh_formats(tmp_path, monkeypatch):
    from io import BytesIO

    files = {}
    datasets = []
    for d, target in zip(DATASETS[1:], ("True", "No", "(C)")):
        text = f"{d.method} example Options: A B C"
        data = json.dumps({"examples": [{"input": text, "target": target}]}).encode()
        files["https://raw.githubusercontent.com/" + d.path] = data
        datasets.append(replace(d, digest=sha256(data).hexdigest()))
    monkeypatch.setattr(questions, "DATASETS", datasets)
    monkeypatch.setattr(
        questions, "urlopen", lambda url, timeout: BytesIO(files.pop(url))
    )
    with pytest.raises(FileNotFoundError):
        read_public(tmp_path)
    rows = read_public(tmp_path, fetch=True)
    assert not files
    assert [q.gold for q in rows] == ["True", "No", "(C)"]
    assert rows == read_public(tmp_path, fetch=True)
    assert rows == read_public(tmp_path)


def test_cli_rejects_non_development_ids(tmp_path, monkeypatch, capsys, pool):
    import sys

    from taqclaw.__main__ import main

    other = next(q for q in pool if q.split == "validation")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("taqclaw.evaluation.read_public", lambda *_: pool)
    path = tmp_path / "predictions.jsonl"
    path.write_text(json.dumps({"id": other.id, "text": "3"}))
    monkeypatch.setattr(sys, "argv", ["taqclaw", "evaluate", "--candidate", str(path)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "預測題號不在評測清單" in capsys.readouterr().err
    assert not (tmp_path / "local/runs").exists()
