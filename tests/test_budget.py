"""CPU-only checks for shared precision sweeps and deterministic offline replay."""

import json
from collections import Counter
from dataclasses import asdict, replace
from xml.etree import ElementTree

import pytest

from taqclaw import budget
from taqclaw.budget import (
    BUDGETS,
    RANKINGS,
    check_record,
    load_records,
    plans,
    read_json,
    roster,
)
from taqclaw.budget_charts import draw
from taqclaw.budget_report import analyze, check_g05, resources
from taqclaw.questions import Question
from taqclaw.verification import digest, file_hash, write_json


def test_fixed_prefixes():
    maps = plans(RANKINGS, list(reversed(BUDGETS)), True)
    assert list(maps) == ["W4", "TAQ-8", "TAQ-16", "TAQ-24", "W8", "FP16"]
    order = read_json(RANKINGS)["rankings"]["shared"]["ranking"]
    last = set()
    for k, bits in zip(BUDGETS, list(maps.values())[:-1], strict=True):
        chosen = {i for i, b in enumerate(bits) if b == 8}
        assert chosen == set(order[:k]) and last <= chosen
        assert bits.count(4) == 32 - k
        last = chosen
    assert maps["FP16"] == [16] * 32
    assert plans(RANKINGS, [1], False) == {"TAQ-1": [4] * 30 + [8, 4]}
    assert plans(RANKINGS, [], True) == {"FP16": [16] * 32}


@pytest.mark.parametrize("ks", [[], [-1], [33], [8, 8], [True]])
def test_invalid_k(ks):
    with pytest.raises(ValueError):
        plans(RANKINGS, ks, False)


@pytest.mark.parametrize(
    "mutation", ["top", "shared", "seed", "synthetic", "permutation", "bits"]
)
def test_ranking_rejection(tmp_path, monkeypatch, mutation):
    data = read_json(RANKINGS)
    shared = data["rankings"]["shared"]
    if mutation == "top":
        data["simulation"] = True
    elif mutation == "shared":
        shared["simulation"] = True
    elif mutation == "seed":
        shared["settings"]["seed"] += 1
    elif mutation == "synthetic":
        shared["ranking"] = data["g04_synthetic"]
    elif mutation == "permutation":
        shared["ranking"][1] = shared["ranking"][0]
    else:
        shared["bit_map"]["8"].reverse()
    path = tmp_path / "ranking.json"
    write_json(path, data)
    with pytest.raises(ValueError, match="原始排名檔"):
        plans(path, BUDGETS, True)
    monkeypatch.setattr(budget, "RANKING_HASH", file_hash(path))
    with pytest.raises(ValueError):
        plans(path, BUDGETS, True)


def question(key, task="Math"):
    method, gold = ("number", "3") if task == "Math" else ("boolean", "True")
    return Question(key, key, "development", task, method, "prompt " + key, gold)


def test_only_development(tmp_path):
    path = tmp_path / "roster.jsonl"
    q = question("a")
    for wrong in ([], [q, q], [replace(q, split="validation")], [replace(q, gold="?")]):
        path.write_text("".join(json.dumps(asdict(item)) + "\n" for item in wrong))
        with pytest.raises(ValueError):
            roster(path)
    path.write_text(json.dumps(asdict(q)))
    assert roster(path) == [q]


def answer(text, tokens=2, *, input_truncated=False, output_truncated=False):
    return {
        "text": text,
        "output_tokens": tokens,
        "input_tokens": 3,
        "input_truncated": input_truncated,
        "output_truncated": output_truncated,
    }


def test_current_scores_keep_zeroes_and_use_macro():
    qs = [question(str(i)) for i in range(5)] + [question("b", "Logic")]
    values = [
        answer("Final answer: 6/2"),
        answer("3 dollars"),
        answer(""),
        answer("", 0, input_truncated=True),
        answer("3", 512, output_truncated=True),
        answer("True"),
    ]
    rows = {("W4", q.id): r for q, r in zip(qs, values, strict=True)}
    result = analyze(qs, {"W4": [4] * 32}, rows)
    assert not result["oracle"]
    w4 = result["configurations"]["W4"]
    assert w4["n"] == 6 and w4["macro"] == 0.6
    assert w4["tasks"]["Math"] == {
        "n": 5,
        "accuracy": 0.2,
        "malformed_rate": 0.2,
        "truncated_rate": 0.4,
        "counts": {
            "correct": 1,
            "missing": 1,
            "malformed": 1,
            "input_truncated": 1,
            "output_truncated": 1,
        },
        "mean_output_tokens": 518 / 5,
        "no_marker_rate": 0.8,
    }
    assert "vs_fp16" not in w4
    rows.pop(("W4", "0"))
    with pytest.raises(ValueError, match="不完整"):
        analyze(qs, {"W4": [4] * 32}, rows)


def test_paired_flips_oracle_and_svg(tmp_path):
    qs = [question("a"), question("b"), question("c", "Logic"), question("d", "Logic")]
    maps = plans(RANKINGS, BUDGETS, True)
    correct = {
        "W4": "a",
        "TAQ-8": "b",
        "TAQ-16": "ac",
        "TAQ-24": "cd",
        "W8": "abcd",
        "FP16": "abc",
    }
    rows = {
        (name, q.id): answer(
            q.gold if q.id in keys else "bad", 4 if q.task == "Math" else 2
        )
        for name, keys in correct.items()
        for q in reversed(qs)
    }
    report = analyze(qs, maps, rows)
    assert "prompt " not in json.dumps(report)
    assert report["configurations"]["TAQ-8"]["plus_8"]["Math"] == {
        "gained": ["b"],
        "lost": ["a"],
        "wrong_to_correct": 1,
        "correct_to_wrong": 1,
        "delta": 0,
    }
    assert report["configurations"]["W4"]["vs_fp16"]["macro_delta"] == -0.5
    pairs = report["oracle"]
    assert [p["macro"] for p in pairs] == [0.75, 0.75, 0.5, 0, 0.5]
    assert [p["delta_vs_fixed"] for p in pairs] == [0.25, 0.25, 0, -0.5, 0]
    assert all(p["request_k"] == p["mean_k"] == 16 for p in pairs)
    assert pairs[0]["token_k"] == 32 * 5 / 12
    assert pairs[0]["changes_vs_fixed"]["Logic"]["gained"] == ["d"]
    assert pairs[1]["changes_vs_fixed"]["Math"]["lost"] == ["a"]
    assert pairs[2]["role"] == "baseline" and pairs[2]["token_k"] == 16
    draw(tmp_path, report)
    files = sorted(tmp_path.glob("*.svg"))
    hashes = [file_hash(p) for p in files]
    assert len(files) == 2
    for path in files:
        assert ElementTree.parse(path).getroot().tag.endswith("svg")
    draw(tmp_path, report)
    assert hashes == [file_hash(p) for p in files]


@pytest.fixture
def saved(tmp_path):
    q = question("a")
    config = {
        "bit_maps": {"FP16": [16] * 32},
        "generation": {"max_new_tokens": 3, "eos_token_id": [1]},
        "max_input_tokens": 4,
        "prompt_hashes": {"a": "hash"},
        "input_lengths": {"a": 3},
        "vocab_size": 4,
    }
    fingerprint = digest(config)
    params = {str(i): digest(i) for i in range(291)}
    proof = {"run_sha256": fingerprint, "before": params, "after": params.copy()}
    write_json(tmp_path / "FP16.json", proof)
    row = {
        **answer("3"),
        "id": "a",
        "task": "Math",
        "configuration": "FP16",
        "status": "ok",
        "prompt_sha256": "hash",
        "generated_ids": [2, 1],
        "run_sha256": fingerprint,
        "evidence_sha256": digest(proof),
    }
    row["record_sha256"] = digest(row)
    return q, config, proof, row


def test_resume_only_verified_pairs(tmp_path, saved):
    q, config, proof, row = saved
    questions = [q, question("b")]
    output = tmp_path / "outputs.jsonl"
    assert load_records(tmp_path, questions, config)[0] == {}
    line = json.dumps(row) + "\n"
    output.write_text(line)
    assert load_records(tmp_path, questions, config)[0] == {("FP16", "a"): row}
    output.write_text(line * 2)
    with pytest.raises(ValueError, match="重複"):
        load_records(tmp_path, questions, config)
    output.write_text(line.replace('"3"', '"2"'))
    with pytest.raises(ValueError, match="逐題"):
        load_records(tmp_path, questions, config)
    output.write_text(line)
    proof["after"]["0"] = digest(1)
    write_json(tmp_path / "FP16.json", proof)
    with pytest.raises(ValueError, match="FP16"):
        load_records(tmp_path, questions, config)


@pytest.mark.parametrize(
    "change",
    [
        {"task": "Logic"},
        {"input_tokens": 2},
        {"prompt_sha256": "other"},
        {"evidence_sha256": "other"},
        {"run_sha256": "other"},
        {"generated_ids": [1, 1]},
        {"generated_ids": [4, 1]},
        {"generated_ids": [2, 2]},
        {"output_truncated": True},
        {"status": "exception"},
    ],
)
def test_bad_record_even_with_updated_checksum(saved, change):
    q, config, proof, row = saved
    row.pop("record_sha256")
    row.update(change)
    row["record_sha256"] = digest(row)
    with pytest.raises(ValueError):
        check_record(row, q, config, digest(config), digest(proof))


def test_resource_estimate_counts_overhead_once():
    rows = {("W4", "a"): {"seconds": 2}, ("W4", "b"): {"seconds": 4}}
    event = {
        "configuration": "W4",
        "seconds": 10,
        "peak_allocated": 2,
        "peak_reserved": 3,
    }
    r = resources(rows, [event, {**event, "seconds": 1, "error": "retry"}], [])
    assert r["new_card_hours"] == 11 / 3600
    assert r["estimate_284_hours"] == (5 + 3 * 284) / 3600
    with pytest.raises(ValueError):
        resources(rows, [], [])


def test_review_artifacts_are_consistent(tmp_path):
    """Review the published summary without local prompts, generations or torch."""
    docs = RANKINGS.parent
    report = read_json(docs / "g05-budget-sweep.json")
    check_g05(report)
    ids = report["question_ids"]
    assert len(set(ids["Math"] + ids["Logic"])) == 16
    maps = plans(RANKINGS, BUDGETS, True)
    results = report["configurations"]
    for name, bits in maps.items():
        result = results[name]
        assert result["bit_map"] == bits
        assert result["bit_map_sha256"] == digest(bits)
        assert set(result["outcomes"]) == set(ids["Math"] + ids["Logic"])
        for task, keys in ids.items():
            outcomes = [result["outcomes"][key] for key in keys]
            metrics = result["tasks"][task]
            assert len(keys) == metrics["n"] == 8
            assert metrics["counts"] == Counter(outcomes)
            assert metrics["accuracy"] == outcomes.count("correct") / 8
            assert (
                result["vs_fp16"][task]["delta"]
                == metrics["accuracy"] - results["FP16"]["tasks"][task]["accuracy"]
            )
            if name not in ("W4", "FP16"):
                diff = result["plus_8"]
                previous = results[diff["reference"]]
                assert previous["k"] + 8 == result["k"]
                assert (
                    diff[task]["delta"]
                    == metrics["accuracy"] - previous["tasks"][task]["accuracy"]
                )
        assert (
            result["macro"] == list(result["outcomes"].values()).count("correct") / 16
        )
    for pair in report["oracle"]:
        correct = sum(
            results[budget.name_for(k)]["outcomes"][key] == "correct"
            for task, k in pair["k"].items()
            for key in ids[task]
        )
        assert pair["macro"] == correct / 16
    draw(tmp_path, report)
    for chart in tmp_path.glob("*.svg"):
        assert chart.read_bytes() == (docs / chart.name).read_bytes()
    report["oracle"][1]["mean_k"] = 15
    with pytest.raises(ValueError, match="Oracle"):
        check_g05(report)


def test_g04_reuse_requires_identical_conditions(monkeypatch):
    old = {
        "model": "model",
        "revision": "pinned",
        "source_files": {"weights": "original"},
        "source_dtype": "bfloat16",
        "runtime_dtype": "float16",
        "attention": "sdpa",
        "quantization": {"group_size": 128},
        "prompt_hashes": {"a": "tokens"},
        "template_sha256": "template",
        "date_string": "26 Jul 2024",
        "seed": 20270104,
        "batch_size": 1,
        "max_input_tokens": 1024,
        "cross_request_prefix_cache": False,
        "generation": {"do_sample": False},
        "packages": {"torch": "2.8.0", "transformers": "4.57.3"},
    }
    config = {**old, "questions_sha256": budget.QUESTION_HASH}
    with pytest.raises(ValueError, match="非固定"):
        budget.check_g04(config, old)
    monkeypatch.setattr(budget, "G04_RUN", digest(old))
    budget.check_g04(config, old)
    for key in old.keys() - {"packages"}:
        with pytest.raises(ValueError, match=key):
            budget.check_g04({**config, key: None}, old)
    with pytest.raises(ValueError, match="torch"):
        budget.check_g04({**config, "packages": {"torch": "other"}}, old)


def test_hard_exit_after_verified_output(tmp_path, saved):
    import sys

    from taqclaw.budget_usage import Attempt, attempts
    from taqclaw.development import supervise

    q, config, _, row = saved
    row.pop("record_sha256")
    row["seconds"] = 0.0
    row["record_sha256"] = digest(row)
    program = """
import os, sys
from pathlib import Path
from taqclaw.budget_usage import Attempt
from taqclaw.verification import write_atomic
root = Path(sys.argv[1])
attempt = Attempt(root, "FP16", 2)
attempt.save(128, 256)
write_atomic(root / "outputs.jsonl", sys.argv[2])
os._exit(87)
"""
    command = [sys.executable, "-c", program, str(tmp_path), json.dumps(row) + "\n"]
    assert supervise(tmp_path, command) == 87
    rows, _ = load_records(tmp_path, [q, question("b")], config)
    assert rows == {("FP16", "a"): row}
    missing = [key for key in ("a", "b") if ("FP16", key) not in rows]
    assert missing == ["b"]
    retry = Attempt(tmp_path, "FP16", len(missing))
    retry.save(100, 200, timing_complete=True)
    usage = resources(rows, attempts(tmp_path), [])
    assert usage["timing_complete"] is False
    assert usage["configurations"]["FP16"]["peak_reserved"] == 256
    assert (
        read_json(tmp_path / "sessions.json")[0]["seconds"]
        >= attempts(tmp_path)[0]["seconds"]
    )
