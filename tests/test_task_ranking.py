import json
from pathlib import Path
from xml.etree import ElementTree

import pytest

from taqclaw import ranking_plans, task_charts, task_ranking, task_replay
from taqclaw.budget import RANKINGS, plans, read_json
from taqclaw.development import FULL, supervise
from taqclaw.ranking_plans import MATH, scoped_plans
from taqclaw.verification import file_hash, write_json


def test_distinct_maps():
    shared = scoped_plans(RANKINGS, [8], False, "shared")["TAQ-8"]
    math = scoped_plans(RANKINGS, [8], False, "Math")[MATH]
    assert shared == plans(RANKINGS, [8], False)["TAQ-8"]
    assert [i for i, b in enumerate(math) if b == 8] == [0, 10, 12, 23, 26, 27, 29, 30]
    assert [i for i, b in enumerate(shared) if b == 8] == [
        0,
        17,
        23,
        25,
        26,
        27,
        29,
        30,
    ]
    assert [i for i in range(32) if shared[i] != math[i]] == [10, 12, 17, 25]
    assert math.count(4) == 24
    for scope, ks, fp16 in [
        ("Math", [16], False),
        ("Math", [8], True),
        ("Logic", [8], False),
    ]:
        with pytest.raises(ValueError):
            scoped_plans(RANKINGS, ks, fp16, scope)


@pytest.mark.parametrize(
    "change", ["seed", "scope", "simulation", "map", "missing", "order", "short"]
)
def test_math_rejects_changes(change, tmp_path, monkeypatch):
    data = read_json(RANKINGS)
    ranking = data["rankings"]["Math"]
    if change == "seed":
        ranking["settings"]["seed"] += 1
    elif change == "scope":
        ranking["scope"] = "shared"
    elif change == "simulation":
        ranking["simulation"] = True
    elif change == "map":
        ranking["bit_map"] = data["rankings"]["shared"]["bit_map"]
    elif change == "missing":
        del ranking["bit_map"]["8"]
    elif change == "short":
        ranking["bit_map"]["8"].pop()
    else:
        ranking["ranking"].reverse()
    path = tmp_path / "ranking.json"
    write_json(path, data)
    with pytest.raises(ValueError, match="原始排名"):
        scoped_plans(path, [8], False, "Math")
    monkeypatch.setattr(ranking_plans, "RANKING_HASH", file_hash(path))
    with pytest.raises(ValueError, match=MATH):
        scoped_plans(path, [8], False, "Math")


def test_half_hour_limit(tmp_path):
    assert file_hash(task_ranking.PLAN) == task_ranking.PLAN_HASH
    limit = read_json(task_ranking.PLAN)["limit_seconds"]
    assert limit == 1800
    write_json(
        tmp_path / "sessions.json",
        [{"seconds": 1600, "timing_complete": True, "exit_code": 1}],
    )
    with pytest.raises(SystemExit, match="剩餘"):
        supervise(tmp_path, [], limit=limit)


@pytest.mark.parametrize(
    "worker", ["budget_sweep.py", "ranking_plans.py", "inference.py"]
)
def test_worker_version_is_independent_of_settings(worker, monkeypatch):
    # Exercise the regression even on a checkout without the private run.
    settings = read_json(PUBLIC)["settings"]
    monkeypatch.setattr(task_ranking, "protocol", dict)
    monkeypatch.setattr(
        task_ranking, "expected_settings", lambda _: read_json(PUBLIC)["settings"]
    )
    task_ranking.check_math_settings(settings)
    settings["code"][worker] = "a" * 64
    with pytest.raises(ValueError, match=MATH):
        task_ranking.check_math_settings(settings)


@pytest.mark.skipif(
    not FULL.exists() or not (task_ranking.DEFAULT / "summary.json").exists(),
    reason="local G05.5 inputs required",
)
def test_original_records_and_settings(monkeypatch):
    plan, predictions, _, questions, maps, rows = task_ranking.inputs()
    assert len(rows) == 1704 and len(predictions) == len(questions) == 284
    from taqclaw.router_predictions import METHODS

    truth = [METHODS[q.method] for q in questions]
    maps.update(scoped_plans(RANKINGS, [8], False, "Math"))
    options = {
        key: items for key, items, _ in task_replay.choices(plan, truth, predictions)
    }

    def per_request_k(policy, mode):
        return [maps[next(iter(o))].count(8) for o in options[f"{policy}.{mode}"]]

    for mode in ("oracle", "content"):
        assert (
            per_request_k("A", mode)
            == per_request_k("B", mode)
            == per_request_k("C", mode)
        )
    expected = task_ranking.expected_settings(plan)
    task_ranking.check_math_settings(expected)
    assert expected["code"] == read_json(PUBLIC)["settings"]["code"]
    for worker in ("budget_sweep.py", "ranking_plans.py", "inference.py"):
        changed = expected["code"] | {worker: "a" * 64}
        with pytest.raises(ValueError, match=MATH):
            task_ranking.check_math_settings(expected | {"code": changed})
    for field, value in [
        ("gpu", expected["gpu"] | {"uuid": "another-card"}),
        ("simulation", 0),
        ("scope", "shared"),
        ("bit_maps", {MATH: maps["TAQ-8"]}),
        ("generation", {}),
        ("prompt_hashes", {}),
        ("tokenizer_revision", "changed"),
    ]:
        with pytest.raises(ValueError):
            task_ranking.check_math_settings({**expected, field: value})
    alternate = task_ranking.DEFAULT.with_name("quantclaw-check")
    if (alternate / "summary.json").exists():
        monkeypatch.setattr(task_ranking, "DEFAULT", alternate)
        with pytest.raises(ValueError, match="原始凍結"):
            task_ranking.inputs()


def test_same_k_random_and_routing(monkeypatch):
    from taqclaw import comparison
    from taqclaw.questions import DATASETS, Question
    from taqclaw.task_replay import evaluate, paired

    monkeypatch.setattr(comparison, "DRAWS", 100)
    plan = read_json(task_ranking.PLAN)
    # One flip each way on misclassified items. Two configurations have K=8
    # but different answer quality and different sequence lengths.
    qs = [
        Question(
            str(i), str(i), "development", d.task, d.method, f"sample {i}", "unused"
        )
        for i, d in enumerate(DATASETS)
    ]
    labels = ["logical_deduction", "web_of_lies", "web_of_lies", "math"]
    maps = plans(RANKINGS, [8, 16, 32], True) | scoped_plans(
        RANKINGS, [8], False, "Math"
    )
    lengths = {"TAQ-8": 2, MATH: 4, "W8": 6}
    rows = {}
    configs = {}
    for name, bits in maps.items():
        configs[name] = {
            "k": None if name == "FP16" else bits.count(8),
            "bit_map": bits,
            "outcomes": {q.id: "correct" if name == MATH else "wrong" for q in qs},
        }
        for q in qs:
            rows[name, q.id] = {
                "input_tokens": 1,
                "output_tokens": lengths.get(name, 2) - 1,
                "seconds": 1,
            }
    results, router = evaluate(plan, qs, labels, configs, rows)
    assert router["accuracy"] == 0.25
    assert results["B.content"]["routing"]["configuration_accuracy"] == 1
    c = results["C.content"]
    assert c["routing"]["configuration_accuracy"] == 0.5
    assert c["routing"]["totals"] == {
        "count": 3,
        "changed_configuration": 2,
        "changed_k": 0,
        "changed_positions": 2,
        "correct_to_wrong": 1,
        "wrong_to_correct": 1,
    }
    assert c["routing"]["errors"]["math->logical_deduction"]["correct_to_wrong"] == 1
    assert c["routing"]["errors"]["logical_deduction->math"]["wrong_to_correct"] == 1
    assert c["quality_pass"] and not c["budget_pass"] and not c["qualified"]
    random = results["C.random"]
    assert random["requests"] == c["requests"] == {MATH: 1, "TAQ-8": 1, "W8": 2}
    assert random["macro"] == 0.25
    assert random["request_k"] == 20
    assert random["token_k"] == pytest.approx((8 * 6 + 32 * 12) / 18)
    assert random["outcome_counts"]["Logic"]["wrong"] == 2.25
    changes, flips = paired(qs, configs, labels, results[MATH]["vs"]["TAQ-8"]["Math"])
    assert changes["logical_deduction"]["gained"] == 1
    assert changes["math"]["delta_pp"] == 100
    assert {row["id"] for row in flips} == {"0", "3"}


def test_completed_generation_never_launches_worker(tmp_path, monkeypatch):
    from unittest.mock import Mock

    monkeypatch.setattr(task_ranking, "ROOT", tmp_path)
    monkeypatch.setattr(task_ranking, "RUN", tmp_path / "sweep")
    task_ranking.RUN.mkdir()
    write_json(task_ranking.RUN / "summary.json", {})
    verify = Mock()
    supervisor = Mock(side_effect=AssertionError("GPU launched twice"))
    monkeypatch.setattr(task_ranking, "verify_math", verify)
    monkeypatch.setattr(task_ranking, "supervise", supervisor)
    task_ranking.generate(read_json(task_ranking.PLAN))
    verify.assert_called_once()
    supervisor.assert_not_called()


PUBLIC = Path("docs/g05-task-ranking.json")


def test_public_task_ranking(tmp_path):
    report = read_json(PUBLIC)
    plan = read_json(task_ranking.PLAN)
    assert report["protocol_sha256"] == file_hash(task_ranking.PLAN)
    assert report["protocol"] == plan
    assert report["verification"]["records"] == 1988
    assert report["verification"]["math"]["verified"] == 284
    assert report["verification"]["math"]["reused_g04"] == 0
    assert report["settings"]["scope"] == "Math"
    assert report["settings"]["simulation"] is False
    for name, sha in task_ranking.G056_WORKER.items():
        assert report["settings"]["code"][name] == sha
    assert report["bit_maps"][MATH] == scoped_plans(RANKINGS, [8], False, "Math")[MATH]
    assert 0 < report["resources"]["charged_seconds"] <= 1800
    assert report["router"]["correct"] == 227
    policies = report["policies"]
    assert len(policies) == 14
    assert policies["A.content"]["overall"]["correct"] == 245
    assert policies["C.content"]["requests"] == {MATH: 141, "TAQ-8": 50, "W8": 93}
    assert policies["C.oracle"]["requests"] == {MATH: 142, "TAQ-8": 49, "W8": 93}
    for key in "ABC":
        actual, control = policies[key + ".content"], policies[key + ".random"]
        assert actual["requests"] == control["requests"]
        assert actual["request_k"] == pytest.approx(control["request_k"])
        assert actual["request_k"] == policies["A.content"]["request_k"]
        for task in ("Math", "Logic"):
            expected = (
                sum(
                    n * policies[config]["tasks"][task]["accuracy"]
                    for config, n in actual["requests"].items()
                )
                / 284
            )
            assert control["tasks"][task]["accuracy"] == pytest.approx(expected)
        errors = actual["routing"]
        assert errors["totals"]["count"] == 57
        assert errors["totals"]["changed_k"] == 0
        for field in ("changed_configuration", "changed_positions"):
            assert errors["totals"][field] == (9 if key == "C" else 0)
        assert errors["errors"]["math->logical_deduction"]["count"] == 5
        assert errors["errors"]["logical_deduction->math"]["count"] == 4
        assert errors["errors"]["boolean->web_of_lies"]["count"] == 48
    for name, r in policies.items():
        if name == "FP16":
            continue
        assert r["quality_pass"] == all(
            r["vs"]["FP16"][t]["delta_pp"] >= -1
            and r["vs"]["FP16"][t]["lower95_pp"] > -2
            for t in ("Math", "Logic")
        )
        assert r["budget_pass"] == (max(r["request_k"], r["token_k"]) <= 16)
        assert r["qualified"] == (r["quality_pass"] and r["budget_pass"])
    for kind, delta in report["paired"].items():
        counts = [policies[c]["types"][kind]["correct"] for c in (MATH, "TAQ-8")]
        assert delta["gained"] - delta["lost"] == counts[0] - counts[1]
        assert sum(delta["transitions"].values()) == delta["items"]
    for field in ("prompt", "text", "gold", "generated_ids", "id", "top_k", "outcomes"):
        assert f'"{field}":' not in json.dumps(report)
    task_charts.draw(tmp_path, report)
    for key in ("layers", "accuracy", "paired"):
        path = tmp_path / f"g05-task-{key}.svg"
        ElementTree.parse(path)
        assert path.read_bytes() == PUBLIC.with_name(path.name).read_bytes()


@pytest.mark.skipif(
    not (task_ranking.RUN / "summary.json").exists(),
    reason="complete local G05.6 run required",
)
def test_task_replay_local_records():
    report, flips = task_replay.build()
    assert report == read_json(PUBLIC)
    assert (
        len({f["id"] for f in flips})
        == len(flips)
        == sum(r["gained"] + r["lost"] for r in report["paired"].values())
    )
    assert all(
        (row["shared"] == "correct") != (row["math"] == "correct") for row in flips
    )
