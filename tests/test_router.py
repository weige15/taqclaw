import json
from collections import Counter
from pathlib import Path
from unittest.mock import Mock
from xml.etree import ElementTree

import pytest

from taqclaw import comparison, router_replay
from taqclaw.budget import read_json, roster
from taqclaw.development import FULL
from taqclaw.quantclaw import CONFIG, LABELS, VERSION, Router
from taqclaw.questions import DATASETS, TEMPLATE, Question
from taqclaw.router_charts import draw
from taqclaw.router_predictions import (
    DEFAULT,
    FULL_HASH,
    METHODS,
    MODES,
    POLICY,
    classify,
    load_frozen,
    split_prompt,
    summarize,
)
from taqclaw.router_replay import build, evaluate
from taqclaw.verification import digest, file_hash, write_json

PUBLIC = Path("docs/g05-quantclaw-router.json")


def test_pinned_config():
    assert file_hash(CONFIG) == VERSION["config_sha256"]
    types = read_json(CONFIG)["quant"]["taskTypes"]
    assert [t["id"] for t in types] == list(LABELS)
    for t in types:
        assert t["description"] and t["keywords"]
        assert not any("final answer" in kw.lower() for kw in t["keywords"])


@pytest.mark.parametrize("dataset,label", list(zip(DATASETS, LABELS, strict=True)))
def test_content_preserves_embedded_instructions_and_options(dataset, label):
    body = (
        TEMPLATE.format(question="example", form="number")
        + "\nOptions:\n(A) first\n(B) second"
    )
    prompt = TEMPLATE.format(question=body, form=dataset.form)
    assert split_prompt(prompt) == (body, label)
    with pytest.raises(ValueError):
        split_prompt(prompt + " changed")


def test_adapter_boundary_and_failure():
    adapter = Router.__new__(Router)
    adapter.engine = Mock()
    ranked = [{"task_id": key, "score": 1.1 - i / 10} for i, key in enumerate(LABELS)]
    adapter.engine.predict.return_value = {
        "predicted_task_type_id": "math",
        "confidence": 1.1,
        "top_k": ranked,
        "prompt": "sensitive",
    }
    assert adapter.predict("hello") == {
        "predicted_task_type_id": "math",
        "confidence": 1.1,
        "top_k": ranked,
    }
    adapter.engine.predict.assert_called_once_with("hello", top_k=4)
    with pytest.raises(TypeError):
        adapter.predict({"prompt": "hello"})
    adapter.engine.predict.return_value = {}
    failed = adapter.predict("bad result")
    adapter.engine.predict.side_effect = RuntimeError("sensitive")
    summary = summarize([failed, adapter.predict("exception")])
    assert summary["failures"] == {"KeyError": 1, "RuntimeError": 1}
    assert summary["fallback_rate"] == 1
    assert summary["requests"] == {"TAQ-8": 2}


def test_freeze_binds_prompt_order_predictions_and_summary(tmp_path):
    prompts = [
        TEMPLATE.format(question=str(i), form=d.form) for i, d in enumerate(DATASETS)
    ]
    router = Mock()
    router.predict.side_effect = lambda prompt: {"predicted_task_type_id": "math"}
    preds = classify(router, prompts)
    assert [call.args[0] for call in router.predict.call_args_list] == [
        "0",
        prompts[0],
        prompts[1],
        "1",
        "2",
        prompts[2],
        prompts[3],
        "3",
    ]
    manifest = {
        "version": VERSION,
        "policy": POLICY,
        "development_sha256": FULL_HASH,
        "prompts_sha256": digest(prompts),
    }
    summary = {
        "manifest_sha256": digest(manifest),
        "predictions_sha256": digest(preds),
        "modes": {m: summarize(rows) for m, rows in preds.items()},
    }
    for key, value in (
        ("manifest", manifest),
        ("predictions", preds),
        ("summary", summary),
    ):
        write_json(tmp_path / f"{key}.json", value)
    assert load_frozen(tmp_path, prompts)[2]["format"] == list(LABELS)
    with pytest.raises(ValueError):
        load_frozen(tmp_path, prompts[::-1])
    preds["content"][0]["ms"] += 1
    write_json(tmp_path / "predictions.json", preds)
    with pytest.raises(ValueError):
        load_frozen(tmp_path, prompts)


def test_cross_precision_errors_fallback_random_and_macro(monkeypatch):
    monkeypatch.setattr(comparison, "DRAWS", 100)
    qs = [
        Question(
            f"task/{i}",
            "source" + str(i),
            "development",
            d.task,
            d.method,
            str(i),
            "unused",
        )
        for i, d in enumerate(DATASETS)
    ]
    configs = {}
    rows = {}
    for name, k in (
        ("W8", 32),
        ("TAQ-8", 8),
        ("TAQ-16", 16),
        ("TAQ-24", 24),
        ("FP16", None),
    ):
        # TAQ-8 always correct here. W8 has longer completions.
        configs[name] = {
            "k": k,
            "outcomes": {q.id: "correct" if k == 8 else "wrong" for q in qs},
        }
        for q in qs:
            rows[name, q.id] = {"input_tokens": 1, "output_tokens": 3 if k == 32 else 1}
    labels = {
        "format": list(LABELS),
        "content": ["boolean", "math", None, "math"],
        "full": ["boolean"] * 4,
    }
    results, metrics = evaluate(qs, labels, configs, rows)
    assert results["oracle"]["macro"] == pytest.approx(2 / 3)
    assert results["oracle"]["overall"]["accuracy"] == 0.5
    assert results["content"]["request_k"] == 14
    assert results["random_content"]["macro"] == 0.75
    assert results["random_content"]["token_k"] == pytest.approx(
        (3 * 8 * 2 + 32 * 4) / (3 * 2 + 4)
    )
    assert results["random_oracle"]["macro"] == 0.5
    assert results["full"]["over_budget"]
    assert metrics["content"]["confusion"][2][-1] == 1
    errors = results["content"]["routing_errors"]
    assert errors["misclassification"] == {
        "count": 3,
        "changed_configuration": 2,
        "correct_to_wrong": 1,
        "wrong_to_correct": 1,
    }
    assert errors["fallback"]["wrong_to_correct"] == 1
    assert not metrics["full"]["classes"]["math"]["precision"]


def test_public_report_and_charts(tmp_path):
    report = read_json(PUBLIC)
    assert report["verification"]["bootstrap"] == {
        "draws": 10000,
        "seed": 20270102,
        "unit": "source",
    }
    assert report["manifest"]["version"] == VERSION
    assert report["new_gpu_hours"] == 0
    assert report["verification"]["records"] == 1704
    for field in ("prompt", "gold", "text", "generated_ids", "top_k"):
        assert f'"{field}":' not in json.dumps(report)
    policies = report["policies"]
    oracle = policies["oracle"]
    assert [
        (oracle["types"][k]["correct"], oracle["types"][k]["n"]) for k in LABELS
    ] == [(132, 142), (40, 51), (35, 42), (38, 49)]
    assert oracle["overall"]["correct"] == 245
    assert oracle["macro"] == pytest.approx(245 / 284)
    assert round(oracle["request_k"], 2) == 15.86
    assert round(oracle["token_k"], 2) == 14.64
    for mode in MODES:
        result = policies[mode]
        assert sum(map(sum, report["routers"][mode]["confusion"])) == 284
        assert result["request_k"] == pytest.approx(
            policies["random_" + mode]["request_k"]
        )
        assert result["qualified"] is False
        assert not result["over_budget"]
    assert policies["content"]["vs"]["random_content"]["macro"]["ci95_pp"][0] > 0
    assert report["routers"]["format"]["accuracy"] == 1
    draw(tmp_path, report)
    for name in ("accuracy", "confusion", "latency"):
        chart = tmp_path / f"g05-quantclaw-{name}.svg"
        ElementTree.parse(chart)
        assert chart.read_bytes() == PUBLIC.with_name(chart.name).read_bytes()


@pytest.mark.skipif(
    not (DEFAULT / "summary.json").exists() or not FULL.exists(),
    reason="local freeze and development records required",
)
@pytest.mark.parametrize("run", [DEFAULT, DEFAULT.with_name("quantclaw-check")])
def test_replay_local_records(run):
    if not (run / "summary.json").exists():
        pytest.skip("optional independent freeze unavailable")
    public = read_json(PUBLIC)
    assert_reproduced(build(run), public)
    questions = roster(FULL)
    _, _, labels = load_frozen(run, [q.prompt for q in questions])
    truth = [METHODS[q.method] for q in questions]
    selections = dict(router_replay.plans(questions, truth, labels))
    assert_selections(
        selections, {"oracle": truth, **labels}, public["manifest"]["policy"]
    )


def assert_selections(selections, modes, policy):
    for name, labels in modes.items():
        configs = [policy[label] for label in labels]
        assert selections[name] == [{config: 1} for config in configs]
        mix = {config: n / len(labels) for config, n in Counter(configs).items()}
        assert selections["random_" + name] == [mix] * len(labels)


def semantic_report(report):
    # load_frozen already verified both file digests against their own data.
    data = json.loads(json.dumps(report))
    data["manifest"].pop("cold_start_s")
    freeze = data["freeze"]
    for key in ("manifest_sha256", "predictions_sha256", "peak_rss_mib"):
        freeze.pop(key)
    for mode in MODES:
        for field in ("p50_ms", "p95_ms"):
            freeze["modes"][mode].pop(field, None)
    return data


def assert_reproduced(replay, public):
    actual, expected = map(semantic_report, (replay, public))
    for mode in MODES:
        assert actual["freeze"]["modes"][mode] == expected["freeze"]["modes"][mode]
        assert actual["routers"][mode] == expected["routers"][mode]
    assert actual["policies"] == expected["policies"]
    assert actual == expected


def test_valid_but_wrong_configuration():
    modes = {"content": ["math", "boolean"]}
    selections = dict(router_replay.plans([Mock(), Mock()], modes["content"], modes))
    assert_selections(selections, modes, POLICY)
    selections["content"][0] = {"TAQ-16": 1}
    with pytest.raises(AssertionError):
        assert_selections(selections, modes, POLICY)
    # Even swapping two valid assignments without changing counts is a regression.
    selections["content"] = [{"W8": 1}, {"TAQ-8": 1}]
    with pytest.raises(AssertionError):
        assert_selections(selections, modes, POLICY)


def test_latency_only():
    replay = read_json(PUBLIC)
    replay["freeze"]["modes"]["content"]["p50_ms"] += 1
    replay["freeze"]["predictions_sha256"] = digest("different timings")
    replay["manifest"]["cold_start_s"] += 2
    replay["freeze"]["manifest_sha256"] = digest(replay["manifest"])
    replay["freeze"]["peak_rss_mib"] += 10
    assert_reproduced(replay, read_json(PUBLIC))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    "change", ["label", "all_math", "configuration", "matrix", "score"]
)
def test_replay_drift_rejected(mode, change):
    replay = read_json(PUBLIC)
    replay["freeze"]["predictions_sha256"] = digest(change)
    details = replay["freeze"]["modes"][mode]
    public = read_json(PUBLIC)
    if change == "label":
        original = ["math", "logical_deduction"]
        changed = ["logical_deduction", "math"]
        # No change to class frequencies or selected models.
        public["freeze"]["modes"][mode]["labels_sha256"] = digest(original)
        details["labels_sha256"] = digest(changed)
    elif change == "all_math":
        details.update(summarize([{"predicted_task_type_id": "math"}] * 284))
    elif change == "configuration":
        details["requests"]["TAQ-16"] = details["requests"].pop("TAQ-8")
    elif change == "matrix":
        replay["routers"][mode]["confusion"][0][:2] = [0, 142]
    else:
        replay["policies"][mode]["macro"] -= 0.01
    with pytest.raises(AssertionError):
        assert_reproduced(replay, public)
