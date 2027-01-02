"""CPU-only unit tests, public artifact checks, and exact replay when available."""

import csv
import json
import sys
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree

import pytest

from taqclaw import comparison, feasibility, task_ranking
from taqclaw.budget import read_json
from taqclaw.budget_stability import draw_metrics, stability
from taqclaw.headroom import PAIR, counts, hindsight
from taqclaw.mapping_search import QUANTIZED, frontier, search
from taqclaw.quantclaw import LABELS
from taqclaw.questions import DATASETS, Question
from taqclaw.verification import file_hash

PUBLIC = Path("docs/g05-feasibility.json")
CSV = PUBLIC.with_name("g05-feasibility-mappings.csv")


def roster():
    return [
        Question(str(i), str(i), "development", d.task, d.method, f"item {i}", "unused")
        for i, d in enumerate(DATASETS)
    ]


def test_oracle_prefers_lowest_k_and_stable_ties():
    # No configuration succeeds on the last question.
    questions = roster()
    configs = {}
    for name, k, wins in [
        ("W4", 0, "0"),
        ("TAQ-8", 8, "01"),
        ("Math-TAQ-8", 8, "012"),
        ("TAQ-16", 16, "0"),
        ("TAQ-24", 24, "2"),
        ("W8", 32, "02"),
    ]:
        configs[name] = {
            "k": k,
            "outcomes": {
                q.id: "correct" if q.id in wins else "wrong" for q in questions
            },
        }
    table = SimpleNamespace(questions=questions, configs=configs)
    assert hindsight(table, PAIR) == ["TAQ-8", "TAQ-8", "W8", "TAQ-8"]
    assert hindsight(table, QUANTIZED) == ["W4", "TAQ-8", "Math-TAQ-8", "W4"]


def test_no_gain_includes_harm_and_same_correctness():
    records = [
        {"category": category, "selected": name}
        for category, name in product(
            ("both_correct", "only_taq8", "only_w8", "both_wrong"), PAIR
        )
    ]
    stats = counts(records)
    assert stats["w8_no_gain"] == 3
    assert stats["w8_same_correctness"] == stats["a_missed"] == stats["a_right"] == 2
    assert stats["recoverable_by_w8"] == stats["harmful_w8"] == stats["useful_w8"] == 1


def test_frontier_requires_saving_and_no_other_increase():
    def row(score, request, token):
        return {"macro": score, "request_k": request, "token_k": token}

    keep = [row(0.90, 1, 3), row(0.85, 2, 2), row(0.80, 2, 2), row(0.70, 4, 1)]
    dominated = [row(0.90, 1, 4), row(0.85, 3, 2), row(0.80, 2, 3)]
    assert frontier(dominated + keep[::-1]) == keep


def test_screen_then_bootstrap_at_inclusive_budget(monkeypatch):
    monkeypatch.setattr(comparison, "DRAWS", 20)
    qs = roster()
    configs, rows = {}, {}
    for name, k in zip((*QUANTIZED, "FP16"), (0, 8, 16, 24, 32, 8, None), strict=True):
        configs[name] = {
            "k": k,
            "outcomes": {q.id: "correct" if name != "W4" else "wrong" for q in qs},
        }
        for q in qs:
            rows[name, q.id] = {"input_tokens": 1, "output_tokens": 1}
    table = SimpleNamespace(
        plan={"max_k": 16}, questions=qs, configs=configs, rows=rows
    )
    report, mappings = search(table, LABELS, LABELS, "truth")
    expected = [r for r in mappings if r["point_pass"] and r["budget_pass"]]
    assert expected and [p["mapping"] for p in report["paired"]] == expected
    assert report["all"]["qualified"] == len(expected)
    fixed = {r["math"]: r for r in mappings if r["configurations"] == 1}
    assert fixed["TAQ-16"]["qualified"]
    assert not fixed["W4"]["point_pass"] and not fixed["W8"]["budget_pass"]
    assert not fixed["W4"]["qualified"] and not fixed["W8"]["qualified"]


def test_whole_source_draws_and_unequal_denominators(monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(comparison, "DRAWS", 100)
    qs = roster()
    qs[2] = replace(qs[2], source=qs[1].source)
    # The two questions sharing a source are the only W8 requests.
    values = {
        key: dict(zip([q.id for q in qs], v, strict=True))
        for key, v in {
            "A.content": [1, 0, 0, 0],
            "w8": [0, 1, 1, 0],
            "tokens": [2, 3, 4, 1],
            "w8_tokens": [0, 3, 4, 0],
        }.items()
    }
    paired = comparison.PairedBootstrap(qs, values)
    samples = [draw_metrics(paired.tasks, i, 16) for i in range(1, 101)]
    assert {(r["logic_n"], r["w8_count"]) for r in samples} == {(2, 0), (3, 2), (4, 4)}
    for r in samples:
        assert r["macro"] == 0.5
        n = 1 + r["logic_n"]
        assert r["request_k"] == (8 * n + 24 * r["w8_count"]) / n
        if r["logic_n"] == 4:
            assert r["task_equal_k"] == 20
            assert r["token_k"] == (8 * 2 + 32 * 14) / 16
            assert r["task_equal_k"] != r["request_k"]
    stats = stability(paired, 16)
    assert stats["distributions"]["macro"]["n"] == 100
    assert stats["observed"]["request_k"] == 20
    assert stats["observed"]["token_k"] == (8 * 3 + 32 * 7) / 10


def test_public_exhaustive_search():
    data = read_json(PUBLIC)
    with CSV.open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 * 6**4
    for mode in ("truth", "content"):
        group = data["mappings"][mode]
        by_label = [r for r in rows if r["mode"] == mode]
        assert [tuple(r[k] for k in LABELS) for r in by_label] == list(
            product(QUANTIZED, repeat=4)
        )
        for r in by_label:
            assert int(r["configurations"]) == len({r[k] for k in LABELS})
            math, logic = float(r["Math_accuracy"]), float(r["Logic_accuracy"])
            assert float(r["macro"]) == pytest.approx((math + logic) / 2)
            assert (r["point_pass"] == "True") == (
                math >= 134 / 142 - 0.01 and logic >= 108 / 142 - 0.01
            )
            assert (r["budget_pass"] == "True") == (
                max(float(r["request_k"]), float(r["token_k"])) <= 16
            )
            assert r["qualified"] == "False"
        assert group["at_most_two"]["count"] == 216
        assert group["math_point_pass"] == group["math_point_pass_subset_of_w8"] == 216
        for limit in ("at_most_two", "all"):
            s = group[limit]
            assert s["bootstrapped"] == s["qualified"] == 0
            assert s["best_qualified"] is None
            assert s["best_dual"]["macro"] == (245 if mode == "truth" else 246) / 284
        assert len(group["all"]["frontier"]) == (13 if mode == "truth" else 17)


def test_public_gates_headroom_and_budgets():
    data = read_json(PUBLIC)
    assert data["new_gpu_hours"] == 0
    assert (
        file_hash(feasibility.HISTORY)
        == data["history_sha256"]
        == feasibility.HISTORY_HASH
    )
    previous = read_json(feasibility.HISTORY)
    assert data["verification"] == previous["verification"]
    assert data["verification"]["records"] == 1988
    for name, r in data["controls"].items():
        ref = previous["policies"][name]
        assert all(
            r[k] == ref[k]
            for k in ("macro", "request_k", "token_k", "requests", "tasks")
        )
        if name != "FP16":
            assert not r["quality_pass"]
            for t in ("Math", "Logic"):
                task = r["vs_fp16"][t]
                assert all(task[k] == v for k, v in ref["vs"]["FP16"][t].items())
                assert task["net_correct"] == pytest.approx(
                    r["tasks"][t]["correct"]
                    - data["controls"]["FP16"]["tasks"][t]["correct"]
                )
    assert data["controls"]["W8"]["vs_fp16"]["Math"]["failed"] == ["lower95"]
    a = data["controls"]["A.content"]
    assert a["vs_fp16"]["Math"]["failed"] == ["point", "lower95"]
    assert a["vs_fp16"]["Logic"]["failed"] == []
    assert a["vs_fp16"]["Math"]["validation_planning"]["sources_at_parity"] == 1313
    groups = data["complementarity"]["groups"]
    assert [
        groups["all"][k] for k in ("both_correct", "only_taq8", "only_w8", "both_wrong")
    ] == [215, 14, 30, 25]
    for k, v in groups["all"].items():
        assert (
            v
            == sum(groups[label][k] for label in LABELS)
            == groups["Math"][k] + groups["Logic"][k]
        )
    assert groups["Math"]["a_missed"] == 6 and groups["Logic"]["a_missed"] == 8
    oracle = data["hindsight"]["two"]
    assert (
        oracle["tasks"]["Math"]["correct"] == 138
        and oracle["tasks"]["Logic"]["correct"] == 121
    )
    assert (
        oracle["requests"]["W8"] == 30
        and oracle["quality_pass"]
        and oracle["budget_pass"]
    )
    assert oracle["request_k"] == pytest.approx(8 + 24 * 30 / 284)
    assert oracle["token_k"] == pytest.approx(10.44012539)
    assert data["hindsight"]["six"]["overall"]["correct"] == 272
    budget = data["budget"]
    assert budget["max_w8_requests"] == 94
    assert budget["over_counts"] == {
        "request_over": 3823,
        "token_over": 36,
        "either_over": 3823,
    }
    for key in ("request_k", "token_k"):
        bins = budget["histograms"][key]
        assert sum(x["count"] for x in bins) == 10000
        assert (
            sum(x["count"] for x in bins if x["upper"] > 16)
            == budget["over_counts"][key[:-1] + "over"]
        )
        assert budget["observed"][key] == a[key]
        assert data["offline_traffic"]["development"][key] == pytest.approx(a[key])
    assert (
        data["offline_traffic"]["one_more_lies"]["request_k"]
        < 16
        < data["offline_traffic"]["two_more_lies"]["request_k"]
    )
    assert data["offline_traffic"]["balanced_logic"]["request_k"] == 16


def test_public_artifacts_are_aggregate_only():
    for key in (
        "id",
        "source",
        "prompt",
        "gold",
        "text",
        "generated_ids",
        "outcomes",
        "uuid",
        "predicted_task_type_id",
    ):
        assert f'"{key}":' not in PUBLIC.read_text()
    for chart in ("budget", "request", "token", "complementarity"):
        path = PUBLIC.with_name(f"g05-feasibility-{chart}.svg")
        assert (
            ElementTree.parse(path).find("{http://www.w3.org/2000/svg}title")
            is not None
        )


@pytest.mark.skipif(
    not (task_ranking.RUN / "summary.json").exists(), reason="local G05.6 run required"
)
def test_cli_rebuilds_public_artifacts_and_private_diagnostics(monkeypatch, tmp_path):
    private = tmp_path / "private.json"
    out = tmp_path / "public"
    monkeypatch.setattr(feasibility, "DIAGNOSTICS", private)
    monkeypatch.setattr(
        sys, "argv", ["feasibility", "--out", str(out), "--diagnostics"]
    )
    feasibility.main()
    files = [PUBLIC, CSV, *PUBLIC.parent.glob("g05-feasibility-*.svg")]
    assert {p.name for p in out.iterdir()} == {p.name for p in files}
    for path in files:
        assert (out / path.name).read_bytes() == path.read_bytes()
    diagnostics = json.loads(private.read_text())
    assert len(diagnostics) == len({r["id"] for r in diagnostics}) == 284
    assert private.stat().st_mode & 0o077 == 0
    assert counts(diagnostics) == read_json(PUBLIC)["complementarity"]["groups"]["all"]
    artifacts = "".join(p.read_text() for p in out.iterdir())
    assert all(r["id"] not in artifacts for r in diagnostics)
