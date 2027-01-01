from dataclasses import replace
from random import Random
from statistics import quantiles

import pytest

from taqclaw import comparison
from taqclaw.allocation import E1B, RANDOM, analyze_view, passes, planning, select
from taqclaw.budget import BUDGETS, RANKINGS, plans
from taqclaw.development import check_settings
from taqclaw.development_report import merge
from taqclaw.questions import Question


def roster():
    return [
        Question(
            str(i),
            str(i),
            "development",
            "Math" if method == "number" else "Logic",
            method,
            f"prompt {i}",
            "1",
        )
        for i, method in enumerate(("number", "boolean", "yes_no", "choice", "choice"))
    ]


def test_source_resampling(monkeypatch):
    qs = roster()
    qs[-1] = replace(qs[-1], source=qs[-2].source)
    values = {
        "a": dict(zip("01234", [0, 1, 0.5, 0, 0], strict=True)),
        "b": dict.fromkeys("01234", 0),
    }
    monkeypatch.setattr(comparison, "DRAWS", 500)
    result = comparison.PairedBootstrap(qs, values).compare("a", "b")
    assert result["Logic"]["sources"] == 3
    rng = Random(20270102)
    draws = []
    for _ in range(500):
        clusters = rng.choices([(1, 1), (0.5, 1), (0, 2)], k=3)
        draws.append(100 * sum(c for c, _ in clusters) / sum(n for _, n in clusters))
    cuts = quantiles(draws, n=40, method="inclusive")
    assert result["Logic"]["lower95_pp"] == cuts[1]
    assert result["macro"]["ci95_pp"] == [cuts[0] / 2, cuts[-1] / 2]


def test_policy_expectations(monkeypatch):
    monkeypatch.setattr(comparison, "DRAWS", 100)
    qs = roster()
    configs = {}
    rows = {}
    for name, bits in plans(RANKINGS, BUDGETS, True).items():
        outcomes = {}
        for q in qs:
            correct = (name == "TAQ-8" and q.task == "Math") or (
                name == "TAQ-24" and q.task == "Logic"
            )
            outcomes[q.id] = "correct" if correct else "missing"
            rows[name, q.id] = {
                "input_tokens": 5,
                "output_tokens": 15 if name == "TAQ-24" else 5,
            }
        configs[name] = {
            "k": None if name == "FP16" else bits.count(8),
            "outcomes": outcomes,
        }
    result = analyze_view(qs, configs, rows)
    p = result["policies"]
    assert result["best_e1b"] == "8/24"
    assert p["16/16"] == p["TAQ-16"]
    assert p["8/24"]["macro"] == 1
    assert p["8/24"]["overall"]["request_k"] == (8 + 4 * 24) / 5
    assert p[RANDOM]["macro"] == p[RANDOM]["overall"]["missing_rate"] == 0.5
    assert p[RANDOM]["overall"]["request_k"] == 16
    assert p[RANDOM]["overall"]["token_k"] == pytest.approx((8 + 2 * 24) / 3)
    assert p["8/24"]["vs"][RANDOM]["Math"]["wrong_to_correct"] == 0.5
    assert p["24/8"]["vs"][RANDOM]["Logic"]["correct_to_wrong"] == 2
    assert p["8/24"]["logic"]["choice"]["n"] == 2


def test_threshold_and_order():
    comparison = {t: {"delta_pp": -1, "lower95_pp": -1.99} for t in ("Math", "Logic")}
    assert passes(comparison)
    comparison["Logic"]["lower95_pp"] = -2
    assert not passes(comparison)
    comparison["Logic"].update(delta_pp=-1.01, lower95_pp=-1.99)
    assert not passes(comparison)
    results = {k: {"macro": 0.6, "mean_k": 16, "qualified": False} for k in E1B}
    assert select(results, E1B) is None
    for r in results.values():
        r["qualified"] = True
    assert select(results, E1B) == E1B[0]
    results[E1B[1]]["mean_k"] = 8
    assert select(results, E1B) == E1B[1]
    results[E1B[2]]["macro"] = 0.61
    assert select(results, E1B) == E1B[2]


def test_planning():
    qs = roster()[:2]
    assert planning(qs, {"0": 0, "1": 0})["reason"] == "no_observed_variation"
    plan = planning(qs, {"0": -1, "1": 0})
    assert plan["sources_at_observed_delta"] is None
    assert plan["sources_at_parity"] > 2


def test_join_full_ids():
    a, b = [replace(q, id="shared-prefix-" + q.id) for q in roster()[:2]]
    pilot = {("W4", a.id): {"configuration": "W4", "id": a.id}}
    new = {("W4", b.id): {"configuration": "W4", "id": b.id}}
    assert len(merge([a, b], ["W4"], pilot, new)) == 2
    for bad in ({}, pilot | new, {("W4", b.id): {"configuration": "W8", "id": b.id}}):
        with pytest.raises(ValueError):
            merge([a, b], ["W4"], pilot, bad)


def test_changed_inference():
    old = {
        "code": {"budget_sweep.py": "old", "inference.py": "unchanged"},
        "generation": {"sample": False},
    }
    check_settings(old, {**old, "code": {**old["code"], "budget_sweep.py": "new"}})
    with pytest.raises(ValueError):
        check_settings(old, {**old, "generation": {}})
    with pytest.raises(ValueError):
        check_settings(old, {**old, "code": {**old["code"], "inference.py": "changed"}})


def test_public_report_and_charts(tmp_path):
    from xml.etree import ElementTree

    from taqclaw.allocation import FIXED
    from taqclaw.budget import read_json
    from taqclaw.development_charts import draw

    docs = RANKINGS.parent
    report = read_json(docs / "g05-full-development.json")
    assert report["bit_maps"] == plans(RANKINGS, BUDGETS, True)
    assert report["records"] == 1704
    assert report["pilot"]["verified"] == 96
    assert report["remaining"]["verified"] == 1608
    assert report["remaining"]["reused_g04"] == 0
    assert report["bootstrap"] == {"seed": 20270102, "unit": "source", "draws": 10000}
    resources = report["resources"]
    assert resources["remaining"]["new_card_hours"] <= resources["charged_hours"] <= 3
    assert resources["charged_hours"] + resources["balance_hours"] == pytest.approx(3)
    for key, n, sources in (
        ("full", 284, 255),
        ("remaining", 268, 241),
        ("unseen_sources", 265, 239),
    ):
        view = report["views"][key]
        assert (view["n"], view["sources"]) == (n, sources)
        p = view["policies"]
        assert p["TAQ-16"] == p["16/16"]
        assert view["best_fixed"] == select(p, FIXED)
        assert view["best_e1b"] == select(p, E1B)
        assert view["best_taq"] == select(p, FIXED[:3])
        for task in ("Math", "Logic"):
            assert p[RANDOM]["tasks"][task]["accuracy"] == pytest.approx(
                (
                    p["TAQ-8"]["tasks"][task]["accuracy"]
                    + p["TAQ-24"]["tasks"][task]["accuracy"]
                )
                / 2
            )
        for name, result in p.items():
            assert result["overall"]["n"] == n
            assert result["overall"]["sources"] == sources
            assert result["macro"] == pytest.approx(
                sum(t["accuracy"] for t in result["tasks"].values()) / 2
            )
            if name != "FP16":
                assert result["qualified"] == passes(result["vs"]["FP16"])
            for ref, contrast in result["vs"].items():
                assert contrast["macro"]["delta_pp"] == pytest.approx(
                    100 * (result["macro"] - p[ref]["macro"])
                )
                for task, data in result["tasks"].items():
                    stats = contrast[task]
                    assert stats["items"] == data["n"]
                    assert stats["sources"] == data["sources"]
                    assert stats["wrong_to_correct"] - stats[
                        "correct_to_wrong"
                    ] == pytest.approx(
                        data["counts"]["correct"]
                        - p[ref]["tasks"][task]["counts"]["correct"]
                    )
        for name, methods in view["changes_vs_fp16_by_method"].items():
            for key, field in (
                ("lost", "correct_to_wrong"),
                ("gained", "wrong_to_correct"),
            ):
                assert sum(sum(m[key].values()) for m in methods.values()) == sum(
                    p[name]["vs"]["FP16"][t][field] for t in ("Math", "Logic")
                )
    draw(tmp_path, report["views"]["full"]["policies"])
    for suffix in ("accuracy", "oracle", "gaps"):
        path = tmp_path / f"g05-full-{suffix}.svg"
        assert ElementTree.parse(path).getroot().tag.endswith("svg")
        assert path.read_bytes() == (docs / path.name).read_bytes()
