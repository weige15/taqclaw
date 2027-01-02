"""Replay the preregistered G05.6 mappings without loading models or classifying."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import fsum
from pathlib import Path

from .allocation import passes
from .budget import load_records, read_json
from .budget_report import analyze
from .comparison import PairedBootstrap
from .development import exclusive_run
from .development_report import merge
from .questions import TASKS, Question
from .ranking_plans import MATH
from .router_predictions import METHODS
from .router_replay import diagnostics, quality
from .task_ranking import PLAN_HASH, REFERENCE, ROOT, RUN, inputs, verify_math
from .verification import digest, write_json

SHARED = "TAQ-8"
OUTCOMES = (
    "correct",
    "wrong",
    "malformed",
    "output_truncated",
    "input_truncated",
    "missing",
)


def choices(plan, truth, labels):
    n = len(truth)
    for config in plan["fixed"]:
        yield config, [{config: 1}] * n, {config: n}
    for name, policy in plan["policies"].items():
        for mode, keys in (("oracle", truth), ("content", labels)):
            selected = [policy[key] for key in keys]
            counts = dict(Counter(selected))
            yield f"{name}.{mode}", [{config: 1} for config in selected], counts
            if mode == "content":
                # Uniform permutation preserves each model count, even at equal K.
                mix = {config: count / n for config, count in counts.items()}
                yield f"{name}.random", [mix] * n, counts


def routing(questions, truth, labels, policy, configs):
    errors = defaultdict(Counter)
    for q, actual, predicted in zip(questions, truth, labels, strict=True):
        if actual == predicted:
            continue
        before, after = policy[actual], policy[predicted]
        a, b = configs[before], configs[after]
        was = a["outcomes"][q.id] == "correct"
        now = b["outcomes"][q.id] == "correct"
        counts = errors[f"{actual}->{predicted}"]
        counts["count"] += 1
        counts["changed_configuration"] += before != after
        counts["changed_k"] += a["k"] != b["k"]
        counts["changed_positions"] += a["bit_map"] != b["bit_map"]
        counts["correct_to_wrong"] += was and not now
        counts["wrong_to_correct"] += now and not was
    totals = {
        key: sum(v[key] for v in errors.values())
        for key in (
            "count",
            "changed_configuration",
            "changed_k",
            "changed_positions",
            "correct_to_wrong",
            "wrong_to_correct",
        )
    }
    return {
        "configuration_accuracy": (len(questions) - totals["changed_configuration"])
        / len(questions),
        "totals": totals,
        "errors": dict(errors),
    }


def details(questions, selections, configs, rows):
    statuses = {task: defaultdict(list) for task in TASKS}
    times = []
    for q, options in zip(questions, selections, strict=True):
        for name, p in options.items():
            statuses[q.task][configs[name]["outcomes"][q.id]].append(p)
            times.append(p * rows[name, q.id]["seconds"])
    return {
        "outcome_counts": {
            task: {key: fsum(group[key]) for key in OUTCOMES}
            for task, group in statuses.items()
        },
        "generation_seconds": fsum(times),
    }


def evaluate(plan, questions, labels, configs, rows):
    truth = [METHODS[q.method] for q in questions]
    router = diagnostics(truth, labels)
    results, scores = {}, {}
    for name, options, counts in choices(plan, truth, labels):
        result, scores[name] = quality(questions, truth, options, configs, rows)
        result.update(details(questions, options, configs, rows))
        result["requests"] = counts
        result["choices_sha256"] = digest(options)
        results[name] = result
    scores["zero"] = {q.id: 0 for q in questions}
    bootstrap = PairedBootstrap(questions, scores)
    for name, result in results.items():
        refs = ["FP16", SHARED, "A.content"]
        policy, _, mode = name.partition(".")
        if mode:
            refs.extend([policy + ".oracle", policy + ".random"])
            if policy == "C":
                refs.append("B." + mode)
            if mode == "content":
                result["routing"] = routing(
                    questions, truth, labels, plan["policies"][policy], configs
                )
        result["accuracy_pct"] = bootstrap.compare(name, "zero")
        result["vs"] = {
            ref: bootstrap.compare(name, ref)
            for ref in dict.fromkeys(refs)
            if ref != name
        }
        if name != "FP16":
            result["quality_pass"] = passes(result["vs"]["FP16"])
            result["budget_pass"] = not result["over_budget"]
            result["qualified"] = result["quality_pass"] and result["budget_pass"]
    return results, router


def paired(questions, configs, labels, math_interval):
    """Reuse the full Math draws. Deduction alone needs its own source roster."""
    before, after = (configs[name]["outcomes"] for name in (SHARED, MATH))
    reports, flips = {}, []
    for kind in ("math", "logical_deduction"):
        group = [q for q in questions if METHODS[q.method] == kind]
        states = Counter()
        for q, label in zip(questions, labels, strict=True):
            if METHODS[q.method] != kind:
                continue
            a, b = before[q.id], after[q.id]
            states[f"{a}->{b}"] += 1
            if (a == "correct") != (b == "correct"):
                flips.append(
                    {
                        "id": q.id,
                        "type": kind,
                        "predicted": label,
                        "shared": a,
                        "math": b,
                    }
                )
        interval = math_interval
        if kind == "logical_deduction":
            scores = {
                name: {
                    q.id: int(configs[name]["outcomes"][q.id] == "correct")
                    for q in group
                }
                for name in (SHARED, MATH)
            }
            interval = PairedBootstrap(group, scores).compare(MATH, SHARED)["Logic"]
        reports[kind] = {
            **interval,
            "transitions": dict(states),
            "gained": sum(f["type"] == kind and f["math"] == "correct" for f in flips),
            "lost": sum(f["type"] == kind and f["shared"] == "correct" for f in flips),
        }
    return reports, flips


@dataclass
class ReplayTable:
    plan: dict
    labels: list[str]
    questions: list[Question]
    configs: dict
    rows: dict
    verification: dict
    meta: dict
    new: dict


def verified_table():
    """Shared CPU replay boundary. Keep all per-question data local."""
    plan, labels, meta, questions, maps, old = inputs()
    with exclusive_run(ROOT) as lock:
        new = verify_math(lock)
        settings = read_json(RUN / "settings.json")
        extra, _ = load_records(RUN, questions, settings)
    maps = maps | settings["bit_maps"]
    rows = merge(questions, maps, old, extra)
    if len(rows) != 1988 or len(maps) != 7:
        raise ValueError("需要 284 × 7 筆紀錄")
    configs = analyze(questions, maps, rows)["configurations"]
    verification = {
        "records": len(rows),
        "pilot": meta["pilot"],
        "remaining": meta["remaining"],
        "math": new["verification"],
    }
    return ReplayTable(plan, labels, questions, configs, rows, verification, meta, new)


def build():
    table = verified_table()
    plan, meta, new = table.plan, table.meta, table.new
    results, router = evaluate(
        plan, table.questions, table.labels, table.configs, table.rows
    )
    reference = read_json(REFERENCE)
    if any(router[key] != reference["routers"]["content"][key] for key in router):
        raise ValueError("Content Only 分類統計與 G05.5 不符")
    for mode, name in (
        ("oracle", "oracle"),
        ("content", "content"),
        ("random", "random_content"),
    ):
        actual = results["A." + mode]
        expected = reference["policies"][name]
        if any(
            actual[key] != expected[key]
            for key in ("tasks", "types", "overall", "macro", "request_k", "token_k")
        ):
            raise ValueError("A 與 G05.5 結果不符")
        if actual["vs"]["FP16"] != expected["vs"]["FP16"]:
            raise ValueError("A 的成對區間與 G05.5 不符")
    paired_report, flips = paired(
        table.questions,
        table.configs,
        table.labels,
        results[MATH]["vs"][SHARED]["Math"],
    )
    resources = new["resources"]
    resources["charged_hours"] = resources["charged_seconds"] / 3600
    resources["balance_seconds"] = plan["limit_seconds"] - resources["charged_seconds"]
    resources["historical"] = {
        run: meta["resources"][run]["configurations"] for run in ("pilot", "remaining")
    }
    return {
        "scope": "development only, single ranking seed, exploratory",
        "protocol_sha256": PLAN_HASH,
        "protocol": plan,
        "verification": table.verification,
        "settings": new["settings"],
        "bit_maps": {name: c["bit_map"] for name, c in table.configs.items()},
        "resources": resources,
        "token_weight": meta["token_weight"],
        "router": router,
        "policies": results,
        "paired": paired_report,
    }, flips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--flips",
        action="store_true",
        help="把翻轉題號及評分狀態另存於 local/，不含原文",
    )
    args = parser.parse_args()
    try:
        report, flips = build()
        from .task_charts import draw

        args.out.mkdir(parents=True, exist_ok=True)
        draw(args.out, report)
        write_json(args.out / "g05-task-ranking.json", report)
        if args.flips:
            path = Path("local/g05-task-flips.json")
            write_json(path, flips)
            print(f"{len(flips)} 題翻轉已存於 {path}")
    except BlockingIOError:
        parser.error("另一個程序正在生成或查驗紀錄，請等它完成後再執行。")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print("1,988 筆已核對       Math   Logic   Macro    請求 K   Token K   品質   預算")
    for name, result in report["policies"].items():
        values = [result["tasks"][t]["accuracy"] for t in TASKS] + [result["macro"]]
        print(f"{name:16}", *(f"{v:7.2%}" for v in values), end=" ")
        if name == "FP16":
            print("  參考")
        else:
            print(
                f"{result['request_k']:8.2f} {result['token_k']:8.2f}",
                *(
                    "  通過" if result[k] else "  未達"
                    for k in ("quality_pass", "budget_pass")
                ),
            )


if __name__ == "__main__":
    main()
