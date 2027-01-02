"""Exhaustive four-label lookup policies on the frozen development table."""

import csv
from io import StringIO
from itertools import product

from .allocation import MIN_DELTA, passes
from .comparison import PairedBootstrap
from .quantclaw import LABELS
from .questions import TASKS
from .ranking_plans import MATH
from .router_replay import quality
from .verification import write_atomic

# Product order is also the last tie breaker, including Shared before Math at K=8.
QUANTIZED = ("W4", "TAQ-8", "TAQ-16", "TAQ-24", "W8", MATH)


def frontier(rows):
    """Require a strict saving on a budget, even for higher accuracy."""

    def dominates(a, b):
        return (
            a["macro"] >= b["macro"]
            and a["request_k"] <= b["request_k"]
            and a["token_k"] <= b["token_k"]
            and (a["request_k"] < b["request_k"] or a["token_k"] < b["token_k"])
        )

    ordered = sorted(rows, key=lambda r: (r["request_k"], r["token_k"], -r["macro"]))
    kept = []
    for row in ordered:
        if not any(dominates(other, row) for other in kept):
            kept.append(row)
    return kept


def summarize(rows, cap):
    def best(candidates):
        return min(
            candidates,
            key=lambda r: (
                -r["macro"],
                r["request_k"],
                r["token_k"],
                r["configurations"],
            ),
            default=None,
        )

    point = [r for r in rows if r["point_pass"]]
    return {
        "count": len(rows),
        "point_pass": len(point),
        "request_pass": sum(r["request_k"] <= cap for r in rows),
        "token_pass": sum(r["token_k"] <= cap for r in rows),
        "min_request_k_at_point": min((r["request_k"] for r in point), default=None),
        "min_token_k_at_point": min((r["token_k"] for r in point), default=None),
        "budget_pass": sum(r["budget_pass"] for r in rows),
        "bootstrapped": sum(r["point_pass"] and r["budget_pass"] for r in rows),
        "qualified": sum(r["qualified"] for r in rows),
        "best_unconstrained": best(rows),
        "best_request": best(r for r in rows if r["request_k"] <= cap),
        "best_dual": best(r for r in rows if r["budget_pass"]),
        "best_qualified": best(r for r in rows if r["qualified"]),
        "frontier": frontier(rows),
    }


def search(table, truth, labels, mode):
    """Route only by labels. Score and screen against true tasks after lookup."""
    if set(labels) != set(LABELS):
        raise ValueError("本次凍結預測應涵蓋四類且無 fallback")
    cap = table.plan["max_k"]
    qs = table.questions
    fp = {q.id: int(table.configs["FP16"]["outcomes"][q.id] == "correct") for q in qs}
    groups = {t: [q.id for q in qs if q.task == t] for t in TASKS}
    baseline = {t: sum(fp[key] for key in ids) for t, ids in groups.items()}
    w8 = table.configs["W8"]["outcomes"]
    results, survivors = [], {}
    math_pass = math_subset = 0
    for names in product(QUANTIZED, repeat=len(LABELS)):
        mapping = dict(zip(LABELS, names, strict=True))
        options = [{mapping[label]: 1} for label in labels]
        stats, scores = quality(qs, truth, options, table.configs, table.rows)
        point = {
            task: 100 * (group["correct"] - baseline[task]) >= MIN_DELTA * group["n"]
            for task, group in stats["tasks"].items()
        }
        if point["Math"]:
            # If even W8 misses the paired lower bound, no subset of its
            # correct Math responses can pass it on the same source draws.
            math_pass += 1
            math_subset += all(
                not scores[k] or w8[k] == "correct" for k in groups["Math"]
            )
        row = {
            "mode": mode,
            **mapping,
            "configurations": len(set(names)),
            **{f"{t}_accuracy": stats["tasks"][t]["accuracy"] for t in TASKS},
            "macro": stats["macro"],
            "request_k": stats["request_k"],
            "token_k": stats["token_k"],
            "point_pass": all(point.values()),
            "budget_pass": max(stats["request_k"], stats["token_k"]) <= cap,
            "qualified": False,
        }
        if row["point_pass"] and row["budget_pass"]:
            survivors[len(results)] = scores
        results.append(row)

    intervals = []
    if survivors:
        bootstrap = PairedBootstrap(qs, {"FP16": fp, **survivors})
        for index in survivors:
            comparison = bootstrap.compare(index, "FP16")
            results[index]["qualified"] = passes(comparison)
            intervals.append({"mapping": results[index], "vs_fp16": comparison})

    return {
        "at_most_two": summarize([r for r in results if r["configurations"] <= 2], cap),
        "all": summarize(results, cap),
        "math_point_pass": math_pass,
        "math_point_pass_subset_of_w8": math_subset,
        "paired": intervals,
    }, results


def write_mappings(path, rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    write_atomic(path, stream.getvalue())
