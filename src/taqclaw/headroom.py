"""Evaluator-only hindsight choices and paired TAQ-8 / W8 diagnostics."""

from collections import Counter

from .budget_stability import distribution
from .quantclaw import LABELS
from .questions import TASKS
from .task_replay import OUTCOMES, SHARED

PAIR = (SHARED, "W8")
CATEGORIES = {
    (True, True): "both_correct",
    (True, False): "only_taq8",
    (False, True): "only_w8",
    (False, False): "both_wrong",
}


def hindsight(table, names):
    """Prefer the lowest K correct choice, breaking ties by the supplied order."""
    ordered = sorted(names, key=lambda c: table.configs[c]["k"])
    return [
        next(
            (c for c in ordered if table.configs[c]["outcomes"][q.id] == "correct"),
            ordered[0],
        )
        for q in table.questions
    ]


def diagnostic_rows(table, truth, chosen):
    """Private rows contain no prompts, gold answers, or generated text."""
    records = []
    for q, label, prediction, config in zip(
        table.questions, truth, table.labels, chosen, strict=True
    ):
        pair = {}
        for name in PAIR:
            row = table.rows[name, q.id]
            pair[name] = {
                "outcome": table.configs[name]["outcomes"][q.id],
                "input_tokens": row["input_tokens"],
                "output_tokens": row["output_tokens"],
            }
        correct = tuple(pair[name]["outcome"] == "correct" for name in PAIR)
        records.append(
            {
                "id": q.id,
                "task": q.task,
                "type": label,
                "prediction": prediction,
                "selected": config,
                "category": CATEGORIES[correct],
                **pair,
            }
        )
    return records


def counts(records):
    pairs = Counter((r["category"], r["selected"]) for r in records)
    totals = Counter(r["category"] for r in records)
    recoverable = pairs["only_w8", SHARED]
    harmful = pairs["only_taq8", "W8"]
    flips = totals["only_w8"] + totals["only_taq8"]
    same = pairs["both_correct", "W8"] + pairs["both_wrong", "W8"]
    return {
        "n": len(records),
        **{key: totals[key] for key in CATEGORIES.values()},
        "disagreements": flips,
        "a_right": flips - recoverable - harmful,
        "a_missed": recoverable + harmful,
        "recoverable_by_w8": recoverable,
        "harmful_w8": harmful,
        "useful_w8": pairs["only_w8", "W8"],
        "w8_same_correctness": same,
        "w8_no_gain": same + harmful,
    }


def profile(records):
    result = {}
    for name in (*PAIR, "A"):
        values = [r[r["selected"] if name == "A" else name] for r in records]
        states = Counter(v["outcome"] for v in values)
        result[name] = {
            "counts": {key: states[key] for key in OUTCOMES},
            **{
                key: distribution([v[key] for v in values])
                for key in ("input_tokens", "output_tokens")
            },
        }
    return result


def complementarity(records):
    groups = {"all": records}
    for key, labels in (("task", TASKS), ("type", LABELS)):
        for label in labels:
            groups[label] = [r for r in records if r[key] == label]
    flips = [r for r in records if r["category"] in ("only_taq8", "only_w8")]
    return {
        "groups": {name: counts(group) for name, group in groups.items()},
        "profiles": {
            "all": profile(records),
            "disagreements": profile(flips),
            "a_missed": profile(
                [r for r in flips if r[r["selected"]]["outcome"] != "correct"]
            ),
            "only_taq8": profile([r for r in flips if r["category"] == "only_taq8"]),
            "only_w8": profile([r for r in flips if r["category"] == "only_w8"]),
        },
    }
