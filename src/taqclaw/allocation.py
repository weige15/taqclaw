"""Task-level policies evaluated exclusively by lookup on paired responses."""

from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil
from statistics import NormalDist, mean, stdev

from .budget import name_for
from .comparison import PairedBootstrap
from .questions import TASKS

FIXED = ("TAQ-8", "TAQ-16", "TAQ-24", "W4", "W8")
E1B = ("8/24", "16/16", "24/8")
EXTREMES = ("0/32", "32/0")
RANDOM = "Random 8/24"
MIN_DELTA = -1
LOWER_BOUND = -2
REFERENCES = ("FP16", "TAQ-16", "TAQ-8", RANDOM)


def policies():
    # Each option has equal probability. A single option is deterministic.
    result = {name: {task: (name,) for task in TASKS} for name in (*FIXED, "FP16")}
    for pair in (*E1B, *EXTREMES):
        result[pair] = {
            task: (name_for(int(k)),)
            for task, k in zip(TASKS, pair.split("/"), strict=True)
        }
    result[RANDOM] = {task: ("TAQ-8", "TAQ-24") for task in TASKS}
    return result


def planning(questions, differences):
    """Ratio estimator influence by source. Keep the observed cluster size mix."""
    groups = defaultdict(list)
    for q in questions:
        groups[q.source].append(differences[q.id])
    delta = mean(differences.values())
    if len(groups) < 2:
        return {"reason": "too_few_sources"}
    residuals = [sum(ds) - len(ds) * delta for ds in groups.values()]
    sd = stdev(residuals) / mean(map(len, groups.values()))
    if not sd:
        return {"reason": "no_observed_variation"}
    z80 = NormalDist().inv_cdf(0.8)
    z95 = NormalDist().inv_cdf(0.95)

    def needed(effect):
        if effect <= MIN_DELTA / 100:
            return None
        return ceil(
            max(
                z80 * sd / (effect - MIN_DELTA / 100),
                (z95 + z80) * sd / (effect - LOWER_BOUND / 100),
            )
            ** 2
        )

    return {
        "source_sd_pp": 100 * sd,
        "sources_at_parity": needed(0),
        "sources_at_observed_delta": needed(delta),
    }


def metrics(questions, options, configurations, rows):
    counts = Counter()
    tokens = inputs = weighted = requests = 0
    scores = {}
    for q in questions:
        names = options[q.task]
        weight = 1 if len(names) == 1 else 1 / len(names)
        scores[q.id] = 0
        for name in names:
            config = configurations[name]
            outcome = config["outcomes"][q.id]
            counts[outcome] += weight
            scores[q.id] += weight * (outcome == "correct")
            row = rows[name, q.id]
            length = row["input_tokens"] + row["output_tokens"]
            inputs += weight * row["input_tokens"]
            tokens += weight * length
            k = config["k"] or 0
            requests += weight * k
            weighted += weight * k * length
    n = len(questions)
    result = {
        "n": n,
        "sources": len({q.source for q in questions}),
        "accuracy": counts["correct"] / n,
        "counts": dict(counts),
        "malformed_rate": counts["malformed"] / n,
        "truncated_rate": (counts["input_truncated"] + counts["output_truncated"]) / n,
        "missing_rate": counts["missing"] / n,
        "mean_input_tokens": inputs / n,
        "mean_output_tokens": (tokens - inputs) / n,
    }
    if options["Math"] != ("FP16",):
        result.update(
            request_k=requests / n,
            token_k=weighted / tokens,
            request_k_minus_16=requests / n - 16,
            token_k_minus_16=weighted / tokens - 16,
        )
    return result, scores


def paired(questions, report, scores, baseline, plan=False):
    for task in TASKS:
        items = [q for q in questions if q.task == task]
        diffs = {q.id: scores[q.id] - baseline[q.id] for q in items}
        # One policy is deterministic, or both are the identical random control.
        report[task].update(
            wrong_to_correct=sum(max(d, 0) for d in diffs.values()),
            correct_to_wrong=sum(max(-d, 0) for d in diffs.values()),
        )
        if plan:
            report[task]["validation_planning"] = planning(items, diffs)
    return report


def passes(report):
    return all(
        report[t]["delta_pp"] >= MIN_DELTA and report[t]["lower95_pp"] > LOWER_BOUND
        for t in TASKS
    )


def select(results, order):
    qualified = [name for name in order if results[name]["qualified"]]
    return min(
        qualified,
        key=lambda name: (-results[name]["macro"], results[name]["mean_k"]),
        default=None,
    )


def error_changes(questions, configurations):
    """Which errors replaced a correct FP16 answer and vice versa?"""
    reference = configurations["FP16"]["outcomes"]
    changes = {}
    for name in FIXED:
        outcomes = configurations[name]["outcomes"]
        by_method = defaultdict(lambda: {"lost": Counter(), "gained": Counter()})
        for q in questions:
            before, after = reference[q.id], outcomes[q.id]
            counts = by_method[q.method]
            if before == "correct" and after != "correct":
                counts["lost"][after] += 1
            if before != "correct" and after == "correct":
                counts["gained"][before] += 1
        changes[name] = dict(by_method)
    return changes


def analyze_view(questions, configurations, rows):
    groups = {task: [q for q in questions if q.task == task] for task in TASKS}
    methods = {
        method: [q for q in groups["Logic"] if q.method == method]
        for method in ("boolean", "yes_no", "choice")
    }
    results = {}
    scores = {}
    for name, options in policies().items():

        def summarize(items, options=options):
            return metrics(items, options, configurations, rows)[0]

        overall, scores[name] = metrics(questions, options, configurations, rows)
        tasks = {task: summarize(items) for task, items in groups.items()}
        results[name] = {
            "tasks": tasks,
            "logic": {method: summarize(items) for method, items in methods.items()},
            "overall": overall,
            # Round once so equal fractions reach the K and order tie breakers.
            "macro": float(
                mean(
                    Fraction(t["counts"].get("correct", 0)) / t["n"]
                    for t in tasks.values()
                )
            ),
            "mean_k": None
            if name == "FP16"
            else mean(t["request_k"] for t in tasks.values()),
        }
    bootstrap = PairedBootstrap(questions, scores)
    for name, result in results.items():
        result["vs"] = {
            ref: paired(
                questions,
                bootstrap.compare(name, ref),
                scores[name],
                scores[ref],
                ref == "FP16" and name != ref,
            )
            for ref in REFERENCES
        }
        if name != "FP16":
            result["qualified"] = passes(result["vs"]["FP16"])
    return {
        "n": len(questions),
        "sources": len({q.source for q in questions}),
        "best_fixed": select(results, FIXED),
        "best_taq": select(results, FIXED[:3]),
        "best_e1b": select(results, E1B),
        "policies": results,
        "changes_vs_fp16_by_method": error_changes(questions, configurations),
    }
