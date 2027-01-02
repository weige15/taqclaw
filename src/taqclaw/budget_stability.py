"""A's precision usage on the same whole-source draws as the paired scores."""

from collections import Counter, defaultdict
from math import ceil, fsum
from statistics import mean, quantiles

from .quantclaw import LABELS
from .questions import TASKS


def distribution(values):
    if not values:
        return None
    if len(values) == 1:
        cuts = values * 39
    else:
        cuts = quantiles(values, n=40, method="inclusive")
    return {
        "n": len(values),
        "mean": mean(values),
        "p50": cuts[19],
        "p95": cuts[37],
        "ci95": [cuts[0], cuts[-1]],
        "min": min(values),
        "max": max(values),
    }


def budget_columns(table, chosen):
    """Integer contributions, summed over the same sources as A's correct counts."""
    columns = {"w8": {}, "tokens": {}, "w8_tokens": {}}
    for q, name in zip(table.questions, chosen, strict=True):
        row = table.rows[name, q.id]
        tokens = row["input_tokens"] + row["output_tokens"]
        columns["w8"][q.id] = int(name == "W8")
        columns["tokens"][q.id] = tokens
        columns["w8_tokens"][q.id] = tokens if name == "W8" else 0
    return columns


def draw_metrics(tasks, i, cap):
    # PairedBootstrap stores (source count, item counts, column sums) per task.
    # Position 0 holds the original sample and is excluded from the distribution.
    sizes = {t: tasks[t][1][i] for t in TASKS}
    counts = {t: tasks[t][2] for t in TASKS}
    n = sum(sizes.values())

    def total(name):
        return sum(c[name][i] for c in counts.values())

    accuracy = {t: counts[t]["A.content"][i] / sizes[t] for t in TASKS}
    w8 = total("w8")
    tokens = total("tokens")
    request_k = (8 * n + 24 * w8) / n
    token_k = (8 * tokens + 24 * total("w8_tokens")) / tokens
    return {
        "math_n": sizes["Math"],
        "logic_n": sizes["Logic"],
        "math_accuracy": accuracy["Math"],
        "logic_accuracy": accuracy["Logic"],
        "macro": mean(accuracy.values()),
        "w8_count": w8,
        "w8_share": w8 / n,
        "request_k": request_k,
        "task_equal_k": mean(8 + 24 * counts[t]["w8"][i] / sizes[t] for t in TASKS),
        "token_k": token_k,
        "request_over": int(request_k > cap),
        "token_over": int(token_k > cap),
        "either_over": int(max(request_k, token_k) > cap),
    }


def stability(bootstrap, cap):
    tasks = bootstrap.tasks
    point = draw_metrics(tasks, 0, cap)
    n = point["math_n"] + point["logic_n"]
    samples = defaultdict(list)
    for i in range(1, len(tasks["Math"][1])):
        for key, value in draw_metrics(tasks, i, cap).items():
            samples[key].append(value)
    # Quarter-K bins (lo, hi] put exactly 16 on the passing side.
    histograms = {}
    for key in ("request_k", "token_k"):
        bins = Counter(ceil(v * 4) for v in samples[key])
        histograms[key] = [
            {"upper": edge / 4, "count": bins[edge]}
            for edge in range(min(bins), max(bins) + 1)
        ]
    return {
        "observed": point,
        "max_w8_requests": n * (cap - 8) // 24,
        "max_w8_share": (cap - 8) / 24,
        "distributions": {key: distribution(v) for key, v in samples.items()},
        "over_counts": {
            key: sum(v) for key, v in samples.items() if key.endswith("_over")
        },
        "histograms": histograms,
    }


def traffic(questions, truth, columns, scores):
    """Reweight empirical within-type outcomes and lengths, holding A fixed."""
    groups = {label: [] for label in LABELS}
    for q, label in zip(questions, truth, strict=True):
        groups[label].append(q.id)
    rates = {
        name: [mean(values[k] for k in group) for group in groups.values()]
        for name, values in (columns | {"score": scores}).items()
    }
    observed = [len(group) for group in groups.values()]
    m, b, w, d = observed
    scenarios = {
        "development": observed,
        "one_more_lies": [m, b, w + 1, d - 1],
        "two_more_lies": [m, b, w + 2, d - 2],
        "math_60pct": [1.5 * (b + w + d), b, w, d],
        "math_40pct": [2 * (b + w + d) / 3, b, w, d],
        "balanced_logic": [3, 1, 1, 1],
        "more_boolean": [10, 5, 3, 2],
        "more_lies": [10, 3, 5, 2],
        "more_deduction": [10, 3, 2, 5],
    }
    result = {}
    for scenario, weights in scenarios.items():
        shares = [weight / sum(weights) for weight in weights]

        def weighted(key, start=0, shares=shares):
            return fsum(
                x * p for x, p in zip(rates[key][start:], shares[start:], strict=True)
            )

        w8 = weighted("w8")
        logic = weighted("score", 1) / sum(shares[1:])
        result[scenario] = {
            "request_shares": dict(zip(LABELS, shares, strict=True)),
            "w8_share": w8,
            "request_k": 8 + 24 * w8,
            "token_k": 8 + 24 * weighted("w8_tokens") / weighted("tokens"),
            "macro": (rates["score"][0] + logic) / 2,
        }
    return result
