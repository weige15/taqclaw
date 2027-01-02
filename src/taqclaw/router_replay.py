"""Compare frozen QuantClaw decisions on the verified G05.3 + G05.4 answer table."""

import argparse
from collections import Counter
from fractions import Fraction
from math import fsum
from pathlib import Path
from statistics import mean

from .allocation import passes
from .budget import read_lines
from .budget_report import analyze
from .comparison import PairedBootstrap
from .development import FULL
from .development_report import verify_runs
from .quantclaw import LABELS
from .questions import TASKS
from .router_predictions import DEFAULT, METHODS, MODES, configuration, load_frozen
from .verification import write_json

FIXED = ("FP16", "W8", "TAQ-8", "TAQ-16")
ORACLE = "oracle"
REFERENCES = (*FIXED, "24/8", ORACLE, "random_oracle")


def diagnostics(truth, labels):
    pairs = Counter(zip(truth, labels, strict=True))
    correct = sum(pairs[k, k] for k in LABELS)
    classes = {}
    matrix = []
    for key in LABELS:
        row = [pairs[key, pred] for pred in (*LABELS, None)]
        matrix.append(row)
        hits = pairs[key, key]
        predicted = labels.count(key)
        support = sum(row)
        classes[key] = {
            "support": support,
            "precision": hits / predicted if predicted else 0,
            "recall": hits / support if support else 0,
            "f1": 2 * hits / (support + predicted) if support + predicted else 0,
        }
    return {
        "correct": correct,
        "accuracy": correct / len(labels),
        "macro_f1": mean(c["f1"] for c in classes.values()),
        "classes": classes,
        "confusion": matrix,
        "misclassified": len(labels) - correct - labels.count(None),
        "fallbacks": labels.count(None),
    }


def routing_errors(truth, labels, oracle, scores):
    result = {}
    for kind in ("misclassification", "fallback"):
        selected = [
            i
            for i, (a, b) in enumerate(zip(truth, labels, strict=True))
            if a != b and (b is None) == (kind == "fallback")
        ]
        result[kind] = {
            "count": len(selected),
            "changed_configuration": sum(
                configuration(truth[i]) != configuration(labels[i]) for i in selected
            ),
            "correct_to_wrong": sum(oracle[i] > scores[i] for i in selected),
            "wrong_to_correct": sum(oracle[i] < scores[i] for i in selected),
        }
    return result


def plans(questions, truth, predicted):
    for name in FIXED:
        yield name, [{name: 1} for _ in questions]
    yield "24/8", [{"TAQ-24" if q.task == "Math" else "TAQ-8": 1} for q in questions]
    for name, labels in {ORACLE: truth, **predicted}.items():
        choices = list(map(configuration, labels))
        yield name, [{c: 1} for c in choices]
        # Exact marginal expectation for a uniform permutation of these choices.
        mix = {c: n / len(choices) for c, n in Counter(choices).items()}
        yield "random_" + name, [mix] * len(choices)


def quality(questions, truth, choices, configs, rows):
    scores = {}
    requests, tokens, weighted = [], [], []
    for q, options in zip(questions, choices, strict=True):
        scores[q.id] = 0
        for config, p in options.items():
            row = rows[config, q.id]
            length = row["input_tokens"] + row["output_tokens"]
            k = configs[config]["k"] or 0
            requests.append(p * k)
            tokens.append(p * length)
            weighted.append(p * k * length)
            scores[q.id] += p * (configs[config]["outcomes"][q.id] == "correct")

    def group(items):
        values = [scores[q.id] for q in items]
        return {
            "correct": sum(values)
            if all(type(v) is int for v in values)
            else fsum(values),
            "n": len(values),
            "accuracy": fsum(values) / len(values),
        }

    tasks = {t: group(q for q in questions if q.task == t) for t in TASKS}
    result = {
        "tasks": tasks,
        "types": {
            t: group(q for q, label in zip(questions, truth, strict=True) if label == t)
            for t in LABELS
        },
        "overall": group(questions),
        "macro": float(mean(Fraction(g["correct"]) / g["n"] for g in tasks.values())),
        "request_k": None,
        "token_k": None,
    }
    if "FP16" not in choices[0]:
        result["request_k"] = fsum(requests) / len(questions)
        result["token_k"] = fsum(weighted) / fsum(tokens)
        result["over_budget"] = result["request_k"] > 16 or result["token_k"] > 16
    return result, scores


def evaluate(questions, predicted, configs, rows):
    truth = [METHODS[q.method] for q in questions]
    results, scores = {}, {}
    for name, choices in plans(questions, truth, predicted):
        results[name], scores[name] = quality(questions, truth, choices, configs, rows)
    # A zero reference yields absolute accuracy intervals on exactly the same draws.
    scores["zero"] = {q.id: 0 for q in questions}
    for mode, labels in predicted.items():
        scores["label_" + mode] = {
            q.id: int(a == b) for q, a, b in zip(questions, truth, labels, strict=True)
        }
    bootstrap = PairedBootstrap(questions, scores)
    for name, result in results.items():
        result["macro_ci95_pct"] = bootstrap.compare(name, "zero")["macro"]["ci95_pp"]
        refs = list(REFERENCES)
        if name in MODES:
            refs.append("random_" + name)
            result["routing_errors"] = routing_errors(
                truth,
                predicted[name],
                [scores[ORACLE][q.id] for q in questions],
                [scores[name][q.id] for q in questions],
            )
        if name == "full":
            refs.append("content")
        result["vs"] = {
            ref: bootstrap.compare(name, ref) for ref in refs if ref != name
        }
        if name != "FP16":
            result["qualified"] = passes(result["vs"]["FP16"])
    metrics = {m: diagnostics(truth, labels) for m, labels in predicted.items()}
    for mode, data in metrics.items():
        data["accuracy_ci95_pct"] = bootstrap.compare("label_" + mode, "zero")["macro"][
            "ci95_pp"
        ]
    metrics["full"]["accuracy_vs_content"] = bootstrap.compare(
        "label_full", "label_content"
    )["macro"]
    return results, metrics


def build(run):
    # Require a completed freeze before verify_runs invokes the current scorer.
    manifest, summary, predicted = load_frozen(
        run, [row["prompt"] for row in read_lines(FULL)]
    )
    meta, views, maps, rows = verify_runs()
    questions = views["full"]
    if len(questions) != 284 or len(rows) != 1704:
        raise ValueError("需要 284 × 6 筆紀錄")
    configs = analyze(questions, maps, rows)["configurations"]
    results, metrics = evaluate(questions, predicted, configs, rows)
    return {
        "scope": "development, exploratory G05.4-derived policy",
        "new_gpu_hours": 0,
        "verification": {
            k: meta[k]
            for k in (
                "records",
                "pilot",
                "remaining",
                "gate",
                "bootstrap",
                "token_weight",
            )
        },
        "manifest": manifest,
        "freeze": summary,
        "confusion_rows": LABELS,
        "confusion_columns": [*LABELS, "fallback"],
        "routers": metrics,
        "policies": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = build(args.run)
        from .router_charts import draw

        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "g05-quantclaw-router.json", report)
        draw(args.out, report)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    for mode, data in report["routers"].items():
        print(
            f"{mode:10} 分類 {data['accuracy']:.2%}  Macro F1 {data['macro_f1']:.2%}  fallback {data['fallbacks']}"
        )
    print("1,704 筆已驗證       Macro  Request K  Token K  品質門檻")
    for name, r in report["policies"].items():
        budget = (
            f"{r['request_k']:9.2f} {r['token_k']:8.2f}"
            if r["request_k"] is not None
            else "        —        —"
        )
        status = "參考" if name == "FP16" else "通過" if r["qualified"] else "未達"
        print(
            f"{name:16} {r['macro']:7.2%}  {budget}  {status}",
            "預算超標" if r.get("over_budget") else "",
        )


if __name__ == "__main__":
    main()
