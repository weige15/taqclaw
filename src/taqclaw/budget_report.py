"""CPU-only replay of complete precision sweeps. Never export responses or prompts."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from .budget import (
    BUDGETS,
    G04_PROOFS,
    G04_RUN,
    RANKING_HASH,
    RANKINGS,
    load_records,
    name_for,
    read_json,
    roster,
)
from .budget_usage import attempts as read_attempts
from .g04_scoring import QUESTION_HASH, QUESTIONS
from .questions import TASKS
from .ranking_plans import scoped_plans
from .scoring import MARKER, Prediction, score
from .verification import digest, file_hash, write_json


def task_metrics(ids, outcomes, rows):
    counts = Counter(outcomes[key] for key in ids)
    size = len(ids)
    return {
        "n": size,
        "counts": dict(counts),
        "accuracy": counts["correct"] / size,
        "malformed_rate": counts["malformed"] / size,
        "truncated_rate": (counts["input_truncated"] + counts["output_truncated"])
        / size,
        "no_marker_rate": sum(not MARKER.search(rows[key]["text"]) for key in ids)
        / size,
        "mean_output_tokens": mean(rows[key]["output_tokens"] for key in ids),
    }


def changes(ids, before, after):
    gained = [
        key for key in ids if before[key] != "correct" and after[key] == "correct"
    ]
    lost = [key for key in ids if before[key] == "correct" and after[key] != "correct"]
    return {
        "gained": gained,
        "lost": lost,
        "wrong_to_correct": len(gained),
        "correct_to_wrong": len(lost),
        "delta": (len(gained) - len(lost)) / len(ids),
    }


def oracle(by_task, results, rows):
    """Equal task weights. Token counts include input and generated tokens."""
    if len(by_task) != 2 or not all(name_for(k) in results for k in BUDGETS):
        return []
    pairs = []
    baseline = results[name_for(16)]
    for k in BUDGETS:
        allocation = {"Math": k, "Logic": 32 - k}
        metrics = {}
        paired = {}
        weights = {}
        for task, keys in by_task.items():
            name = name_for(allocation[task])
            metrics[task] = results[name]["tasks"][task]["accuracy"]
            paired[task] = changes(
                keys, baseline["outcomes"], results[name]["outcomes"]
            )
            weights[task] = sum(
                rows[name, key]["input_tokens"] + rows[name, key]["output_tokens"]
                for key in keys
            )
        macro = mean(metrics.values())
        request_k = sum(allocation[t] * len(keys) for t, keys in by_task.items()) / sum(
            map(len, by_task.values())
        )
        token_k = sum(allocation[t] * weights[t] for t in by_task) / sum(
            weights.values()
        )
        pairs.append(
            {
                "k": allocation,
                "mean_k": mean(allocation.values()),
                "request_k": request_k,
                "token_k": token_k,
                "tokens": weights,
                "changes_vs_fixed": paired,
                "role": {0: "diagnostic", 16: "baseline", 32: "diagnostic"}.get(
                    k, "candidate"
                ),
                "accuracy": metrics,
                "macro": macro,
                "delta_vs_fixed": macro - baseline["macro"],
            }
        )
    return pairs


def analyze(questions, maps, rows):
    if set(rows) != {(name, q.id) for name in maps for q in questions}:
        raise ValueError("配置與題目組合不完整")
    by_task = {task: [q.id for q in questions if q.task == task] for task in TASKS}
    by_task = {task: keys for task, keys in by_task.items() if keys}
    results = {}
    for name, bits in maps.items():
        group = {q.id: rows[name, q.id] for q in questions}
        predictions = (
            Prediction(key, r["text"], r["input_truncated"], r["output_truncated"])
            for key, r in group.items()
        )
        outcomes = score(questions, predictions).outcomes
        tasks = {
            task: task_metrics(keys, outcomes, group) for task, keys in by_task.items()
        }
        results[name] = {
            "k": None if name == "FP16" else bits.count(8),
            "bit_map": bits,
            "bit_map_sha256": digest(bits),
            "n": len(group),
            "tasks": tasks,
            "macro": mean(m["accuracy"] for m in tasks.values()),
            "outcomes": outcomes,
        }
    for result in results.values():
        k = result["k"]
        references = {"vs_fp16": "FP16"}
        if k is not None and k >= 8:
            references["plus_8"] = name_for(k - 8)
        for label, ref in references.items():
            if ref not in results:
                continue
            other = results[ref]
            result[label] = {
                "reference": ref,
                "macro_delta": result["macro"] - other["macro"],
                **{
                    task: changes(keys, other["outcomes"], result["outcomes"])
                    for task, keys in by_task.items()
                },
            }
    return {
        "question_ids": by_task,
        "methods": {q.id: q.method for q in questions},
        "configurations": results,
        "oracle": oracle(by_task, results, rows),
    }


def audit_evidence(run, config, rows):
    """Cross-check shared samples, untouched tensors and the original G04 bindings."""
    originals = {}
    restored = {}
    untouched = {}
    historical = []
    for name in config["bit_maps"]:
        proof = read_json(run / f"{name}.json")
        if name == "FP16":
            hashes = {
                key: proof["before"][weight]
                for key, weight in (
                    ("embedding", "model.embed_tokens.weight"),
                    ("lm_head", "lm_head.weight"),
                )
            }
        else:
            hashes = {key: proof[key]["before"] for key in ("embedding", "lm_head")}
            for layer in proof["layers"]:
                for projection, sample in layer["linear"].items():
                    key = layer["index"], projection
                    raw = (
                        sample["shape"],
                        sample["row"],
                        sample["column"],
                        sample["original"],
                    )
                    if originals.setdefault(key, raw) != raw:
                        raise ValueError("不同配置的原始權重抽查不一致")
                    value = sample["actual"]
                    if restored.setdefault((*key, layer["bits"]), value) != value:
                        raise ValueError("相同位元的還原權重不一致")
        if untouched and hashes != untouched:
            raise ValueError("嵌入或輸出頭與其他配置不同")
        untouched = hashes
        imported = "source_sha256" in proof
        if imported:
            historical.extend(proof.pop("source_attempts"))
            source_hash = proof.pop("source_sha256")
            proof["run_sha256"] = G04_RUN
            if (
                name not in G04_PROOFS
                or digest(proof) != source_hash
                or source_hash != G04_PROOFS[name]
            ):
                raise ValueError("G04 來源權重不符")
        for (tag, _), row in rows.items():
            if tag != name:
                continue
            if imported != ("source_run_sha256" in row):
                raise ValueError("G04 來源標記不符")
            if imported:
                original = row.copy()
                original.pop("record_sha256")
                expected = original.pop("source_record_sha256")
                original.update(
                    run_sha256=original.pop("source_run_sha256"),
                    evidence_sha256=source_hash,
                )
                if original["run_sha256"] != G04_RUN or digest(original) != expected:
                    raise ValueError("G04 來源紀錄不符")
    return historical


def resources(rows, attempts, historical):
    """Measure fixed cost once per configuration. Scale only per-question time."""
    all_events = attempts + historical
    details = {}
    for name in sorted({name for name, _ in rows}):
        selected = [r for (tag, _), r in rows.items() if tag == name]
        events = [e for e in all_events if e["configuration"] == name]
        seconds = sum(e["seconds"] for e in events)
        decoding = sum(r["seconds"] for r in selected)
        if not events or seconds < decoding:
            raise ValueError("缺少完整資源紀錄")
        details[name] = {
            "source": "G04" if "source_run_sha256" in selected[0] else "generated",
            "seconds": seconds,
            "generation_s": decoding,
            "peak_allocated": max(e["peak_allocated"] for e in events),
            "peak_reserved": max(e["peak_reserved"] for e in events),
            "estimate_284_hours": (seconds - decoding + decoding * 284 / len(selected))
            / 3600,
        }
        if any(not e.get("timing_complete", True) for e in events):
            details[name].update(timing_complete=False, estimate_284_hours=None)
    complete = all(d.get("timing_complete", True) for d in details.values())
    return {
        **(
            {}
            if complete
            else {"timing_complete": False, "card_hours_are_lower_bounds": True}
        ),
        "new_card_hours": sum(e["seconds"] for e in attempts) / 3600,
        "historical_card_hours": sum(e["seconds"] for e in historical) / 3600,
        "estimate_284_hours": sum(d["estimate_284_hours"] for d in details.values())
        if complete
        else None,
        "configurations": details,
    }


def replay(run, questions_path, ranking):
    config = read_json(run / "settings.json")
    summary = read_json(run / "summary.json")
    questions = roster(questions_path)
    maps = config["bit_maps"]
    budgets = [bits.count(8) for name, bits in maps.items() if name != "FP16"]
    if (
        config["simulation"] is not False
        or config["ranking_seed"] != 20270103
        or config["ranking_sha256"] != RANKING_HASH
        or config["questions_sha256"] != file_hash(questions_path)
        or maps != scoped_plans(ranking, budgets, "FP16" in maps, config["scope"])
        or summary["run_sha256"] != digest(config)
        or summary["outputs_sha256"] != file_hash(run / "outputs.jsonl")
    ):
        raise ValueError("設定、排名、題單或輸出摘要不符")
    rows, proofs = load_records(run, questions, config)
    attempts = read_attempts(run)
    if (
        summary["verified"] != len(rows)
        or proofs != summary["evidence_sha256"]
        or summary["reused_g04"] != sum("source_run_sha256" in r for r in rows.values())
        or attempts != summary["attempts"]
    ):
        raise ValueError("紀錄與驗收摘要不符")
    report = analyze(questions, maps, rows)
    historical = audit_evidence(run, config, rows)
    report["resources"] = resources(rows, attempts, historical)
    report["settings"] = {
        key: config[key]
        for key in (
            "questions_sha256",
            "ranking_sha256",
            "ranking_seed",
            "scope",
            "simulation",
            "model",
            "revision",
            "tokenizer_revision",
            "template_sha256",
            "seed",
            "quantization",
            "packages",
            "torch_build",
            "batch_size",
            "max_input_tokens",
            "date_string",
            "attention",
            "cross_request_prefix_cache",
            "code",
        )
    }
    report["settings"]["gpu"] = {
        k: config["gpu"][k] for k in ("name", "memory", "cuda")
    }
    report["settings"]["source_files_sha256"] = digest(config["source_files"])
    report["settings"]["prompt_hashes_sha256"] = digest(config["prompt_hashes"])
    report["settings"]["generation_sha256"] = digest(config["generation"])
    report["settings"]["scoring_sha256"] = file_hash(
        Path(__file__).with_name("scoring.py")
    )
    report["verification"] = {
        key: value for key, value in summary.items() if key != "attempts"
    }
    if historical:
        report["verification"]["g04_run_sha256"] = G04_RUN
    return report


def check_g05(report):
    """Explicit acceptance profile, separate from variable-size sweep replay."""
    settings = report["settings"]
    if (
        settings["questions_sha256"] != QUESTION_HASH
        or settings["prompt_hashes_sha256"]
        != "232830eb58fe8b8e9f780604b09e13afc99156b82d3a1fd0d064ee90908333b3"
        or settings["generation_sha256"]
        != "f560f33132f40b5c6a6083ba0197e4a33ec97c3693dc702436205bf5a8570cd6"
        or settings["source_files_sha256"]
        != "be21cca8df80e80b27b11aa238d8d77192e3c0e47a096224d1292559190a4cf9"
        or digest(settings["quantization"])
        != "ebb8101156c154f89dab3d0fe04bc5e9f100c9a3396a6d8c6ffbbc4004e8a55c"
        or settings["template_sha256"]
        != "ca5b86f15c19b53c24ff18228849e06ffb677b952d85171c66d9b720d924f9bb"
        or settings["revision"] != "0e9e39f249a16976918f6564b8830bc894c89659"
        or settings["tokenizer_revision"] != settings["revision"]
        or settings["attention"] != "sdpa"
        or settings["seed"] != 20270104
        or settings["batch_size"] != 1
        or settings["max_input_tokens"] != 1024
        or settings["cross_request_prefix_cache"]
    ):
        raise ValueError("G04 題單、模型或生成條件不符")
    configs = report["configurations"]
    if (
        report["verification"]["verified"] != 96
        or set(configs) != {name_for(k) for k in BUDGETS} | {"FP16"}
        or any(
            c["n"] != 16 or any(c["tasks"][t]["n"] != 8 for t in TASKS)
            for c in configs.values()
        )
    ):
        raise ValueError("需要六配置各 8+8 題")
    pairs = report["oracle"]
    if (
        [p["k"] for p in pairs] != [{"Math": k, "Logic": 32 - k} for k in BUDGETS]
        or any(p["mean_k"] != 16 or p["request_k"] != 16 for p in pairs)
        or pairs[2]["macro"] != configs["TAQ-16"]["macro"]
    ):
        raise ValueError("Oracle 五種平均 K=16 配對不符")


def print_results(report):
    verification = report["verification"]
    print(f"{verification['verified']} verified, {verification['reused_g04']} from G04")
    print("Config     Math     Logic     Macro")
    for name, result in report["configurations"].items():
        counts = []
        for task in TASKS:
            m = result["tasks"].get(task)
            counts.append(f"{m['counts'].get('correct', 0)}/{m['n']}" if m else "—")
        print(f"{name:<10} {counts[0]:<8} {counts[1]:<8} {result['macro']:.2%}")
    if report["oracle"]:
        print("Oracle     Math K / Logic K    Macro    vs fixed (pp)")
        for p in report["oracle"]:
            pair = f"{p['k']['Math']} / {p['k']['Logic']}"
            print(
                f"{p['role']:<10} {pair:<18} {p['macro']:7.2%}   {100 * p['delta_vs_fixed']:+.2f}"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--ranking", type=Path, default=RANKINGS)
    parser.add_argument(
        "--out", type=Path, required=True, help="彙總 JSON 與圖表的輸出目錄"
    )
    parser.add_argument(
        "--check-g05",
        action="store_true",
        help="驗收 G05.3 題單、模型、96 組與 Oracle 預算",
    )
    args = parser.parse_args()
    try:
        report = replay(args.run, args.questions, args.ranking)
        if args.check_g05:
            check_g05(report)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "g05-budget-sweep.json", report)
    print_results(report)
    if report["oracle"] and "FP16" in report["configurations"]:
        from .budget_charts import draw

        draw(args.out, report)


if __name__ == "__main__":
    main()
