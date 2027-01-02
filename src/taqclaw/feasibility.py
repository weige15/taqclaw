"""G05.7 CPU analysis of the original development runs and frozen Content Only labels."""

import argparse
import json
from collections import Counter
from math import fsum
from pathlib import Path
from tempfile import NamedTemporaryFile

from .allocation import LOWER_BOUND, MIN_DELTA, passes, planning
from .budget import read_json
from .budget_stability import budget_columns, stability, traffic
from .comparison import BOOTSTRAP_SEED, DRAWS, PairedBootstrap
from .headroom import PAIR, complementarity, diagnostic_rows, hindsight
from .mapping_search import QUANTIZED, search, write_mappings
from .quantclaw import LABELS
from .questions import TASKS
from .router_predictions import METHODS
from .router_replay import quality
from .task_replay import choices, verified_table
from .verification import file_hash, write_json

HISTORY = Path("docs/g05-task-ranking.json")
HISTORY_HASH = "eaa4e58548195ba1fad2e7d5ee8f9665f88e4dc7e99613049c8d8d04757af01c"
DIAGNOSTICS = Path("local/g05-feasibility-diagnostics.json")
CONTROLS = (
    "FP16",
    "TAQ-8",
    "TAQ-16",
    "A.random",
    "A.content",
    "B.content",
    "C.content",
    "W8",
)


def candidates(table, truth):
    for name, options, counts in choices(table.plan, truth, table.labels):
        if name in CONTROLS:
            yield name, options, counts
    for name, configs in (("hindsight_two", PAIR), ("hindsight_six", QUANTIZED)):
        selected = hindsight(table, configs)
        yield name, [{c: 1} for c in selected], dict(Counter(selected))


def policies(table, truth, columns):
    scores, reports = {}, {}
    for name, options, counts in candidates(table, truth):
        result, scores[name] = quality(
            table.questions, truth, options, table.configs, table.rows
        )
        result["requests"] = counts
        reports[name] = result
    bootstrap = PairedBootstrap(table.questions, scores | columns)
    for name, result in reports.items():
        if name == "FP16":
            continue
        vs = bootstrap.compare(name, "FP16")
        for task in TASKS:
            group = vs[task]
            items = [q for q in table.questions if q.task == task]
            changes = {q.id: scores[name][q.id] - scores["FP16"][q.id] for q in items}
            # Uniform permutation gives fractional counts. Python 3.12 changed sum().
            total = fsum if name == "A.random" else sum
            group["wrong_to_correct"] = total(d for d in changes.values() if d > 0)
            group["correct_to_wrong"] = -total(d for d in changes.values() if d < 0)
            group["net_correct"] = total(changes.values())
            group["validation_planning"] = planning(items, changes)
            group["failed"] = []
            if group["delta_pp"] < MIN_DELTA:
                group["failed"].append("point")
            if group["lower95_pp"] <= LOWER_BOUND:
                group["failed"].append("lower95")
        result.update(
            vs_fp16=vs, quality_pass=passes(vs), budget_pass=not result["over_budget"]
        )
    reports["A.content"]["vs_random"] = bootstrap.compare("A.content", "A.random")
    return reports, bootstrap, scores["A.content"]


def verify_history(table):
    if file_hash(HISTORY) != HISTORY_HASH:
        raise ValueError("G05.6 歷史報告有變動")
    previous = read_json(HISTORY)
    if (
        table.verification != previous["verification"]
        or set(table.configs) != {*QUANTIZED, "FP16"}
        or table.plan["bootstrap"]
        != {"seed": BOOTSTRAP_SEED, "draws": DRAWS, "unit": "source"}
        or table.plan["gate"]
        != {"delta_pp_at_least": MIN_DELTA, "lower95_pp_above": LOWER_BOUND}
    ):
        raise ValueError("七套原始紀錄、抽樣或門檻與 G05.6 不符")
    return previous["policies"]


def build():
    table = verified_table()
    previous = verify_history(table)
    truth = [METHODS[q.method] for q in table.questions]
    selected = [table.plan["policies"]["A"][label] for label in table.labels]
    columns = budget_columns(table, selected)
    results, bootstrap, scores = policies(table, truth, columns)
    for name in CONTROLS:
        for key in ("tasks", "macro", "request_k", "token_k", "requests"):
            if results[name][key] != previous[name][key]:
                raise ValueError(f"{name} 的 {key} 與 G05.6 不符")
    diagnostics = diagnostic_rows(table, truth, selected)
    mappings, rows = {}, []
    for mode, labels in (("truth", truth), ("content", table.labels)):
        mappings[mode], batch = search(table, truth, labels, mode)
        rows.extend(batch)
    return (
        {
            "scope": "development only, exploratory, no model execution",
            "new_gpu_hours": 0,
            "verification": table.verification,
            "history_sha256": HISTORY_HASH,
            "protocol": {
                **{
                    key: table.plan[key]
                    for key in (
                        "predictions_sha256",
                        "development_sha256",
                        "scoring_sha256",
                        "ranking_sha256",
                        "policies",
                        "bootstrap",
                        "max_k",
                        "gate",
                    )
                },
                "validation_capacity_items_per_task": 153,
                "labels": list(LABELS),
                "configurations": list(QUANTIZED),
                "token_weight": table.meta["token_weight"],
            },
            "controls": {name: results[name] for name in CONTROLS},
            "hindsight": {key: results["hindsight_" + key] for key in ("two", "six")},
            "complementarity": complementarity(diagnostics),
            "budget": stability(bootstrap, table.plan["max_k"]),
            "offline_traffic": traffic(table.questions, truth, columns, scores),
            "mappings": mappings,
        },
        rows,
        diagnostics,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="彙總 JSON、映射 CSV 和 SVG 目錄"
    )
    parser.add_argument(
        "--diagnostics", action="store_true", help=f"另存本機逐題診斷至 {DIAGNOSTICS}"
    )
    args = parser.parse_args()
    from .feasibility_charts import draw

    try:
        report, rows, diagnostics = build()
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "g05-feasibility.json", report)
        write_mappings(args.out / "g05-feasibility-mappings.csv", rows)
        draw(args.out, report, rows)
        if args.diagnostics:
            with NamedTemporaryFile(
                mode="w", dir=DIAGNOSTICS.parent, delete=False
            ) as stream:
                json.dump(diagnostics, stream, indent=2)
            Path(stream.name).replace(DIAGNOSTICS)
            print(f"逐題診斷只存於 {DIAGNOSTICS}")
    except BlockingIOError:
        parser.error("另一個程序正在查驗紀錄，請等它完成後再執行。")
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))

    print(f"{report['verification']['records']:,} 筆已核對，新增 GPU 卡時 0")
    for mode, group in report["mappings"].items():
        data = group["all"]
        print(
            f"{mode}: {data['count']:,} 組，點估計及雙預算通過 {data['bootstrapped']}，合格 {data['qualified']}"
        )
    for name, group in [
        ("A", report["controls"]["A.content"]),
        ("Hindsight (2)", report["hindsight"]["two"]),
    ]:
        print(
            f"{name}: Macro {group['macro']:.2%}，Request K {group['request_k']:.2f}，Token K {group['token_k']:.2f}"
        )
    print(f"彙總與圖表已存於 {args.out}")


if __name__ == "__main__":
    main()
