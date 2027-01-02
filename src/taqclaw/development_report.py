"""Verify both local runs, join complete keys and publish aggregate data only."""

import argparse
from pathlib import Path

from .allocation import (
    E1B,
    EXTREMES,
    FIXED,
    LOWER_BOUND,
    MIN_DELTA,
    RANDOM,
    analyze_view,
)
from .budget import BUDGETS, RANKINGS, load_records, plans, read_json, roster
from .budget_report import analyze, replay
from .comparison import BOOTSTRAP_SEED, DRAWS
from .development import (
    FULL,
    LIMIT,
    PILOT,
    ROOT,
    check_settings,
    exclusive_run,
    pilot_report,
    settle_sessions,
    split,
)
from .verification import digest, file_hash, write_json


def weights(run, name):
    proof = read_json(run / f"{name}.json")
    # Bindings and imported G04 metadata were independently verified in replay.
    for key in ("run_sha256", "source_sha256", "source_attempts"):
        proof.pop(key, None)
    return digest(proof)


def merge(full, maps, pilot, new):
    expected = {(name, q.id) for name in maps for q in full}
    if pilot.keys() & new.keys() or pilot.keys() | new.keys() != expected:
        raise ValueError("合併時有重複、缺漏或未知組合")
    rows = pilot | new
    if any(key != (row["configuration"], row["id"]) for key, row in rows.items()):
        raise ValueError("配置或題號錯置")
    return rows


def verify_runs():
    with exclusive_run(ROOT) as lock:
        return _verify_runs(lock)


def _verify_runs(lock):
    full, pilot, remaining = split()
    previous = pilot_report(PILOT)
    path = ROOT / "remaining.jsonl"
    run = ROOT / "sweep"
    if roster(path) != remaining:
        raise ValueError("新增題單不符")
    current = replay(run, path, RANKINGS)
    old = read_json(PILOT / "settings.json")
    new = read_json(run / "settings.json")
    check_settings(old, new)
    maps = plans(RANKINGS, BUDGETS, True)
    if current["verification"]["reused_g04"] or new["bit_maps"] != maps:
        raise ValueError("新增配置不符")
    for name in maps:
        if weights(PILOT, name) != weights(run, name):
            raise ValueError(f"{name} 兩次權重證據不一致")
    old_rows, _ = load_records(PILOT, pilot, old)
    new_rows, _ = load_records(run, remaining, new)
    rows = merge(full, maps, old_rows, new_rows)
    sessions = settle_sessions(ROOT, lock)
    seconds = sum(s["seconds"] for s in sessions)
    usage = current["resources"]
    if not usage["new_card_hours"] * 3600 <= seconds <= LIMIT:
        raise ValueError("用量與卡時上限不符")
    meta = {
        "development_sha256": file_hash(FULL),
        "pilot": previous["verification"],
        "remaining": current["verification"],
        "settings": current["settings"],
        "records": len(rows),
        "bit_maps": maps,
        "gate": {"delta_pp_at_least": MIN_DELTA, "lower95_pp_above": LOWER_BOUND},
        "token_weight": "input_tokens + output_tokens",
        "resources": {
            "pilot": previous["resources"],
            "remaining": usage,
            "sessions": sessions,
            "charged_hours": seconds / 3600,
            "balance_hours": (LIMIT - seconds) / 3600,
        },
        "bootstrap": {"seed": BOOTSTRAP_SEED, "draws": DRAWS, "unit": "source"},
        "order": {"fixed": FIXED, "e1b": E1B, "diagnostic": EXTREMES, "random": RANDOM},
    }
    sources = {q.source for q in pilot}
    views = {
        "full": full,
        "remaining": remaining,
        "unseen_sources": [q for q in remaining if q.source not in sources],
    }
    return meta, views, maps, rows


def build():
    report, views, maps, rows = verify_runs()
    configurations = analyze(views["full"], maps, rows)["configurations"]
    report["views"] = {}
    for name, questions in views.items():
        view = analyze_view(questions, configurations, rows)
        # Generation only. Shared setup/cleanup cannot be attributed to a subset.
        view["generation_seconds"] = {
            tag: sum(rows[tag, q.id]["seconds"] for q in questions) for tag in maps
        }
        report["views"][name] = view
        print(
            f"{name}  {view['n']} 題，{view['sources']} 個來源  "
            f"合格固定 K {view['best_fixed'] or '無'}  合格 E1b {view['best_e1b'] or '無'}",
            flush=True,
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = build()
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    from .development_charts import draw

    args.out.mkdir(exist_ok=True, parents=True)
    write_json(args.out / "g05-full-development.json", report)
    results = report["views"]["full"]["policies"]
    draw(args.out, results)
    print("完整集          Math    Logic    Macro    相對 TAQ-16 (pp)")
    for name, result in results.items():
        tasks = result["tasks"]
        print(
            f"{name:<12} {tasks['Math']['accuracy']:7.2%}  "
            f"{tasks['Logic']['accuracy']:7.2%}  {result['macro']:7.2%}  "
            f"{result['vs']['TAQ-16']['macro']['delta_pp']:+7.2f}"
        )
    print(f"已核對 {report['records']} 筆，彙總與圖表已儲存於 {args.out}")


if __name__ == "__main__":
    main()
