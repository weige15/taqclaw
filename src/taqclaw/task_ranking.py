"""G05.6 preflight and bounded generation. Default action only verifies CPU inputs."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .budget import RANKINGS, load_records, read_json, read_lines, roster
from .budget_report import replay
from .development import (
    FULL,
    PILOT,
    exclusive_run,
    settle_sessions,
    status_sessions,
    supervise,
)
from .development import ROOT as DEVELOPMENT
from .development_report import verify_runs
from .ranking_plans import MATH, scoped_plans
from .router_predictions import DEFAULT, load_frozen
from .verification import digest, file_hash

ROOT = Path("local/runs/g05-task-ranking")
RUN = ROOT / "sweep"
PLAN = Path("configs/task-ranking.json")
PLAN_HASH = "f66f567059172c5e60f2db916602290f6fb6fe0d313fbd722c462cebf74dfaa5"
REFERENCE = Path("docs/g05-quantclaw-router.json")
# SHA-256 of the worker files in Git 92e460a43c9600da63fa339f9910c31103ef3131.
# G05.6 is a single historical run. A new worker needs its own protocol and run.
G056_WORKER = {
    "budget_sweep.py": "104f310ca8935c00b3a234f1989da85f371e8f5b9f8e69282ca22adf16cd4200",
    "ranking_plans.py": "15774f23ca398c3293f64e070ed32ad9ef57f5935a24022c82e2b35d83ffdabd",
}


def protocol():
    if file_hash(PLAN) != PLAN_HASH:
        raise ValueError("G05.6 預先設定有變動")
    plan = read_json(PLAN)
    if (
        file_hash(REFERENCE) != plan["reference_sha256"]
        or file_hash(Path(__file__).with_name("scoring.py")) != plan["scoring_sha256"]
        or file_hash(FULL) != plan["development_sha256"]
        or file_hash(RANKINGS) != plan["ranking_sha256"]
    ):
        raise ValueError("G05.6 參考報告、評分器、題單或排名有變動")
    return plan


def expected_settings(plan):
    pilot = read_json(PILOT / "settings.json")
    previous = read_json(DEVELOPMENT / "sweep/settings.json")
    if (
        digest(pilot) != plan["pilot_settings_sha256"]
        or digest(previous) != plan["remaining_settings_sha256"]
    ):
        raise ValueError("原推論設定不符")
    return {
        **previous,
        "code": previous["code"] | G056_WORKER,
        "scope": "Math",
        "bit_maps": scoped_plans(RANKINGS, [8], False, "Math"),
        "questions_sha256": plan["development_sha256"],
        "protocol_sha256": PLAN_HASH,
        **{
            key: pilot[key] | previous[key]
            for key in ("prompt_hashes", "input_lengths")
        },
    }


def check_math_settings(config):
    expected = expected_settings(protocol())
    if digest(config) != digest(expected) or config["simulation"] is not False:
        raise ValueError("Math-TAQ-8 與預定模型、提示或生成條件不符")


def inputs():
    plan = protocol()
    expected_settings(plan)
    _, freeze, predictions = load_frozen(
        DEFAULT, [r["prompt"] for r in read_lines(FULL)]
    )
    public = read_json(REFERENCE)
    if (
        freeze != public["freeze"]
        or freeze["predictions_sha256"] != plan["predictions_sha256"]
    ):
        raise ValueError("需要 G05.5 原始凍結預測")
    meta, views, maps, rows = verify_runs()
    if any(meta[key] != value for key, value in public["verification"].items()):
        raise ValueError("G05.5 原始資料不符")
    return plan, predictions[plan["router"]], meta, views["full"], maps, rows


def verify_math(lock):
    settings = read_json(RUN / "settings.json")
    check_math_settings(settings)
    result = replay(RUN, FULL, RANKINGS)
    sessions = settle_sessions(ROOT, lock)
    seconds = sum(s["seconds"] for s in sessions)
    if (
        result["verification"]["reused_g04"]
        or not result["resources"]["new_card_hours"] * 3600
        <= seconds
        <= protocol()["limit_seconds"]
    ):
        raise ValueError("新增配置或卡時不符")
    # Each projection must match the old endpoint of the same bit width.
    proof = read_json(RUN / f"{MATH}.json")
    endpoints = {b: read_json(DEVELOPMENT / f"sweep/W{b}.json") for b in (4, 8)}
    for key in ("embedding", "lm_head"):
        if proof[key] != endpoints[8][key]:
            raise ValueError(f"{key} 權重不符")
    for i, layer in enumerate(proof["layers"]):
        if layer != endpoints[layer["bits"]]["layers"][i]:
            raise ValueError(f"第 {i} 層與相同精度的權重證據不符")
    result["resources"].update(sessions=sessions, charged_seconds=seconds)
    return result


def generate(plan):
    ROOT.mkdir(exist_ok=True)
    with exclusive_run(ROOT) as lock:
        if (RUN / "summary.json").exists():
            verify_math(lock)
            print("Math-TAQ-8 已完成，無需 GPU")
            return
        if RUN.exists():
            if not (ROOT / "sessions.json").exists():
                raise ValueError("缺少累計用量")
            if (RUN / "settings.json").exists():
                config = read_json(RUN / "settings.json")
                check_math_settings(config)
                load_records(RUN, roster(FULL), config)
        raise SystemExit(
            supervise(
                ROOT,
                [
                    sys.executable,
                    "-m",
                    "taqclaw.task_ranking",
                    "--lock-fd",
                    str(lock.fileno()),
                ],
                pass_fds=(lock.fileno(),),
                limit=plan["limit_seconds"],
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--generate", action="store_true", help="單卡生成或續跑")
    action.add_argument("--status", action="store_true", help="查看題數及卡時")
    action.add_argument("--deadline", type=float, help=argparse.SUPPRESS)
    parser.add_argument("--lock-fd", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.deadline is not None:
            if args.lock_fd is None or not os.path.samefile(
                args.lock_fd, ROOT / ".lock"
            ):
                raise ValueError("必須由 --generate 啟動")
            sessions = read_json(ROOT / "sessions.json")
            current = sessions[-1]
            if (
                current["timing_complete"]
                or sum(s["seconds"] for s in sessions)
                > protocol()["limit_seconds"] + 1e-6
                or not args.deadline < current["started"] + current["seconds"]
            ):
                raise ValueError("卡時預留不符")
            from .budget_sweep import execute

            execute(
                argparse.Namespace(
                    run=RUN,
                    scope="Math",
                    k=[8],
                    fp16=False,
                    ranking=RANKINGS,
                    questions=FULL,
                    verify_pilot=None,
                    reuse_g04=None,
                    deadline=args.deadline,
                )
            )
            return
        if args.status:
            path = RUN / "outputs.jsonl"
            count = len(read_lines(path)) if path.exists() else 0
            seconds = sum(s["seconds"] for s in status_sessions(ROOT))
            print(
                f"{count}/284 已保存，累計 {seconds:.1f} / {protocol()['limit_seconds']} 秒"
            )
            return
        plan, _, _, _, _, rows = inputs()
        print(f"{len(rows)} 筆原始紀錄及凍結預測已核對", flush=True)
        if args.generate:
            generate(plan)
    except subprocess.TimeoutExpired:
        parser.error("已達單卡時間限制，保留最後一份檢查點")
    except BlockingIOError:
        parser.error("另一個程序正在生成或查驗紀錄，請等它完成後再執行。")
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
