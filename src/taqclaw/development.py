"""Reproduce the G05.3 pilot and build its exact development complement."""

import argparse
import fcntl
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .budget import RANKINGS, load_records, read_json, roster
from .budget_report import check_g05, replay
from .g04_scoring import QUESTIONS
from .verification import digest, file_hash, write_atomic, write_json

FULL = QUESTIONS.with_name("development.jsonl")
FULL_HASH = "a1ee925bc2bf623bb1fc46665e50142211012195381726a8fa92c5cdd115cf9d"
PILOT = Path("local/runs/g05-budget")
ROOT = Path("local/runs/g05-development")
LIMIT = 10800


def split():
    if file_hash(FULL) != FULL_HASH:
        raise ValueError("完整開發題單不符")
    full, pilot = roster(FULL), roster(QUESTIONS)
    if not set(pilot) <= set(full) or len(pilot) != 16 or len(full) != 284:
        raise ValueError("舊題單不符")
    return full, pilot, [q for q in full if q not in pilot]


def pilot_report(run):
    report = replay(run, QUESTIONS, RANKINGS)
    check_g05(report)
    if report != read_json(Path("docs/g05-budget-sweep.json")):
        raise ValueError("G05.3 與公開報告不符")
    return report


def check_settings(old, new):
    variable = {"questions_sha256", "prompt_hashes", "input_lengths", "code"}
    if {k: v for k, v in old.items() if k not in variable} != {
        k: v for k, v in new.items() if k not in variable
    }:
        raise ValueError("推論條件與 G05.3 不符")
    for key, value in old["code"].items():
        if key != "budget_sweep.py" and new["code"][key] != value:
            raise ValueError(f"{key} 與 G05.3 不符")


def verify_pilot(run, config, tokenizer, questions):
    _, pilot, remaining = split()
    if questions != remaining:
        raise ValueError("新增題單不符")
    pilot_report(run)
    old = read_json(run / "settings.json")
    check_settings(old, config)
    load_records(run, pilot, old, tokenizer)

    for q in pilot:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": q.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            date_string=old["date_string"],
        )
        if (
            digest(ids) != old["prompt_hashes"][q.id]
            or len(ids) != old["input_lengths"][q.id]
        ):
            raise ValueError("舊 prompt 不符")


def sessions_with_usage(ledger):
    sessions = read_json(ledger) if ledger.exists() else []
    now = time.monotonic()
    for session in sessions:
        if session["timing_complete"] or "started" not in session:
            continue
        # On this boot elapsed time bounds the charge, including any downtime.
        # Never give back time when the clock cannot be reconciled.
        if session["boot"] == boot() and now >= session["started"]:
            session["seconds"] = min(session["seconds"], now - session["started"])
        del session["started"], session["boot"]
    return sessions


@contextmanager
def exclusive_run(root):
    # The supervisor passes this descriptor to its child. An orphaned worker
    # therefore prevents a report from settling the reservation too early.
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield lock


def settle_sessions(root, lock):
    """Freeze an interrupted reservation only under the inherited run lock."""
    ledger = root / "sessions.json"
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    sessions = sessions_with_usage(ledger)
    if sessions != read_json(ledger):
        write_json(ledger, sessions)
    return sessions


def status_sessions(root):
    if (root / "sweep/summary.json").exists():
        try:
            with exclusive_run(root) as lock:
                return settle_sessions(root, lock)
        except BlockingIOError:
            pass  # The worker or supervisor can still be finalizing the run.
    return sessions_with_usage(root / "sessions.json")


def boot():
    return digest(Path("/proc/sys/kernel/random/boot_id").read_text())


def supervise(root, command, pass_fds=(), *, limit=LIMIT):
    # Reserve the entire balance before spawning. If this supervisor is lost,
    # never grant an unverified second allowance on restart.
    ledger = root / "sessions.json"
    sessions = sessions_with_usage(ledger)
    remaining = limit - sum(s["seconds"] for s in sessions)
    if remaining < 240:
        raise SystemExit(
            f"剩餘 {remaining / 3600:.4f} 卡時，無法安全啟動，請檢查 sessions.json"
        )
    start = time.monotonic()
    session = {
        "seconds": remaining,
        "timing_complete": False,
        "started": start,
        "boot": boot(),
    }
    sessions.append(session)
    write_json(ledger, sessions)
    try:
        deadline = start + remaining - 15
        result = subprocess.run(
            [*command, "--deadline", str(deadline)],
            pass_fds=pass_fds,
            check=False,
            timeout=deadline - time.monotonic(),
        )
        session["exit_code"] = result.returncode
    finally:
        del session["started"], session["boot"]
        session.update(seconds=time.monotonic() - start, timing_complete=True)
        write_json(ledger, sessions)
        print(
            f"本次 {session['seconds']:.2f} s，剩餘 {(remaining - session['seconds']) / 3600:.4f} 卡時",
            flush=True,
        )
    return result.returncode


def execute(args):
    if args.status:
        from .budget_usage import attempts

        run = ROOT / "sweep"
        output = run / "outputs.jsonl"
        count = len(output.read_bytes().splitlines()) if output.exists() else 0
        logged = sum(event["seconds"] for event in attempts(run))
        sessions = status_sessions(ROOT)
        balance = LIMIT - sum(s["seconds"] for s in sessions)
        print(f"{count}/1608 已保存，載入至最近檢查點累計 {logged / 3600:.4f} 卡時")
        print(f"含啟動、失敗的保守餘額 {balance / 3600:.4f} 卡時")
        if any(not s["timing_complete"] for s in sessions):
            print("執行中或計時中斷，無法核實的時間保留扣額")
        return
    pilot_report(PILOT)
    _, _, remaining = split()
    ROOT.mkdir(exist_ok=True)
    with exclusive_run(ROOT) as lock:
        path = ROOT / "remaining.jsonl"
        data = "".join(
            json.dumps(asdict(q), ensure_ascii=False) + "\n" for q in remaining
        )
        if path.exists() and path.read_text() != data:
            raise ValueError("剩餘題單已變更")
        if not path.exists():
            write_atomic(path, data)
        print(f"G05.3 的 96 筆已核對，新增題單共 {len(remaining)} 題", flush=True)
        if args.generate:
            run = ROOT / "sweep"
            if (run / "summary.json").exists():
                replay(run, path, RANKINGS)
                settle_sessions(ROOT, lock)
                print("已完成")
                return
            if run.exists() and not (ROOT / "sessions.json").exists():
                raise ValueError("缺少累計用量")
            raise SystemExit(
                supervise(
                    ROOT,
                    [
                        sys.executable,
                        "-m",
                        "taqclaw.budget_sweep",
                        "--run",
                        str(run),
                        "--questions",
                        str(path),
                        "--verify-pilot",
                        str(PILOT),
                    ],
                    pass_fds=(lock.fileno(),),
                )
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument(
        "--status", action="store_true", help="顯示已保存題數、用量與保守餘額"
    )
    action.add_argument(
        "--generate", action="store_true", help="生成或續跑，預設只核對舊結果及題單"
    )
    try:
        execute(parser.parse_args())
    except BlockingIOError:
        parser.error("已有程序執行中，請用 --status 查看進度")
    except subprocess.TimeoutExpired:
        parser.error("已達單卡時間限制，保留最後一份檢查點")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
