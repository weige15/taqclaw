import pytest

from taqclaw import development
from taqclaw.budget_report import resources
from taqclaw.budget_usage import Attempt, attempts
from taqclaw.verification import write_json


def test_interruption_and_resume(tmp_path, monkeypatch):
    ticks = iter([0, 1, 2, 5, 9, 10, 11, 16])
    monkeypatch.setattr("taqclaw.budget_usage.time.monotonic", lambda: next(ticks))
    first = Attempt(tmp_path, "W4", 2)
    first.save(2, 3)
    first.save(4, 5)
    # Process dies after persisting one answer, without running finally.
    rows = {("W4", "a"): {"seconds": 2}}
    second = Attempt(tmp_path, "W4", 1)
    second.save(3, 4)
    second.save(3, 4, timing_complete=True)
    rows["W4", "b"] = {"seconds": 3}
    events = attempts(tmp_path)
    assert len(events) == 2
    report = resources(rows, events, [])
    assert report["card_hours_are_lower_bounds"]
    assert report["estimate_284_hours"] is None
    assert report["new_card_hours"] == 12 / 3600
    assert report["configurations"]["W4"]["peak_reserved"] == 5
    path = tmp_path / "attempts.jsonl"
    path.write_text(path.read_text() * 2)
    with pytest.raises(ValueError, match="重複"):
        attempts(tmp_path)


def test_interrupted_supervisor_does_not_reset_budget(tmp_path):
    write_json(
        tmp_path / "sessions.json", [{"seconds": 10800, "timing_complete": False}]
    )
    with pytest.raises(SystemExit, match="剩餘"):
        development.supervise(tmp_path, [])


def test_failure_charged(tmp_path):
    import sys

    assert development.supervise(tmp_path, [sys.executable, "-c", "exit(3)"]) == 3
    sessions = development.read_json(tmp_path / "sessions.json")
    assert 0 < sessions[0]["seconds"] < 10800
    assert sessions[0]["exit_code"] == 3


def test_recover_upper_bound_after_supervisor_loss(monkeypatch, tmp_path):
    ledger = tmp_path / "sessions.json"
    write_json(
        ledger,
        [{"seconds": 10800, "timing_complete": False, "boot": "one", "started": 20}],
    )
    monkeypatch.setattr(development, "boot", lambda: "two")
    assert development.sessions_with_usage(ledger)[0]["seconds"] == 10800
    monkeypatch.setattr(development, "boot", lambda: "one")
    monkeypatch.setattr(development.time, "monotonic", lambda: 120)
    charged = development.sessions_with_usage(ledger)
    assert charged == [{"seconds": 100, "timing_complete": False}]
    write_json(ledger, charged)
    monkeypatch.setattr(development.time, "monotonic", lambda: 220)
    assert development.sessions_with_usage(ledger) == charged


def test_completed_run_settles_once_under_worker_lock(monkeypatch, tmp_path):
    ledger = tmp_path / "sessions.json"
    pending = [
        {"seconds": 10800, "timing_complete": False, "boot": "one", "started": 20}
    ]
    write_json(ledger, pending)
    monkeypatch.setattr(development, "boot", lambda: "one")
    monkeypatch.setattr(development.time, "monotonic", lambda: 120)

    def report():
        with development.exclusive_run(tmp_path) as lock:
            return development.settle_sessions(tmp_path, lock)

    with development.exclusive_run(tmp_path):
        with pytest.raises(BlockingIOError):
            report()
        assert development.read_json(ledger) == pending
    charged = report()
    assert charged == [{"seconds": 100, "timing_complete": False}]
    assert development.read_json(ledger) == charged
    monkeypatch.setattr(development.time, "monotonic", lambda: 220)
    assert report() == charged


def test_status_preserves_reservation_across_reboot(tmp_path, monkeypatch):
    ledger = tmp_path / "sessions.json"
    pending = [
        {"seconds": 10800, "timing_complete": False, "boot": "one", "started": 20}
    ]
    write_json(ledger, pending)
    monkeypatch.setattr(development, "boot", lambda: "two")
    development.status_sessions(tmp_path)
    assert development.read_json(ledger) == pending
    (tmp_path / "sweep").mkdir()
    write_json(tmp_path / "sweep/summary.json", {})
    with development.exclusive_run(tmp_path):
        development.status_sessions(tmp_path)
        assert development.read_json(ledger) == pending
    expected = [{"seconds": 10800, "timing_complete": False}]
    assert development.status_sessions(tmp_path) == expected
    assert development.read_json(ledger) == expected
    assert development.status_sessions(tmp_path) == expected
