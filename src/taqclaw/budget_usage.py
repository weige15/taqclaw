"""One atomic cumulative snapshot per attempt, including interrupted loads."""

import json
import time
from uuid import uuid4

from .budget import read_lines
from .verification import write_atomic


def attempts(run):
    path = run / "attempts.jsonl"
    events = read_lines(path) if path.exists() else []
    ids = [e["attempt_id"] for e in events if "attempt_id" in e]
    if len(ids) != len(set(ids)):
        raise ValueError("重複計時")
    return events


class Attempt:
    def __init__(self, run, name, missing):
        self.start = time.monotonic()
        self.path = run / "attempts.jsonl"
        self.previous = attempts(run)
        self.event = {
            "configuration": name,
            "started_unix": time.time(),
            "missing": missing,
            "attempt_id": uuid4().hex,
            "timing_complete": False,
        }
        self.save(0, 0)

    def save(self, allocated, reserved, **details):
        self.event.update(
            seconds=time.monotonic() - self.start,
            peak_allocated=allocated,
            peak_reserved=reserved,
            **details,
        )
        write_atomic(
            self.path,
            "".join(
                json.dumps(e, allow_nan=False) + "\n"
                for e in [*self.previous, self.event]
            ),
        )
