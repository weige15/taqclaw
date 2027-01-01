"""Exact-match grading against the entire expected roster."""

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction

from .questions import Question, validate

NUMBER = re.compile(
    r"[+-]?\$?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
)
MARKER = re.compile(
    r"^[ \t]*(?:final answer:|####)[ \t]*", re.IGNORECASE | re.MULTILINE
)
LABELS = {"boolean": {"true", "false"}, "yes_no": {"yes", "no"}}


def normalize(method: str, text: str) -> str | None:
    value = text.strip().lower().removesuffix(".").strip()
    if method == "number":
        value = value.replace("−", "-")
        if len(value) > 256:
            return None
        if NUMBER.fullmatch(value):
            value = value.replace(",", "").replace("$", "")
        elif not re.fullmatch(r"[+-]?[0-9]+/[0-9]+", value):
            return None
        try:
            return str(Fraction(value))
        except ZeroDivisionError:
            return None
    if method == "choice":
        if re.fullmatch(r"[abc]|\([abc]\)", value):
            return value.strip("()")
        return None
    if method not in LABELS:
        raise ValueError(f"未知評分方式 {method}")
    return value if value in LABELS[method] else None


@dataclass(frozen=True)
class Prediction:
    id: str
    text: str = ""
    input_truncated: bool = False
    output_truncated: bool = False


def grade(q: Question, answer: Prediction | None) -> str:
    expected = normalize(q.method, q.gold)
    if expected is None:
        raise ValueError(f"無效標準答案 {q.id}")
    if answer is None:
        return "missing"
    if answer.id != q.id:
        raise ValueError("預測與題號不符")
    if answer.input_truncated:
        return "input_truncated"
    if answer.output_truncated:
        return "output_truncated"
    text = answer.text.strip()
    if not text:
        return "missing"
    markers = list(MARKER.finditer(text))
    if len(markers) > 1:
        return "malformed"
    if markers:
        text = text[markers[0].end() :]
    actual = normalize(q.method, text)
    if actual is None:
        return "malformed"
    return "correct" if expected == actual else "wrong"


@dataclass
class Results:
    outcomes: dict[str, str]
    replays: int

    def summary(self) -> dict:
        counts = Counter(self.outcomes.values())
        return {
            "items": len(self.outcomes),
            "replays": self.replays,
            "correct": counts.pop("correct", 0),
            "errors": dict(counts),
        }


def score(questions: list[Question], predictions: Iterable[Prediction]) -> Results:
    validate(questions)
    ids = {q.id for q in questions}
    seen = {}
    replays = 0
    for p in predictions:
        if not isinstance(p.id, str) or p.id not in ids:
            raise ValueError("預測題號不在評測清單")
        if not isinstance(p.text, str) or not all(
            isinstance(flag, bool) for flag in (p.input_truncated, p.output_truncated)
        ):
            raise ValueError("預測欄位型別錯誤")
        if p.id in seen:
            replays += 1
        else:
            seen[p.id] = p
    return Results({q.id: grade(q, seen.get(q.id)) for q in questions}, replays)
