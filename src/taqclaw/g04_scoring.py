"""Offline G04 replay. Only IDs, verdicts and aggregate counts leave this module."""

import argparse
import json
import re
import unicodedata
from collections import Counter
from hashlib import sha256
from pathlib import Path

from .questions import G04_QUOTAS, TASKS, TEMPLATE, Question
from .scoring import Prediction, score

CONFIGS = ("W4", "W8", "Mixed-16")
QUESTIONS = Path("local/runs/1f4d0c2e8d504c2e805731ac4916b852/g04.jsonl")
OUTPUTS = Path("runs/8e0f10fcfd53b1726a59ff3f/outputs.jsonl")
QUESTION_HASH = "3f39652004c02e8fb052fef1fe597aef32644c23d488be40d3e267b588da3183"
OUTPUT_HASH = "121852864b6b452512609bda753cc77206a1446041465ee77eac782d690e482c"

# Equivalent single-response rules for the pinned YAMLs in docs/g04-scoring.md.
GSM_STRICT = re.compile(r"#### (-?[0-9.,]+)")
GSM_FLEX = re.compile(r"-?[$0-9.,]{2,}|-?[0-9]+")
TRUTH = re.compile(
    r"\b(?:(no|does not tell the truth|is not telling the truth)"
    r"|yes|tells the truth|is telling the truth)\b"
)


def choice_key(text: str) -> str:
    return "".join(
        c for c in text.lower() if not unicodedata.category(c).startswith("P")
    )


def choice_answer(prompt: str, text: str) -> str | None:
    if match := re.search(r"\([A-Z]\)", text):
        return match[0]
    # Only the original BBH input belongs to the options, not our format hint.
    suffix = TEMPLATE.format(question="", form="A, B or C")
    stem = prompt.removesuffix(suffix)
    options = re.findall(r"\([A-Z]\)([^\n^(]*)", stem)
    labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(options)]
    lookup = {
        choice_key(s.strip()): f"({k})" for k, s in zip(labels, options, strict=True)
    }
    alternatives = sorted(map(re.escape, lookup), key=len, reverse=True)
    if (
        alternatives
        and (match := re.search("|".join(alternatives), choice_key(text)))
        and match[0]
    ):
        return lookup[match[0]]
    if labels and (match := re.search(rf":\s*([{labels}])", text)):
        return f"({match[1]})"
    return None


def extract(q: Question, text: str, flexible: bool) -> str | None:
    if q.method == "number":
        if flexible:
            matches = GSM_FLEX.findall(text)
            return matches[-1] if matches else None
        match = GSM_STRICT.search(text)
        return match[1] if match else None
    if not flexible:
        return text
    if q.method == "boolean":
        match = re.search(r"\b(True|False)\b", text)
        return match[0] if match else None
    if q.method == "yes_no":
        match = TRUTH.search(text.lower())
        if match:
            return "no" if match[1] else "yes"
        return None
    if q.method == "choice":
        return choice_answer(q.prompt, text)
    raise ValueError("未知題型")


def exact_key(task: str, value: str) -> str:
    patterns = (
        (",", r"\$", r"(?s).*#### ", r"\.$")
        if task == "Math"
        else (r"\.$", ",", "\n", r"\\", '"')
    )
    for pattern in patterns:
        value = re.sub(pattern, "", value)
    return value.lower()


def verdict(q: Question, text: str, flexible: bool) -> str:
    value = extract(q, text, flexible)
    if value is None:
        return "no_match"
    return (
        "correct" if exact_key(q.task, value) == exact_key(q.task, q.gold) else "wrong"
    )


def summarize(questions, outcomes):
    counts = Counter(outcomes.values())
    accuracy = {}
    for task in TASKS:
        items = [outcomes[q.id] for q in questions if q.task == task]
        accuracy[task] = items.count("correct") / len(items)
    accuracy["macro"] = sum(accuracy.values()) / len(TASKS)
    return {"accuracy": accuracy, "counts": dict(counts), "outcomes": outcomes}


def replay(questions: list[Question], records: list[dict]) -> dict:
    if Counter(q.method for q in questions) != G04_QUOTAS or any(
        q.split != "development" for q in questions
    ):
        raise ValueError("需要 G04 固定開發題組")
    tasks = {q.id: q.task for q in questions}
    groups = {name: {} for name in CONFIGS}
    for row in records:
        name, key = row["configuration"], row["id"]
        if name not in groups or key not in tasks or tasks[key] != row["task"]:
            raise ValueError("配置、題號或任務不符")
        if key in groups[name]:
            raise ValueError(f"重複紀錄 {name} {key}")
        groups[name][key] = Prediction(
            key, row["text"], row["input_truncated"], row["output_truncated"]
        )

    report = {}
    for name, answers in groups.items():
        if answers.keys() != tasks.keys():
            raise ValueError(f"{name} 缺少推論紀錄")
        current = score(questions, answers.values()).outcomes
        result = {"current": summarize(questions, current)}
        for flag in ("input_truncated", "output_truncated"):
            result[flag] = sorted(k for k, p in answers.items() if getattr(p, flag))
        for rule in ("strict-match", "flexible-extract"):
            outcomes = {
                q.id: verdict(q, answers[q.id].text, rule == "flexible-extract")
                for q in questions
            }
            result[rule] = summarize(questions, outcomes)
            result[rule]["gained"] = [
                k
                for k, v in outcomes.items()
                if v == "correct" and current[k] != "correct"
            ]
            result[rule]["lost"] = [
                k
                for k, v in outcomes.items()
                if v != "correct" and current[k] == "correct"
            ]
        report[name] = result
    return report


def read_rows(path: Path, expected: str) -> list[dict]:
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"G04 SHA-256 不符 {path}")
    return [json.loads(line) for line in data.splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    args = parser.parse_args()
    try:
        questions = [Question(**r) for r in read_rows(args.questions, QUESTION_HASH)]
        report = replay(questions, read_rows(args.outputs, OUTPUT_HASH))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
