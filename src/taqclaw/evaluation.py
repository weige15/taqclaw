"""Local checkpoints and development-only CLI reports."""

import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from statistics import mean
from uuid import uuid4

from .comparison import BOOTSTRAP_SEED, DRAWS, compare
from .questions import (
    DATASETS,
    G04_QUOTAS,
    SEED,
    TASKS,
    TEMPLATE,
    Question,
    balanced_splits,
    fingerprint,
    g04_questions,
    read_public,
    source_overlap,
)
from .scoring import Prediction, Results, normalize, score


def counts(questions: list[Question]) -> dict:
    return {"items": len(questions), "sources": len({q.source for q in questions})}


def spot_check(dev: list[Question]) -> dict:
    """Exercise the output parser using independently formatted gold and invalid replies."""
    report = {}
    for dataset in DATASETS:
        method = dataset.method
        subset = [q for q in dev if q.method == method][
            : 9 if dataset.task == "Math" else 3
        ]
        if not subset:
            raise ValueError(f"缺少開發題 {method}")
        predictions = []
        wrong = []
        for q in subset:
            value = q.gold.swapcase().strip("()")
            if method == "number":
                value = value.replace(",", "")
                alternative = "1" if normalize(method, q.gold) == "0" else "0"
            else:
                alternative = {
                    "TRUE": "False",
                    "FALSE": "True",
                    "YES": "No",
                    "NO": "Yes",
                    "A": "B",
                    "B": "C",
                    "C": "A",
                }[value.upper()]
            wrong.append(Prediction(q.id, alternative))
            predictions.append(Prediction(q.id, f"Final answer: {value}."))
        positive = score(subset, predictions)
        incorrect = score(subset, wrong)
        negative = score(subset, [Prediction(q.id, "?") for q in subset])
        if (
            set(positive.outcomes.values()) != {"correct"}
            or set(incorrect.outcomes.values()) != {"wrong"}
            or set(negative.outcomes.values()) != {"malformed"}
        ):
            raise ValueError(f"開發題評分抽查失敗 {method}")
        report[method] = {
            "formatted_gold": positive.summary(),
            "wrong": incorrect.summary(),
            "invalid": negative.summary(),
            "ids": [q.id for q in subset],
        }
    return report


def read_predictions(data: bytes):
    for i, line in enumerate(data.splitlines(), 1):
        try:
            yield Prediction(**json.loads(line))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"預測 JSONL 第 {i} 行無效") from exc


def summarize(dev: list[Question], result: Results) -> dict:
    tasks = {}
    for task in TASKS:
        outcomes = [result.outcomes[q.id] for q in dev if q.task == task]
        if not outcomes:
            raise ValueError(f"開發切分缺少 {task}")
        tasks[task] = {
            "items": len(outcomes),
            "accuracy": outcomes.count("correct") / len(outcomes),
        }
    return {
        **result.summary(),
        "tasks": tasks,
        "macro_accuracy": mean(t["accuracy"] for t in tasks.values()),
    }


def manifest_text(rows: list[Question], *, router: bool = False) -> str:
    return "".join(
        json.dumps(
            {"prompt": q.prompt} if router else asdict(q),
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n"
        for q in rows
    )


def experiment_config() -> dict:
    return {
        "datasets": [asdict(d) for d in DATASETS],
        "template": TEMPLATE,
        "split_seed": SEED,
        "selection": "sha256(seed:balance:id), equal task counts per split",
        "g04": {
            "order": "sha256(seed:g04:id)",
            "distinct_sources": True,
            "quotas": G04_QUOTAS,
        },
        "bootstrap_seed": BOOTSTRAP_SEED,
        "draws": DRAWS,
        "modules": {
            name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("questions.py", "scoring.py", "comparison.py", "evaluation.py")
        },
    }


def evaluate(fetch: bool, candidate: Path | None, reference: Path | None) -> dict:
    if reference is not None and candidate is None:
        raise ValueError("--reference 需搭配 --candidate")
    pool = read_public(Path("local/dev"), fetch)
    for q in pool:
        if normalize(q.method, q.gold) is None:
            raise ValueError(f"無效標準答案 {q.id}")
    splits = balanced_splits(pool)
    questions = [q for rows in splits.values() for q in rows]
    dev = sorted(splits["development"], key=lambda q: q.id)
    small = g04_questions(dev)
    inventory = {
        split: {task: counts([q for q in rows if q.task == task]) for task in TASKS}
        for split, rows in splits.items()
    }
    files = {}
    for name, rows in {**splits, "g04": small}.items():
        files[f"{name}.jsonl"] = manifest_text(rows)
        files[f"router/{name}.jsonl"] = manifest_text(rows, router=True)
    manifest = "".join(files[f"{split}.jsonl"] for split in splits)
    files["questions.jsonl"] = manifest
    config_text = json.dumps(experiment_config(), indent=2, sort_keys=True)
    report = {
        "run_id": uuid4().hex,
        "inventory": inventory,
        "g04": counts(small),
        "g04_sha256": fingerprint(files["g04.jsonl"]),
        "source_overlap": source_overlap(questions),
        "manifest_sha256": fingerprint(manifest),
        "config_sha256": fingerprint(config_text),
    }
    files["config.json"] = config_text
    if candidate is None:
        report["parser_check"] = spot_check(dev)
    else:
        systems = {}
        for name, path in (("candidate", candidate), ("reference", reference)):
            if path is None:
                continue
            data = path.read_bytes()
            result = score(dev, read_predictions(data))
            systems[name] = result
            report[name] = {
                **summarize(dev, result),
                "sha256": sha256(data).hexdigest(),
            }
            files[name + ".json"] = json.dumps(asdict(result))
        if reference is not None:
            report["development"] = compare(
                dev, systems["candidate"], systems["reference"]
            )
    save_run(report, files)
    return report


def save_run(report: dict, files: dict[str, str]) -> None:
    """Write the checksum list last so partial runs are recognizable."""
    run = Path("local/runs") / report["run_id"]
    run.mkdir(parents=True, exist_ok=False)
    report["files_sha256"] = {name: fingerprint(text) for name, text in files.items()}
    files["report.json"] = json.dumps(report, indent=2)
    files["manifest.sha256"] = "".join(
        f"{fingerprint(text)}  {name}\n" for name, text in files.items()
    )
    (run / "router").mkdir()
    for name, content in files.items():
        (run / name).write_bytes(content.encode())
