"""Pinned public development inputs. Only Question.prompt crosses the router boundary."""

import json
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeVar
from urllib.request import urlopen

T = TypeVar("T")

GSM = "openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c"
BBH = "suzgunmirac/BIG-Bench-Hard/9ee07bd481feebf959a6b59d61ea57bdcf30964d"
SEED = 20270101
TASKS = ("Math", "Logic")
# Cover each Logic answer format without repeating a source.
G04_QUOTAS = {"number": 8, "boolean": 3, "yes_no": 3, "choice": 2}
SPLITS = ("calibration", "development", "validation")
TEMPLATE = "{question}\n\nEnd with a separate line: Final answer: <{form}>"


@dataclass(frozen=True)
class Dataset:
    path: str
    digest: str
    task: str
    method: str
    form: str


DATASETS = (
    Dataset(
        f"{GSM}/grade_school_math/data/train.jsonl",
        "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
        "Math",
        "number",
        "number",
    ),
    Dataset(
        f"{BBH}/bbh/boolean_expressions.json",
        "ea6c754ec005e2d3f2d085d349a740f593b5764f32ea4638ffed4cfc0061b12a",
        "Logic",
        "boolean",
        "True or False",
    ),
    Dataset(
        f"{BBH}/bbh/web_of_lies.json",
        "3e60323f8514a107fdb4edf35f8832a9171c5a09c0eaa47823559de905e8ab8b",
        "Logic",
        "yes_no",
        "Yes or No",
    ),
    Dataset(
        f"{BBH}/bbh/logical_deduction_three_objects.json",
        "e590fae72e3a6041fbd23bd8ff6b74baf44ca563f6ba40a041c55e7b867c1681",
        "Logic",
        "choice",
        "A, B or C",
    ),
)

TASK_BY_METHOD = {dataset.method: dataset.task for dataset in DATASETS}


@dataclass(frozen=True)
class Question:
    id: str
    source: str
    split: str
    task: str
    method: str
    prompt: str
    gold: str

    def route(self, predict: Callable[[str], T]) -> T:
        return predict(self.prompt)


def fingerprint(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def canonical(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def make_question(dataset: Dataset, text: str, gold: str) -> Question:
    stem = text
    if dataset.method == "choice":
        stem, marker, options = text.partition("Options:")
        if not marker or not options.strip():
            raise ValueError("缺少選項")
    if not stem.strip() or not gold.strip():
        raise ValueError("空白題幹或解答")
    source = fingerprint(canonical(stem))
    bucket = int(fingerprint(f"{SEED}:{source}"), 16) % 10
    split = SPLITS[0 if bucket < 6 else 1 if bucket < 8 else 2]
    prompt = TEMPLATE.format(question=text.strip(), form=dataset.form)
    return Question(
        fingerprint(canonical(text)),
        source,
        split,
        dataset.task,
        dataset.method,
        prompt,
        gold.strip(),
    )


def source_overlap(questions: list[Question]) -> int:
    memberships = {}
    for q in questions:
        memberships.setdefault(q.source, set()).add(q.split)
    return sum(len(splits) > 1 for splits in memberships.values())


def validate(questions: list[Question]) -> None:
    ids = set()
    sources = {}
    prompts = {}
    for q in questions:
        if q.split not in SPLITS or not q.source or not q.id or not q.prompt.strip():
            raise ValueError("無效的題目欄位")
        if q.method not in TASK_BY_METHOD:
            raise ValueError("未知任務或題型")
        if q.task != TASK_BY_METHOD[q.method]:
            raise ValueError("任務與題型不符")
        if q.id in ids:
            raise ValueError(f"重複題號 {q.id}")
        ids.add(q.id)
        if sources.setdefault(q.source, q.task) != q.task:
            raise ValueError(f"來源跨任務 {q.source}")
        if prompts.setdefault(canonical(q.prompt), q.split) != q.split:
            raise ValueError(f"題目跨切分 {q.id}")
    if source_overlap(questions):
        raise ValueError("來源跨切分")


def read_public(root: Path, fetch: bool = False) -> list[Question]:
    """Read and validate the full pinned pool, including unselected rows."""
    questions = []
    for dataset in DATASETS:
        path = root / Path(dataset.path).name
        download = fetch and not path.exists()
        if download:
            with urlopen(
                "https://raw.githubusercontent.com/" + dataset.path, timeout=60
            ) as response:
                data = response.read()
        else:
            data = path.read_bytes()
        if sha256(data).hexdigest() != dataset.digest:
            raise ValueError(f"{path} SHA-256 不符")
        if download:
            root.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=root) as tmp:
                cached = Path(tmp) / path.name
                cached.write_bytes(data)
                path.hardlink_to(cached)
        if dataset.method == "number":
            for line in data.splitlines():
                row = json.loads(line)
                _, marker, gold = row["answer"].rpartition("####")
                if not marker:
                    raise ValueError("缺少 GSM8K 最終答案")
                questions.append(make_question(dataset, row["question"], gold))
        else:
            for row in json.loads(data)["examples"]:
                questions.append(make_question(dataset, row["input"], row["target"]))
    validate(questions)
    return questions


def balanced_splits(pool: list[Question]) -> dict[str, list[Question]]:
    """Check the entire pool before subsampling, including rows we won't keep."""
    validate(pool)
    splits = {}
    for split in SPLITS:
        ordered = sorted(
            (q for q in pool if q.split == split),
            key=lambda q: fingerprint(f"{SEED}:balance:{q.id}"),
        )
        size = min(sum(q.task == task for q in ordered) for task in TASKS)
        if not size:
            raise ValueError(f"{split} 需要 Math 和 Logic 題目")
        remaining = dict.fromkeys(TASKS, size)
        selected = []
        for q in ordered:
            if remaining[q.task]:
                selected.append(q)
                remaining[q.task] -= 1
        splits[split] = selected
    return splits


def g04_questions(dev: list[Question]) -> list[Question]:
    """Pick the small inference roster independently of scores and input order."""
    if any(q.split != "development" for q in dev):
        raise ValueError("G04 只能抽取開發題")
    validate(dev)
    remaining = G04_QUOTAS.copy()
    selected = []
    sources = set()
    for q in sorted(dev, key=lambda q: fingerprint(f"{SEED}:g04:{q.id}")):
        if remaining[q.method] and q.source not in sources:
            selected.append(q)
            sources.add(q.source)
            remaining[q.method] -= 1
    if any(remaining.values()):
        raise ValueError(f"G04 開發題獨立來源不足，缺額 {remaining}")
    return selected
