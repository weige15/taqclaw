"""Freeze prompt-only predictions locally before any answer lookup."""

import argparse
import os
import resource
import subprocess
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from statistics import median, quantiles

from .budget import read_json, read_lines
from .development import FULL, FULL_HASH
from .quantclaw import VERSION, Router, verify_install
from .questions import DATASETS, TEMPLATE
from .verification import digest, file_hash, write_json

# Exploratory policy derived from G05.4. None (failure) also selects TAQ-8.
POLICY = {
    "math": "TAQ-8",
    "boolean": "W8",
    "web_of_lies": "W8",
    "logical_deduction": "TAQ-8",
}
METHODS = {
    "number": "math",
    "boolean": "boolean",
    "yes_no": "web_of_lies",
    "choice": "logical_deduction",
}
SUFFIXES = {
    TEMPLATE.format(question="", form=d.form): METHODS[d.method] for d in DATASETS
}
MODES = ("content", "full", "format")
DEFAULT = Path("local/runs/quantclaw")


def configuration(label):
    return "TAQ-8" if label is None else POLICY[label]


def split_prompt(prompt):
    for suffix, label in SUFFIXES.items():
        if prompt.endswith(suffix):
            return prompt.removesuffix(suffix), label
    raise ValueError("未知的答案格式尾行")


def classify(router, prompts):
    results = {mode: [] for mode in MODES}
    for i, prompt in enumerate(prompts):
        content, form = split_prompt(prompt)
        results["format"].append({"predicted_task_type_id": form})
        # Alternate order so one mode doesn't systematically go first.
        order = ("content", "full") if i % 2 == 0 else ("full", "content")
        for mode in order:
            start = time.perf_counter_ns()
            row = router.predict(content if mode == "content" else prompt)
            row["ms"] = (time.perf_counter_ns() - start) / 1e6
            results[mode].append(row)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(prompts)}", flush=True)
    return results


def summarize(rows):
    labels = [r["predicted_task_type_id"] for r in rows]
    failures = Counter(r["failure"] for r in rows if "failure" in r)
    counts = Counter(map(configuration, labels))
    summary = {
        "requests": dict(counts),
        "failures": dict(failures),
        "fallbacks": labels.count(None),
        "fallback_rate": labels.count(None) / len(rows),
        "labels_sha256": digest(labels),
    }
    if rows and "ms" in rows[0]:
        times = [r["ms"] for r in rows]
        summary.update(
            p50_ms=median(times), p95_ms=quantiles(times, n=20, method="inclusive")[-1]
        )
    return summary


def freeze(run):
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TQDM_DISABLE="1")
    if run.exists():
        raise FileExistsError(f"{run} 已存在，請直接重播或用 --run 指定新目錄")
    verify_install()
    if file_hash(FULL) != FULL_HASH:
        raise ValueError("development 題單不符")
    prompts = [r["prompt"] for r in read_lines(FULL)]
    run.mkdir(parents=True, exist_ok=False)
    index = run / "index"
    start = time.perf_counter()
    router = Router(index)
    cold = time.perf_counter() - start
    import torch

    manifest = {
        "version": VERSION,
        "policy": POLICY,
        "development_sha256": FULL_HASH,
        "prompts_sha256": digest(prompts),
        "index": {p.name: file_hash(p) for p in sorted(index.iterdir())},
        "packages": {
            p: version(p)
            for p in (
                "torch",
                "transformers",
                "sentence-transformers",
                "numpy",
                "tokenizers",
            )
        },
        "threads": torch.get_num_threads(),
        "cold_start_s": cold,
    }
    write_json(run / "manifest.json", manifest)
    predictions = classify(router, prompts)
    write_json(run / "predictions.json", predictions)
    summary = {
        "manifest_sha256": digest(manifest),
        "predictions_sha256": digest(predictions),
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "modes": {m: summarize(rows) for m, rows in predictions.items()},
    }
    write_json(run / "summary.json", summary)
    print(f"預測已凍結於 {run}，SHA-256 {summary['predictions_sha256']}")


def load_frozen(run, prompts):
    manifest, predictions, summary = (
        read_json(run / f"{name}.json")
        for name in ("manifest", "predictions", "summary")
    )
    if (
        manifest["version"] != VERSION
        or manifest["policy"] != POLICY
        or manifest["development_sha256"] != FULL_HASH
        or manifest["prompts_sha256"] != digest(prompts)
        or set(predictions) != set(MODES)
        or any(len(rows) != len(prompts) for rows in predictions.values())
        or digest(manifest) != summary["manifest_sha256"]
        or digest(predictions) != summary["predictions_sha256"]
        or summary["modes"] != {m: summarize(rows) for m, rows in predictions.items()}
    ):
        raise ValueError("預測、摘要或題序不符")
    return (
        manifest,
        summary,
        {
            m: [r["predicted_task_type_id"] for r in rows]
            for m, rows in predictions.items()
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT)
    args = parser.parse_args()
    try:
        freeze(args.run)
    except (ValueError, OSError, ImportError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
