"""Replay G05.1 sampling with token positions only. No model or prompts."""

import argparse
import json
import random
from pathlib import Path

import torch

from taqclaw.taq import LAYERS, _Layer
from taqclaw.verification import digest


def first_token_counts(sample, report):
    settings = report["settings"]
    size = settings["reservoir_size"]
    rng = random.Random(settings["seed"])
    perm = torch.Generator(device="cpu").manual_seed(settings["seed"])
    pools = [_Layer(size, 1) for _ in range(LAYERS)]
    for q in sample:
        if report["scope"] in ("shared", q["task"]):
            positions = torch.arange(q["valid_tokens"], dtype=torch.float32).reshape(
                -1, 1
            )
            for pool in pools:
                pool.sample(positions, perm, rng)
    return [int((pool.samples[: pool.seen] == 0).sum()) for pool in pools]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    sample = json.loads((run / "sample.json").read_bytes())
    result = json.loads((run / "rank.json").read_bytes())
    if digest(sample) != result["sample_sha256"]:
        parser.error("抽樣清單與排名不符")
    for scope, report in result["rankings"].items():
        counts = first_token_counts(sample, report)
        print(
            scope,
            "layers without position 0:",
            [i for i, n in enumerate(counts) if not n],
        )


if __name__ == "__main__":
    main()
