"""Compare saved G04 groups with pinned TAQ on CPU, without loading a model."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from check_taq import Model, load_reference, tokenize

from taqclaw.taq import SEED, Batch, simulate
from taqclaw.verification import digest, file_hash, verify_layers


def load_json(path):
    return json.loads(path.read_bytes())


def shared_map(ref):
    # Reconstruct the G03 synthetic fixture, independently of the saved scores.
    generator = torch.Generator().manual_seed(SEED)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    batches = [
        Batch(task, torch.randn(32, 2, 3, 4, generator=generator), mask)
        for task in ("Math", "Logic")
    ]
    model = Model()
    model.batches = iter(batches)
    info, stability = ref.score_layers_taq(
        model, tokenize, batches, 1024, "cpu", batch_size=1
    )
    shared = simulate()["rankings"]["shared"]
    default, _ = ref.taq_allocate_bits(info, stability)
    mixed, scores = ref.taq_allocate_bits(info, stability, top_k_8bit_percent=50)
    for field in ("info", "stability", "combined"):
        if scores[field] != shared[field]:
            raise ValueError(f"G03 合成分數不符 {field}")
    ranking = sorted(range(32), key=scores["combined"].__getitem__, reverse=True)
    if ranking != shared["ranking"] or default.count(8) != 8 or mixed.count(8) != 16:
        raise ValueError("合成排名或預算不符")
    print("default K =", default.count(8), "50% W8 indices =", sorted(ranking[:16]))
    return mixed


def compare(run, ref):
    settings = load_json(run / "settings.json")
    summary = load_json(run / "summary.json")
    if (
        digest(settings) != summary["run_sha256"]
        or file_hash(run / "outputs.jsonl") != summary["outputs_sha256"]
    ):
        raise ValueError("G04 設定或輸出雜湊不符")
    mixed = shared_map(ref)
    maps = {"W4": [4] * 32, "W8": [8] * 32, "Mixed-16": mixed}
    if maps != settings["bit_maps"] or settings["quantization"]["group_size"] != 128:
        raise ValueError("G04 精度表或組長不符")

    for name, bits in maps.items():
        data = load_json(run / f"{name}.json")
        if digest(data) != summary["evidence_sha256"][name] or data[
            "run_sha256"
        ] != digest(settings):
            raise ValueError(f"{name} 逐層證據雜湊不符")
        verify_layers(data, bits)
        groups = defaultdict(list)
        for layer in data["layers"]:
            groups[layer["bits"]].extend(layer["linear"].values())
        # Each original group occupies one row so no groups share a scale.
        for bit, samples in sorted(groups.items()):
            raw = torch.tensor([s["original"] for s in samples], dtype=torch.float16)
            saved = torch.tensor([s["actual"] for s in samples], dtype=torch.float16)
            linear = torch.nn.Linear(128, len(samples), bias=False)
            linear.weight = torch.nn.Parameter(raw, requires_grad=False)
            upstream = ref.QuantLinearWB(linear, wbit=bit, group_size=128)
            restored = upstream._dequant_weight_to("cpu")
            torch.testing.assert_close(restored, saved, rtol=0, atol=0)
            print(
                f"config={name} bits={bit} groups={len(samples)} values={saved.numel()} max_abs_error=0"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    source = (
        Path(__file__).resolve().parents[1] / "third_party/taq/TAQ-9217/run_taq_icml.py"
    )
    torch.set_num_threads(1)
    compare(args.run, load_reference(source))
