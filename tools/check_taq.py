"""Run the pinned scoring and weight quantization reference against CPU fixtures."""

import argparse
import ast
import hashlib
import math
import random
import time
import typing
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from taqclaw.quantization import quantize_dequantize
from taqclaw.taq import SEED, Batch, calibrate, simulate


def load_reference(path):
    source = path.read_bytes()
    if (
        hashlib.sha256(source).hexdigest()
        != "423da65149b16296f3f675c22b5af023522cf7504fc8daae163784f2ea757645"
    ):
        raise ValueError("請使用指定的 a059040 原始檔")
    tree = ast.parse(source)
    names = {
        "QuantLinearWB",
        "quantize_with_bit_map",
        "get_transformer_layers",
        "score_layers_taq",
        "taq_allocate_bits",
        "_zscore",
        "_Reservoir",
        "get_num_layers",
        "_resolve_device",
    }
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names
    ]
    env = {
        "torch": torch,
        "nn": torch.nn,
        "F": torch.nn.functional,
        "random": random,
        "time": time,
        "math": math,
        "List": list,
        "Optional": typing.Optional,
    }
    exec(compile(tree, str(path), "exec"), env)  # noqa: S102 - exact SHA-256 checked above
    return SimpleNamespace(**env)


class Encoding(dict):
    def to(self, device):
        return self


def tokenize(rows, **kwargs):
    batch = rows[0]
    enc = Encoding(input_ids=torch.zeros(batch.layers[0].shape[:2], dtype=torch.long))
    if batch.mask is not None:
        enc["attention_mask"] = batch.mask
    return enc


class Model:
    model = SimpleNamespace(layers=range(32))

    def eval(self):
        pass

    def __call__(self, **kwargs):
        batch = next(self.batches)
        return SimpleNamespace(hidden_states=(None, *batch.layers))


def check(ref, batches, capacity):
    reports = calibrate(batches, reservoir_size=capacity)
    for scope, report in reports.items():
        selected = [b for b in batches if scope in ("shared", b.task)]
        model = Model()
        model.batches = iter(selected)
        random.seed(SEED)
        torch.manual_seed(SEED)
        info, stability = ref.score_layers_taq(
            model,
            tokenize,
            selected,
            1024,
            "cpu",
            reservoir_size=capacity,
            batch_size=1,
        )
        for plan in report["plans"]:
            bits, scores = ref.taq_allocate_bits(
                info, stability, top_k_8bit_percent=100 * plan["k"] / 32
            )
            for key in ("info", "stability", "combined"):
                if scores[key] != report[key]:
                    raise AssertionError((scope, key, scores[key], report[key]))
            order = sorted(range(32), key=scores["combined"].__getitem__, reverse=True)
            if order != report["ranking"]:
                raise AssertionError((scope, order))
            if plan["k"] == 0:
                if (
                    bits.count(8) != 1
                    or bits[order[0]] != 8
                    or plan["bits"] != [4] * 32
                ):
                    raise AssertionError("K=0")
            elif bits != plan["bits"]:
                raise AssertionError((scope, plan["k"]))


def check_weights(ref):
    generator = torch.Generator().manual_seed(SEED)
    fixtures = [
        ("constants", torch.tensor([[-3.5], [0.0], [1.25]]).expand(3, 128), 128),
        ("small_range", torch.tensor([[0.0, 1e-9, 1e-8, 0.0]]), 2),
        ("padding", torch.randn(4, 259, generator=generator).half(), 128),
        ("strided", torch.randn(12, 5, generator=generator).T, 4),
        ("single", torch.tensor([[-0.75]]), 128),
    ]
    for bits in (4, 8):
        limit = (1 << bits) - 1
        ties = torch.tensor([[0.0, 0.5, 1.5, 2.5, 3.5, limit]])
        for name, weight, size in [*fixtures, ("ties", ties, 6)]:
            layer = torch.nn.Linear(weight.shape[1], weight.shape[0], bias=False)
            layer.weight = torch.nn.Parameter(weight, requires_grad=False)
            reference = ref.QuantLinearWB(layer, wbit=bits, group_size=size)
            expected = reference._dequant_weight_to("cpu")
            actual = quantize_dequantize(weight, bits, size)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            print(
                f"OK W{bits} {name} group={size} elements={weight.numel()} max_abs_error=0"
            )


def check_maps(ref):
    """Apply every budget to a fresh copy of the same tiny 32-block fixture."""
    torch.manual_seed(SEED)
    layers = torch.nn.ModuleList(
        torch.nn.Sequential(torch.nn.Linear(131, 3, bias=False)) for _ in range(32)
    )
    for plan in simulate()["rankings"]["shared"]["plans"]:
        model = SimpleNamespace(model=SimpleNamespace(layers=deepcopy(layers)))
        ref.quantize_with_bit_map(model, plan["bits"])
        for original, block, bits in zip(
            layers, model.model.layers, plan["bits"], strict=True
        ):
            expected = block[0]._dequant_weight_to("cpu")
            actual = quantize_dequantize(original[0].weight, bits)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        print(f"OK K={plan['k']} layers=32 max_abs_error=0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    ref = load_reference(parser.parse_args().source)
    torch.set_num_threads(1)
    check_weights(ref)
    check_maps(ref)
    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn(32, 2, 85, 5, generator=generator)
    mask = torch.ones(2, 85, dtype=torch.long)
    mask[0, ::3] = 0
    mask[1, -5:] = 0
    check(ref, [Batch("Math", x, mask), Batch("Logic", x.flip(0), mask)], 64)
    print("OK multi-row mask shared/Math/Logic")
    for tokens, capacity, padding in [
        (4, 256, 4),
        (4, 256, 3),
        (128, 256, 0),
        (137, 9, 3),
        (140, 256, 2),
    ]:
        batches = []
        for task in ("Math", "Logic") * 3:
            layers = torch.randn(32, 1, tokens, 5, generator=generator).half()
            mask = torch.arange(tokens)[None, :] >= padding if padding else None
            batches.append(Batch(task, layers, mask))
        check(ref, batches, capacity)
        print(
            f"OK tokens={tokens} padding={padding} reservoir={capacity} shared/Math/Logic"
        )


if __name__ == "__main__":
    main()
