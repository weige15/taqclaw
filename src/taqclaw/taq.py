"""Offline TAQ-IS for ordered, task-homogeneous batches of block outputs."""

import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from .quantization import quantization_settings

LAYERS = 32
BUDGETS = (0, 8, 16, 24, 32)
CANDIDATES = 128
SEED = 20270103
EPS = 1e-12


@dataclass(frozen=True)
class Batch:
    task: str
    layers: Sequence[Tensor]  # hidden_states[1:], each [batch, tokens, width]
    mask: Tensor | None = None


def allocate_bits(ranking: Sequence[int], k: int) -> list[int]:
    """Map a best-first permutation to bits in physical block order."""
    if type(k) is not int or k not in BUDGETS:
        raise ValueError(f"K 必須是 {BUDGETS} 之一")
    if (
        len(ranking) != LAYERS
        or any(type(i) is not int for i in ranking)
        or sorted(ranking) != list(range(LAYERS))
    ):
        raise ValueError("排名必須恰好包含 0–31 各一次")
    bits = [4] * LAYERS
    if k == 0:  # Upstream enforces a minimum of one W8 layer.
        return bits
    for i in ranking[:k]:
        bits[i] = 8
    return bits


def _standardize(values: list[float]) -> list[float]:
    mean = sum(values) / LAYERS
    centered = [v - mean for v in values]
    scale = math.sqrt(sum(x**2 for x in centered) / (LAYERS - 1) + EPS)
    return [x / scale for x in centered]


class _Layer:
    def __init__(self, capacity: int, width: int):
        self.samples = torch.empty(capacity, width, dtype=torch.float32, device="cpu")
        self.seen = self.elements = 0
        self.total = self.squares = 0.0

    def sample(self, x: Tensor, perm: torch.Generator, rng: random.Random):
        if len(x) > CANDIDATES:
            x = x[torch.randperm(len(x), generator=perm, device="cpu")[:CANDIDATES]]

        capacity = len(self.samples)
        fill = min(len(x), max(0, capacity - self.seen))
        if fill:
            self.samples[self.seen : self.seen + fill] = x[:fill]
            self.seen += fill
        for row in x[fill:]:
            self.seen += 1
            slot = rng.randrange(self.seen)
            if slot < capacity:
                self.samples[slot] = row

    def stability(self) -> float:
        if not self.elements:
            return 0.0
        variance = self.squares / self.elements - (self.total / self.elements) ** 2
        return -max(0.0, variance)

    def information(self) -> float:
        sample = self.samples[: self.seen]
        if len(sample) < 2:
            return 0.0
        centered = sample - sample.mean(0)
        # Match the upstream feature covariance even when the token Gram is smaller.
        covariance = (centered.T @ centered) / len(sample)
        spectrum = torch.linalg.eigvalsh(covariance).clamp_min_(0)
        p = spectrum / (spectrum.sum().item() + EPS)
        return -(p * (p + EPS).log()).sum().item()


def _digest(data: dict) -> str:
    encoded = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


class _Calibration:
    def __init__(self, seed: int, capacity: int, width: int):
        self.layers = [_Layer(capacity, width) for _ in range(LAYERS)]
        self.rng = random.Random(seed)
        self.perm = torch.Generator(device="cpu").manual_seed(seed)
        self.inputs = hashlib.sha256()
        self.tokens = 0
        self.settings = {
            "algorithm": "taq-is/a059040/cpu-v1",
            "torch": torch.__version__,
            "seed": seed,
            "reservoir_size": capacity,
            "candidates": CANDIDATES,
            "width": width,
            "weights": [0.5, 0.5],
            "epsilon": EPS,
        }

    def report(self, scope: str) -> dict:
        info = [layer.information() for layer in self.layers]
        stability = [layer.stability() for layer in self.layers]
        combined = [
            (h + s) / 2 for h, s in zip(_standardize(info), _standardize(stability))
        ]
        ranking = sorted(range(LAYERS), key=lambda i: (-combined[i], i))
        result = {
            "scope": scope,
            "settings": self.settings,
            "input_sha256": self.inputs.hexdigest(),
            "valid_tokens": self.tokens,
            "info": info,
            "stability": stability,
            "combined": combined,
            "ranking": ranking,
        }
        result["config_sha256"] = _digest(result)
        plans = []
        for k in BUDGETS:
            plan = {"k": k, "bits": allocate_bits(ranking, k)}
            plan["config_sha256"] = _digest(
                dict(ranking_sha256=result["config_sha256"], **plan)
            )
            plans.append(plan)
        return dict(**result, plans=plans)


def _validate_seed(seed: int) -> None:
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed 必須是 0 到 2**63-1 的整數")


@torch.no_grad()
def calibrate(
    batches: Iterable[Batch],
    *,
    seed: int = SEED,
    reservoir_size: int = 256,
    shared: bool = True,
) -> dict:
    """Score shared and task rankings in one pass, preserving batch order."""
    return calibrate_many(
        batches, seeds=(seed,), reservoir_size=reservoir_size, shared=shared
    )[seed]


@torch.no_grad()
def calibrate_many(
    batches: Iterable[Batch],
    *,
    seeds: Sequence[int],
    reservoir_size: int = 256,
    shared: bool = True,
) -> dict[int, dict]:
    """Stream once. Only reservoir sampling and final scoring vary by seed."""
    for seed in seeds:
        _validate_seed(seed)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("需要非空且不重複的種子")
    if type(reservoir_size) is not int or reservoir_size < 1:
        raise ValueError("reservoir_size 必須是正整數")
    runs: dict[str, dict[int, _Calibration]] = {}
    counts = Counter()
    width = None
    for batch in batches:
        if batch.task not in ("Math", "Logic"):
            raise ValueError("task 必須是 Math 或 Logic")
        if len(batch.layers) != LAYERS:
            raise ValueError("需要 32 層輸出，請排除 embedding")
        first = batch.layers[0]
        if first.ndim != 3 or min(first.shape) == 0:
            raise ValueError("每層需要非空 [B,T,D]")
        b, t, d = first.shape
        if width is not None and width != d:
            raise ValueError("各批次的 D 必須相同")
        width = d
        mask = batch.mask
        if mask is None:
            mask = torch.ones(b, t, dtype=torch.bool, device="cpu")
        if mask.shape != (b, t) or mask.device.type != "cpu":
            raise ValueError("mask 需要 CPU [B,T]")
        valid = mask.bool()
        n = int(valid.sum())
        counts[batch.task] += b
        active = []
        for name in ("shared", batch.task) if shared else (batch.task,):
            if name not in runs:
                runs[name] = {
                    seed: _Calibration(seed, reservoir_size, d) for seed in seeds
                }
            active.extend(runs[name].values())
        for run in active:
            run.tokens += n
        fingerprint = hashlib.sha256(f"{batch.task}:{b}:{n}:".encode())
        for i, layer in enumerate(batch.layers):
            if (
                layer.shape != first.shape
                or layer.device.type != "cpu"
                or not layer.is_floating_point()
            ):
                raise ValueError(f"第 {i} 層需要相同形狀的 CPU 浮點張量")
            x = layer[valid].float()
            squares = x.square().sum().item()
            if not math.isfinite(squares):
                raise ValueError(f"第 {i} 層有效元素或平方和非有限值")
            fingerprint.update(x.numpy())
            if not n:
                continue
            total = x.sum().item()
            for run in active:
                stats = run.layers[i]
                stats.elements += x.numel()
                stats.total += total
                stats.squares += squares
                stats.sample(x, run.perm, run.rng)
        for run in active:
            run.inputs.update(fingerprint.digest())
    if not counts:
        raise ValueError("需要至少一批校正資料")
    if shared and counts["Math"] != counts["Logic"]:
        raise ValueError("共用校正需要等量且非空的 Math 與 Logic")
    return {
        seed: {name: group[seed].report(name) for name, group in runs.items()}
        for seed in seeds
    }


def simulate(seed: int = SEED) -> dict:
    _validate_seed(seed)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]], device="cpu")
    batches = (
        Batch(
            task, torch.randn(LAYERS, 2, 3, 4, generator=generator, device="cpu"), mask
        )
        for task in ("Math", "Logic")
    )
    return {"simulation": True, "rankings": calibrate(batches, seed=seed)}


def g04_config(simulation: dict) -> dict:
    """Export only the shared synthetic K=16 map for the inference check."""
    if simulation.get("simulation") is not True:
        raise ValueError("G04 測試配置僅接受合成排名")
    shared = simulation["rankings"]["shared"]
    config = {
        "purpose": "G04 inference check only",
        "simulation": True,
        "k": 16,
        "bit_map": allocate_bits(shared["ranking"], 16),
        "ranking_sha256": shared["config_sha256"],
        "seed": shared["settings"]["seed"],
        "quantization": quantization_settings(),
    }
    return {**config, "config_sha256": _digest(config)}
