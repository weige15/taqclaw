"""Single-pass G05 calibration on the pinned G02 pool."""

import gc
import json
import math
import platform
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import torch

from .taq import LAYERS, SEED, Batch, allocate_bits, calibrate, calibrate_many
from .verification import digest, file_hash, write_atomic, write_json

POOL = Path("local/runs/1f4d0c2e8d504c2e805731ac4916b852/calibration.jsonl")
POOL_HASH = "511e40f8a562736cd97157fdb7b8984970c967e994668b4931395636893b9b34"
REFERENCE = Path("local/runs/faf7bfb62ae4405596da568b4dfae32d")
RANKING_SEEDS = (20270103, 20270104, 20270105)
SAMPLE_SEED = 20270105
BUDGETS = (8, 16, 24)
# G03 rank.json (9d5f2fc3...), shared order used for G04 Mixed-16.
G04 = [
    2,
    3,
    14,
    7,
    8,
    0,
    18,
    25,
    24,
    31,
    22,
    15,
    4,
    20,
    9,
    28,
    11,
    13,
    30,
    5,
    16,
    29,
    6,
    17,
    23,
    10,
    21,
    19,
    1,
    26,
    27,
    12,
]


def sample(rows):
    if any(
        q["split"] != "calibration" or q["task"] not in ("Math", "Logic") for q in rows
    ):
        raise ValueError("只接受 Math、Logic 校正題")
    if len({q["id"] for q in rows}) != len(rows):
        raise ValueError("重複題號")
    selected, sources, prompts = [], set(), set()
    counts = Counter()
    for q in sorted(rows, key=lambda q: digest([SAMPLE_SEED, q["id"]])):
        if counts[q["task"]] == 8 or q["source"] in sources:
            continue
        prompt = " ".join(q["prompt"].casefold().split())
        if not prompt or prompt in prompts:
            raise ValueError("空白或重複題目")
        prompts.add(prompt)
        sources.add(q["source"])
        counts[q["task"]] += 1
        selected.append(q)
    if counts != {"Math": 8, "Logic": 8}:
        raise ValueError("每個任務需要 8 個不同來源")
    return selected


def encode(tokenizer, rows):
    manifest, inputs = [], []
    for q in rows:
        encoded = tokenizer.apply_chat_template(
            [{"role": "user", "content": q["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            date_string="26 Jul 2024",
            return_dict=True,
            return_tensors="pt",
        )
        ids, mask = encoded["input_ids"], encoded["attention_mask"]
        if ids.ndim != 2 or ids.size(0) != 1 or not 1 <= ids.size(1) <= 1024:
            raise ValueError("需要單題 1–1024 tokens")
        if mask.shape != ids.shape or not torch.all(mask == 1):
            raise ValueError("單題無 padding，attention mask 必須全為 1")
        item = {k: q[k] for k in ("id", "source", "task", "method")}
        manifest.append(
            dict(item, valid_tokens=int(mask.sum()), ids_sha256=digest(ids[0].tolist()))
        )
        inputs.append((q["task"], ids, mask))
    return manifest, inputs


def forward(model, task, ids, mask, device, timing):
    tokens, attention = ids.to(device), mask.to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = perf_counter()
    states = model(
        input_ids=tokens,
        attention_mask=attention,
        output_hidden_states=True,
        use_cache=False,
        logits_to_keep=1,
    ).hidden_states
    if device == "cuda":
        torch.cuda.synchronize()
    timing["forward_s"].append(perf_counter() - start)
    shape = (*ids.shape, model.config.hidden_size)
    if (
        states is None
        or len(states) != LAYERS + 1
        or any(x.shape != shape or x.dtype != torch.float16 for x in states[1:])
    ):
        raise ValueError("需要 embedding 後 32 層 FP16 [1,T,D]")
    tick = perf_counter()
    batch = Batch(task, tuple(x.cpu() for x in states[1:]), mask)
    timing["transfer_s"] += perf_counter() - tick
    return batch


def batches(inputs, timing):
    from transformers import AutoModelForCausalLM

    from .inference import MODEL

    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model, loading = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if (
        any(loading.values())
        or getattr(model, "is_quantized", False)
        or model.config.hidden_size != 4096
    ):
        raise ValueError("原始 Llama 權重載入不完整或模型不符")
    model.eval().to("cuda")
    torch.cuda.synchronize()
    timing["load_s"] = perf_counter() - start
    for i, item in enumerate(inputs, 1):
        batch = forward(model, *item, "cuda", timing)
        tick = perf_counter()
        yield batch
        timing["accumulate_s"] += perf_counter() - tick
        del batch
        print(f"{i}/{len(inputs)}", flush=True)
    timing["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
    timing["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    del model
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    timing["remaining_allocated_bytes"] = torch.cuda.memory_allocated()
    timing["remaining_reserved_bytes"] = torch.cuda.memory_reserved()
    timing["free_bytes"], timing["total_bytes"] = torch.cuda.mem_get_info()
    timing["model_resident_s"] = perf_counter() - start
    print("Computing CPU rankings", flush=True)
    timing["report_start"] = perf_counter()


def compare(left, right):
    for order in (left, right):
        allocate_bits(order, 16)
    distance = sum((i - right.index(layer)) ** 2 for i, layer in enumerate(left))
    result = {"spearman": 1 - 6 * distance / (LAYERS * (LAYERS**2 - 1))}
    for k in BUDGETS:
        a, b = set(left[:k]), set(right[:k])
        result[str(k)] = {
            "overlap": len(a & b),
            "jaccard": len(a & b) / len(a | b),
            "left_only": sorted(a - b),
            "right_only": sorted(b - a),
        }
    return result


def summarize(reports, manifest):
    counts = Counter()
    for q in manifest:
        counts[q["task"]] += q["valid_tokens"]
    counts["shared"] = sum(counts.values())
    rankings = {}
    for scope in ("shared", "Math", "Logic"):
        report = reports[scope]
        order = report["ranking"]
        if report["valid_tokens"] != counts[scope] or not counts[scope]:
            raise ValueError("有效 token 數不符")
        for name in ("info", "stability", "combined"):
            if len(report[name]) != LAYERS or not all(map(math.isfinite, report[name])):
                raise ValueError("每項分數須有 32 個有限值")
        rankings[scope] = dict(
            report,
            simulation=False,
            layer_index=list(range(LAYERS)),
            bit_map={str(k): allocate_bits(order, k) for k in BUDGETS},
        )
    orders = {name: r["ranking"] for name, r in rankings.items()}
    orders["G04"] = G04
    comparisons = {
        f"{a}/{b}": compare(orders[a], orders[b]) for a, b in combinations(orders, 2)
    }
    return {
        "simulation": False,
        "rankings": rankings,
        "g04_synthetic": G04,
        "comparisons": comparisons,
    }


def verify_reference(manifest, settings):
    sample_path = REFERENCE / "sample.json"
    if (
        file_hash(sample_path)
        != "8cd7fbae6ebfdb7cd727dfdf83474562c66603068d35eb9f1f582f12b461430e"
        or manifest != json.loads(sample_path.read_bytes())
    ):
        raise ValueError("G05.1 題序、有效長度或 token ID 摘要不符")
    previous = REFERENCE / "settings.json"
    if (
        file_hash(previous)
        != "a834c5fda801fcc28286dcb1d2d35ad455482755e7b1cac94bbcb6a10b15f7c6"
    ):
        raise ValueError("G05.1 設定檔雜湊不符")
    for key, value in json.loads(previous.read_bytes()).items():
        if key != "code" and settings[key] != value:
            raise ValueError(f"G05.1 設定不符 {key}")


@torch.inference_mode()
def execute(path=None, *, stability=False):
    start = perf_counter()
    import transformers

    from .inference import MODEL, REVISION
    from .inference import SEED as MODEL_SEED

    path = path or POOL
    if path.name != "calibration.jsonl" or file_hash(path) != POOL_HASH:
        raise ValueError("G02 calibration.jsonl 名稱或 SHA-256 不符")
    rows = sample([json.loads(line) for line in path.read_bytes().splitlines()])
    if torch.cuda.device_count() != 1:
        raise ValueError("請用 CUDA_VISIBLE_DEVICES 指定一張已分配的卡")
    gpu = torch.cuda.get_device_properties(0)
    if "RTX 3090" not in gpu.name or not 23 * 2**30 <= gpu.total_memory <= 24 * 2**30:
        raise ValueError("需要 RTX 3090 24GB")
    torch.manual_seed(MODEL_SEED)
    files = {p.name: file_hash(p) for p in MODEL.iterdir() if p.is_file()}
    if (
        digest(files)
        != "be21cca8df80e80b27b11aa238d8d77192e3c0e47a096224d1292559190a4cf9"
    ):
        raise ValueError("權重或 tokenizer 檔案與 G04 不同")
    tokenizer = transformers.AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    template = digest(tokenizer.chat_template)
    if template != "ca5b86f15c19b53c24ff18228849e06ffb677b952d85171c66d9b720d924f9bb":
        raise ValueError("聊天模板與 G04 不同")
    manifest, inputs = encode(tokenizer, rows)
    settings = {
        "simulation": False,
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": REVISION,
        "tokenizer_revision": REVISION,
        "source_files": files,
        "template_sha256": template,
        "date_string": "26 Jul 2024",
        "attention": "sdpa",
        "batch_size": 1,
        "dtype": "float16",
        "quantized": False,
        "use_cache": False,
        "output_hidden_states": True,
        "model_seed": MODEL_SEED,
        "sample_seed": SAMPLE_SEED,
        "ranking_seed": SEED,
        "pool_sha256": POOL_HASH,
        "sample_sha256": digest(manifest),
        "gpu": gpu.name,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
        "code": {
            n: file_hash(Path(__file__).with_name(n))
            for n in ("calibration.py", "taq.py", "inference.py", "verification.py")
        },
    }
    if stability:
        verify_reference(manifest, settings)
        settings.pop("ranking_seed")
        settings["ranking_seeds"] = list(RANKING_SEEDS)
    run = Path("local/runs") / uuid4().hex
    run.mkdir(parents=True)
    print(run, flush=True)
    write_json(run / "sample.json", manifest)
    write_json(run / "settings.json", settings)
    timing = {"forward_s": [], "accumulate_s": 0.0, "transfer_s": 0.0}
    stream = batches(inputs, timing)
    if stability:
        reports = calibrate_many(stream, seeds=RANKING_SEEDS)
    else:
        reports = calibrate(stream, seed=SEED)
    timing["report_s"] = perf_counter() - timing.pop("report_start")
    if stability:
        import resource

        timing["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        timing["elapsed_s"] = perf_counter() - start
        if len(timing["forward_s"]) != 16:
            raise ValueError("需要 16 次 forward")
        rankings = {
            str(seed): summarize(group, manifest)["rankings"]
            for seed, group in reports.items()
        }
        for group in rankings.values():
            for scope, report in group.items():
                reference = rankings[str(SEED)][scope]
                if any(
                    report[key] != reference[key]
                    for key in ("input_sha256", "stability")
                ):
                    raise ValueError(f"{scope} 跨種子輸入或 Stability 不一致")
        result = {"simulation": False, "rankings": rankings}
    else:
        result = summarize(reports, manifest)
    result.update(
        run_id=run.name,
        settings_sha256=digest(settings),
        sample_sha256=digest(manifest),
        timing=timing,
    )
    write_json(run / "rank.json", result)
    write_atomic(
        run / "manifest.sha256",
        "".join(f"{file_hash(p)}  {p.name}\n" for p in sorted(run.glob("*.json"))),
    )
    return run / "rank.json"
