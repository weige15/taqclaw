"""Single-card offline check for the fixed 16 prompts and three precision maps."""

import argparse
import fcntl
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import time
import traceback
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .quantization import quantization_settings, quantize_dequantize
from .verification import (
    PROJECTIONS,
    check_negative,
    digest,
    file_hash,
    inventory,
    valid_output,
    verify_layers,
    write_atomic,
    write_json,
)

QUESTIONS = Path("local/runs/1f4d0c2e8d504c2e805731ac4916b852/g04.jsonl")
PLAN = Path("local/runs/aed5f1960c5741e08d3ae3c881a04a24/g04.json")
REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
MODEL = (
    Path.home()
    / ".cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots"
    / REVISION
)
EOS = [128001, 128008, 128009]
SEED = 20270104


def inputs():
    if (
        file_hash(QUESTIONS)
        != "3f39652004c02e8fb052fef1fe597aef32644c23d488be40d3e267b588da3183"
    ):
        raise ValueError("G02 題單不符")
    if (
        file_hash(PLAN)
        != "fcfb0e70d2f24f492467614f4e86a3b3c506531eead435a5bfd60d07e061e295"
    ):
        raise ValueError("G03 測試配置不符")
    plan = json.loads(PLAN.read_bytes())
    if (
        plan.pop("config_sha256") != digest(plan)
        or plan["quantization"] != quantization_settings()
    ):
        raise ValueError("量化規則不符")
    questions = [json.loads(line) for line in QUESTIONS.read_bytes().splitlines()]
    if len({q["id"] for q in questions}) != 16 or Counter(
        q["task"] for q in questions
    ) != {"Math": 8, "Logic": 8}:
        raise ValueError("開發題清單不完整")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    prompts = {}
    for q in questions:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": q["prompt"]}],
            tokenize=True,
            add_generation_prompt=True,
            date_string="26 Jul 2024",
        )
        if not 0 < len(ids) <= 1024:
            raise ValueError(f"輸入長度超限 {q['id']}")
        prompts[q["id"]] = {"task": q["task"], "ids": ids, "sha256": digest(ids)}
    maps = {"W4": [4] * 32, "W8": [8] * 32, "Mixed-16": plan["bit_map"]}
    return tokenizer, prompts, maps


def settings(tokenizer, prompts, maps, generation):
    if torch.cuda.device_count() != 1:
        raise ValueError("請用 CUDA_VISIBLE_DEVICES 指定一張已分配的卡")
    gpu = torch.cuda.get_device_properties(0)
    if "RTX 3090" not in gpu.name or not 23 * 2**30 <= gpu.total_memory <= 24 * 2**30:
        raise ValueError("需要 RTX 3090 24GB")
    print("Checking original model and tokenizer files", flush=True)
    return {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": REVISION,
        "source_files": {
            p.name: file_hash(p) for p in sorted(MODEL.iterdir()) if p.is_file()
        },
        "source_dtype": "bfloat16",
        "runtime_dtype": "float16",
        "attention": "sdpa",
        "gpu": {
            "name": gpu.name,
            "memory": gpu.total_memory,
            "uuid": str(gpu.uuid),
            "driver": subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=driver_version",
                    "--format=csv,noheader",
                    "-i",
                    os.environ["CUDA_VISIBLE_DEVICES"],
                ],
                text=True,
            ).strip(),
            "cuda": torch.version.cuda,
        },
        "python": platform.python_version(),
        "packages": {d.name: d.version for d in importlib.metadata.distributions()},
        "code": {
            name: file_hash(Path(__file__).with_name(name))
            for name in ("inference.py", "verification.py", "quantization.py")
        },
        "questions_sha256": file_hash(QUESTIONS),
        "plan_sha256": file_hash(PLAN),
        "quantization": quantization_settings(),
        "bit_maps": maps,
        "prompt_hashes": {key: p["sha256"] for key, p in prompts.items()},
        "template_sha256": digest(tokenizer.chat_template),
        "date_string": "26 Jul 2024",
        "seed": SEED,
        "batch_size": 1,
        "max_input_tokens": 1024,
        "cross_request_prefix_cache": False,
        "generation": generation.to_dict(),
    }


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy()).hexdigest()


def reference_group(group, bits):
    """Independent one-group FP32 calculation using the original FP16 values."""
    x = group.float()
    minimum = x.min()
    span = x.max() - minimum
    scale = (span if span >= 1e-8 else torch.ones_like(span)) / (2**bits - 1)
    zero = -minimum / (scale + 1e-12)
    q = torch.round(x / (scale + 1e-12) + zero).clamp(0, 2**bits - 1).byte()
    return ((q.float() - zero) * scale).half().tolist()


def load_checked_model(bits, fingerprint):
    model, loading = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(str(loading))
    model.eval()
    untouched = {
        "embedding": model.get_input_embeddings(),
        "lm_head": model.get_output_embeddings(),
    }
    evidence = {"run_sha256": fingerprint, "layers": []}
    for name, module in untouched.items():
        evidence[name] = {"before": tensor_hash(module.weight)}
    for i, (block, b) in enumerate(zip(model.model.layers, bits, strict=True)):
        projections = {
            n: m for n, m in block.named_modules() if isinstance(m, torch.nn.Linear)
        }
        if set(projections) != PROJECTIONS:
            raise ValueError(f"第 {i} 層結構不符")
        layer = {"index": i, "bits": b, "linear": {}}
        for j, (name, module) in enumerate(sorted(projections.items())):
            weight = module.weight
            row = (127 * i + 29 * j) % weight.shape[0]
            col = ((11 * i + j) % (weight.shape[1] // 128)) * 128
            group = weight[row, col : col + 128].clone()
            layer["linear"][name] = {
                "bits": b,
                "shape": list(weight.shape),
                "row": row,
                "column": col,
                "original": group.tolist(),
                "expected": reference_group(group, b),
            }
            weight.copy_(quantize_dequantize(weight, b))
        evidence["layers"].append(layer)
    model.to("cuda")
    for name, module in untouched.items():
        evidence[name]["after"] = tensor_hash(module.weight)
    for layer in evidence["layers"]:
        block = model.model.layers[layer["index"]]
        for name, sample in layer["linear"].items():
            weight = block.get_submodule(name).weight
            if weight.dtype != torch.float16 or not weight.is_cuda:
                raise ValueError("線性層未使用 GPU FP16")
            col = sample["column"]
            sample["actual"] = weight[sample["row"], col : col + 128].tolist()
    verify_layers(evidence, bits)
    return model, evidence


def generate_one(model, prompt, tokenizer, generation):
    ids = torch.tensor([prompt["ids"]], device="cuda")
    result = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=generation
    )
    tokens = result[0, ids.shape[1] :].tolist()
    text = tokenizer.decode(tokens, skip_special_tokens=True)
    return {
        "text": text,
        "generated_ids": tokens,
        "output_tokens": len(tokens),
        "output_truncated": len(tokens) == 512 and tokens[-1] not in EOS,
        "status": "ok" if text.strip() and "\ufffd" not in text else "decode_error",
    }


def saved_evidence(path, bits, fingerprint):
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_bytes())
        if data["run_sha256"] == fingerprint:
            verify_layers(data, bits)
            return digest(data)
    except (KeyError, TypeError, ValueError):
        pass
    return None


def read_verified(path, prompts, tokenizer, fingerprint, evidence):
    rows = {}
    if not path.exists():
        return rows
    for line in path.read_bytes().splitlines():
        try:
            row = json.loads(line)
            name, key = row["configuration"], row["id"]
            prompt = prompts[key]
            checksum = row.pop("record_sha256")
            if (
                checksum != digest(row)
                or row["task"] != prompt["task"]
                or row["input_tokens"] != len(prompt["ids"])
            ):
                continue
            if valid_output(
                row, fingerprint, evidence[name], prompt["sha256"], tokenizer, EOS
            ):
                row["record_sha256"] = checksum
                rows.setdefault((name, key), row)
        except (KeyError, TypeError, ValueError, IndexError, OverflowError):
            continue
    return rows


def checkpoint(path, rows):
    write_atomic(
        path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values())
    )


@torch.inference_mode()
def execute():
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    tokenizer, prompts, maps = inputs()
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=512,
        use_cache=True,
        bos_token_id=128000,
        eos_token_id=EOS,
        pad_token_id=128001,
    )
    config = settings(tokenizer, prompts, maps, generation)
    fingerprint = digest(config)
    run = Path("runs") / fingerprint[:24]
    run.mkdir(parents=True, exist_ok=True)
    print(run, flush=True)
    lock = (run / ".lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    write_json(run / "settings.json", config)
    output = run / "outputs.jsonl"
    evidence = {
        name: saved_evidence(run / f"{name}.json", bits, fingerprint)
        for name, bits in maps.items()
    }
    rows = read_verified(output, prompts, tokenizer, fingerprint, evidence)
    reused = len(rows)
    events = run / "attempts.jsonl"
    for name, bits in maps.items():
        missing = [key for key in prompts if (name, key) not in rows]
        if not missing:
            continue
        print(f"{name}: loading for {len(missing)} prompts", flush=True)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model = None
        attempt = {
            "configuration": name,
            "started_unix": time.time(),
            "missing": len(missing),
        }
        try:
            model, proof = load_checked_model(bits, fingerprint)
            if evidence[name] and evidence[name] != digest(proof):
                raise ValueError("同設定重載權重的逐層證據不一致")
            write_json(run / f"{name}.json", proof)
            evidence[name] = digest(proof)
            for key in missing:
                prompt = prompts[key]
                row = {
                    "id": key,
                    "configuration": name,
                    "task": prompt["task"],
                    "run_sha256": fingerprint,
                    "evidence_sha256": evidence[name],
                    "prompt_sha256": prompt["sha256"],
                    "input_tokens": len(prompt["ids"]),
                    "input_truncated": False,
                }
                begin = time.monotonic()
                try:
                    row.update(generate_one(model, prompt, tokenizer, generation))
                except Exception as error:  # noqa: BLE001 - checkpoint and stop on any backend failure.
                    row.update(
                        status="exception",
                        error=repr(error),
                        text="",
                        generated_ids=[],
                        output_tokens=0,
                        output_truncated=False,
                    )
                row.update(
                    seconds=time.monotonic() - begin,
                    peak_allocated=torch.cuda.max_memory_allocated(),
                    peak_reserved=torch.cuda.max_memory_reserved(),
                )
                row["record_sha256"] = digest(row)
                rows[name, key] = row
                checkpoint(output, rows)
                print(
                    f"{len(rows)}/48 {name} {prompt['task']} {row['status']} {row['output_tokens']} tokens",
                    flush=True,
                )
                if row["status"] == "exception":
                    raise RuntimeError(row["error"])
        except Exception as error:  # noqa: BLE001 - checkpoint and stop on any backend failure.
            attempt["error"] = repr(error)
            traceback.print_exc()
            print(attempt["error"], flush=True)
        finally:
            del model
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            attempt.update(
                seconds=time.monotonic() - start,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
                remaining_allocated=torch.cuda.memory_allocated(),
            )
            with events.open("a") as log:
                log.write(json.dumps(attempt) + "\n")
            print(attempt, flush=True)
        if "error" in attempt or attempt["remaining_allocated"]:
            break

    checkpoint(output, rows)
    verified = read_verified(output, prompts, tokenizer, fingerprint, evidence)
    attempts = (
        [json.loads(line) for line in events.read_bytes().splitlines()]
        if events.exists()
        else []
    )
    missing = [
        [name, key] for name in maps for key in prompts if (name, key) not in verified
    ]
    negative = {}
    for name, bits in maps.items():
        path = run / f"{name}.json"
        if evidence[name] and saved_evidence(path, bits, fingerprint) == evidence[name]:
            negative[name] = check_negative(json.loads(path.read_bytes()), bits)
    passed = not missing and len(negative) == 3 and len(rows) == 48
    summary = {
        "run_id": run.name,
        "run_sha256": fingerprint,
        "outputs_sha256": file_hash(output),
        "passed": passed,
        "reused": reused,
        "verified": len(verified),
        "missing_or_invalid": missing,
        "total": inventory(list(rows.values())),
        "configurations": {
            name: inventory([r for (tag, _), r in rows.items() if tag == name])
            for name in maps
        },
        "evidence_sha256": evidence,
        "wrong_bit_detected": negative,
        "attempts": attempts,
        "card_hours": sum(a["seconds"] for a in attempts) / 3600,
    }
    write_json(run / "summary.json", summary)
    print("Verified", len(verified), "/48", flush=True)
    return passed


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    raise SystemExit(0 if execute() else 1)
