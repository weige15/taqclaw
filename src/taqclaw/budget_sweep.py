"""Single-card generation for verified precision plans."""

import argparse
import fcntl
import gc
import platform
import time
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from . import inference
from .budget import (
    BUDGETS,
    G04_PROOFS,
    G04_RUN,
    RANKING_HASH,
    RANKINGS,
    check_g04,
    check_proof,
    check_record,
    load_records,
    read_json,
    read_lines,
    roster,
)
from .budget_usage import Attempt, attempts
from .g04_scoring import OUTPUT_HASH, QUESTIONS
from .quantization import quantization_settings
from .ranking_plans import scoped_plans
from .verification import digest, file_hash, write_json


def prepare(args, questions, maps):
    if torch.cuda.device_count() != 1:
        raise ValueError("請用 CUDA_VISIBLE_DEVICES 指定一張已分配的 RTX 3090")
    gpu = torch.cuda.get_device_properties(0)
    if "RTX 3090" not in gpu.name or not 23 * 2**30 <= gpu.total_memory <= 24 * 2**30:
        raise ValueError("需要 RTX 3090 24GB")
    files = {
        p.name: file_hash(p) for p in sorted(inference.MODEL.iterdir()) if p.is_file()
    }
    if (
        digest(files)
        != "be21cca8df80e80b27b11aa238d8d77192e3c0e47a096224d1292559190a4cf9"
    ):
        raise ValueError("模型或 tokenizer 與 G04 不符")
    tokenizer = AutoTokenizer.from_pretrained(inference.MODEL, local_files_only=True)
    template = digest(tokenizer.chat_template)
    if template != "ca5b86f15c19b53c24ff18228849e06ffb677b952d85171c66d9b720d924f9bb":
        raise ValueError("聊天模板與 G04 不符")
    date = "26 Jul 2024"
    prompts = {}
    for q in questions:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": q.prompt}],
            tokenize=True,
            add_generation_prompt=True,
            date_string=date,
        )
        prompts[q.id] = {"ids": ids, "task": q.task, "sha256": digest(ids)}
    generation = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=512,
        use_cache=True,
        bos_token_id=128000,
        eos_token_id=inference.EOS,
        pad_token_id=128001,
    )
    if (
        digest(generation.to_dict())
        != "f560f33132f40b5c6a6083ba0197e4a33ec97c3693dc702436205bf5a8570cd6"
    ):
        raise ValueError("生成設定與 G04 不符，請使用 Transformers 4.57.3")
    config = {
        "model": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": inference.REVISION,
        "tokenizer_revision": inference.REVISION,
        "source_files": files,
        "source_dtype": "bfloat16",
        "runtime_dtype": "float16",
        "attention": "sdpa",
        "gpu": {
            "name": gpu.name,
            "uuid": str(gpu.uuid),
            "memory": gpu.total_memory,
            "cuda": torch.version.cuda,
        },
        "python": platform.python_version(),
        "torch_build": torch.__version__,
        "packages": {
            "torch": torch.__version__.split("+")[0],
            "transformers": transformers.__version__,
        },
        "code": {
            name: file_hash(Path(__file__).with_name(name))
            for name in (
                "budget_sweep.py",
                "budget.py",
                "inference.py",
                "verification.py",
                "quantization.py",
            )
        },
        "questions_sha256": file_hash(args.questions),
        "ranking_sha256": RANKING_HASH,
        "ranking_seed": 20270103,
        "scope": args.scope,
        "simulation": False,
        "quantization": quantization_settings(),
        "bit_maps": maps,
        "prompt_hashes": {k: v["sha256"] for k, v in prompts.items()},
        "input_lengths": {k: len(v["ids"]) for k, v in prompts.items()},
        "vocab_size": len(tokenizer),
        "template_sha256": template,
        "date_string": date,
        "seed": inference.SEED,
        "batch_size": 1,
        "max_input_tokens": 1024,
        "cross_request_prefix_cache": False,
        "generation": generation.to_dict(),
    }
    return config, tokenizer, prompts, generation


def import_endpoints(source, run, config, questions, rows):
    """Only import whole verified endpoints, before any new inference."""
    old = read_json(source / "settings.json")
    check_g04(config, old)
    output = source / "outputs.jsonl"
    if file_hash(output) != OUTPUT_HASH:
        raise ValueError("G04 輸出摘要不符")
    events = source / "attempts.jsonl"
    if (
        file_hash(events)
        != "effbbbdbaa2fbbfde27c1b62993b7385c8fa94bbf9f849afd15d3e50a1af783d"
    ):
        raise ValueError("G04 計時摘要不符")
    # G04 valid_output calls len(tokenizer) for every token. Use the cached
    # vocabulary size here, then re-decode the checkpoint via load_records.
    prompts = {q.id: q for q in questions}
    verified = {}
    for row in read_lines(output):
        name, key = row["configuration"], row["id"]
        if name not in G04_PROOFS or name not in config["bit_maps"]:
            continue
        check_record(row, prompts[key], config, G04_RUN, G04_PROOFS[name])
        if (name, key) in verified:
            raise ValueError("G04 重複紀錄")
        verified[name, key] = row
    fingerprint = digest(config)
    for name, expected in G04_PROOFS.items():
        if name not in config["bit_maps"] or all(
            (name, key) in rows for key in prompts
        ):
            continue
        if any(
            tag == name and "source_run_sha256" not in row
            for (tag, _), row in rows.items()
        ):
            continue
        bits = config["bit_maps"][name]
        proof = read_json(source / f"{name}.json")
        if (
            bits != old["bit_maps"][name]
            or check_proof(proof, name, bits, G04_RUN) != expected
            or any((name, key) not in verified for key in prompts)
        ):
            raise ValueError(f"G04 {name} 逐層或逐題證據不符")
        proof.update(
            run_sha256=fingerprint,
            source_sha256=expected,
            source_attempts=[
                e for e in read_lines(events) if e["configuration"] == name
            ],
        )
        write_json(run / f"{name}.json", proof)
        proof_hash = digest(proof)
        for key in prompts:
            row = verified[name, key].copy()
            row.update(
                run_sha256=fingerprint,
                evidence_sha256=proof_hash,
                source_record_sha256=row.pop("record_sha256"),
                source_run_sha256=G04_RUN,
            )
            row["record_sha256"] = digest(row)
            rows[name, key] = row
        print(f"{name} reused {len(prompts)}", flush=True)
    inference.checkpoint(run / "outputs.jsonl", rows)


def load_fp16(fingerprint):
    model, loading = AutoModelForCausalLM.from_pretrained(
        inference.MODEL,
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(str(loading))
    model.eval()

    def hashes(device):
        result = {}
        for name, weight in model.named_parameters():
            if weight.dtype != torch.float16 or weight.device.type != device:
                raise ValueError(f"{name} 位置或精度不符")
            result[name] = inference.tensor_hash(weight)
        return result

    before = hashes("cpu")
    model.to("cuda")
    return model, {"run_sha256": fingerprint, "before": before, "after": hashes("cuda")}


def generate(
    run,
    name,
    bits,
    missing,
    rows,
    proofs,
    config,
    tokenizer,
    prompts,
    generation,
    deadline,
):
    fingerprint = digest(config)
    log = Attempt(run, name, len(missing))
    attempt = log.event

    def checkpoint_usage(**details):
        log.save(
            torch.cuda.max_memory_allocated(),
            torch.cuda.max_memory_reserved(),
            **details,
        )

    torch.cuda.reset_peak_memory_stats()
    model = None
    try:
        if name == "FP16":
            model, proof = load_fp16(fingerprint)
        else:
            model, proof = inference.load_checked_model(bits, fingerprint)
        proof_hash = check_proof(proof, name, bits, fingerprint)
        if name in proofs and proofs[name] != proof_hash:
            raise ValueError("續跑權重證據不一致")
        write_json(run / f"{name}.json", proof)
        checkpoint_usage(load_s=time.monotonic() - log.start)
        for key in missing:
            if time.monotonic() >= deadline - 45:
                raise SystemExit("接近卡時上限，已保留檢查點")
            prompt = prompts[key]
            length = len(prompt["ids"])
            truncated = length > config["max_input_tokens"]
            begin = time.monotonic()
            if truncated:
                result = {
                    "text": "",
                    "generated_ids": [],
                    "output_tokens": 0,
                    "output_truncated": False,
                    "status": "input_truncated",
                }
            else:
                result = inference.generate_one(model, prompt, tokenizer, generation)
                if not result["text"].strip():
                    result["status"] = "ok"  # A valid empty completion scores missing.
                elif result["status"] != "ok":
                    raise ValueError(f"解碼失敗 {key}")
            row = dict(
                result,
                id=key,
                configuration=name,
                task=prompt["task"],
                run_sha256=fingerprint,
                evidence_sha256=proof_hash,
                prompt_sha256=prompt["sha256"],
                input_tokens=length,
                input_truncated=truncated,
                seconds=time.monotonic() - begin,
                peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved(),
            )
            row["record_sha256"] = digest(row)
            rows[name, key] = row
            checkpoint_usage()
            inference.checkpoint(run / "outputs.jsonl", rows)
            print(
                f"{len(rows)}/{len(prompts) * len(config['bit_maps'])} {name} {prompt['task']} {row['output_tokens']} tokens",
                flush=True,
            )
    except BaseException as exc:
        attempt["error"] = repr(exc)
        raise
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        checkpoint_usage(
            timing_complete=True, remaining_allocated=torch.cuda.memory_allocated()
        )
        print(attempt, flush=True)
    # G04 measured 8.125 MiB of persistent CUDA state after unloading.
    if attempt["remaining_allocated"] > 16 * 2**20:
        raise RuntimeError("模型未完全釋放，請於新程序續跑")


@torch.inference_mode()
def execute(args):
    maps = scoped_plans(args.ranking, args.k, args.fp16, args.scope)
    questions = roster(args.questions)
    torch.set_num_threads(6)
    torch.manual_seed(inference.SEED)
    run = args.run
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = run / "settings.json"
        if not path.exists() and any(p.name != ".lock" for p in run.iterdir()):
            raise ValueError("需要空目錄或相同設定的 run")
        print("Checking G04 model, tokenizer and generation", flush=True)
        config, tokenizer, prompts, generation = prepare(args, questions, maps)
        if args.scope == "Math":
            from .task_ranking import PLAN_HASH, check_math_settings

            config["protocol_sha256"] = PLAN_HASH
            config["code"]["ranking_plans.py"] = file_hash(
                Path(__file__).with_name("ranking_plans.py")
            )
            check_math_settings(config)
        if args.verify_pilot:
            from .development import verify_pilot

            verify_pilot(args.verify_pilot, config, tokenizer, questions)
        if path.exists() and read_json(path) != config:
            raise ValueError("run 設定不符，請使用新目錄")
        if not path.exists():
            write_json(path, config)
        rows, proofs = load_records(run, questions, config, tokenizer)
        if args.reuse_g04 and len(rows) != len(questions) * len(maps):
            import_endpoints(args.reuse_g04, run, config, questions, rows)
            rows, proofs = load_records(run, questions, config, tokenizer)
        for name, bits in maps.items():
            missing = [key for key in prompts if (name, key) not in rows]
            if missing:
                if time.monotonic() >= args.deadline - 180:
                    raise SystemExit("剩餘卡時不足以載入下一套")
                print(f"{name} loading for {len(missing)}", flush=True)
                generate(
                    run,
                    name,
                    bits,
                    missing,
                    rows,
                    proofs,
                    config,
                    tokenizer,
                    prompts,
                    generation,
                    args.deadline,
                )
        rows, proofs = load_records(run, questions, config, tokenizer)
        if len(rows) != len(questions) * len(maps):
            raise ValueError("組合不完整")

        write_json(
            run / "summary.json",
            {
                "run_sha256": digest(config),
                "verified": len(rows),
                "reused_g04": sum("source_run_sha256" in r for r in rows.values()),
                "evidence_sha256": proofs,
                "outputs_sha256": file_hash(run / "outputs.jsonl"),
                "attempts": attempts(run),
            },
        )
        print("Verified", len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--questions", type=Path, default=QUESTIONS)
    parser.add_argument("--ranking", type=Path, default=RANKINGS)
    parser.set_defaults(scope="shared")
    parser.add_argument("--k", type=int, nargs="*", default=BUDGETS)
    parser.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--reuse-g04", type=Path, help="核對後只沿用 W4、W8")
    parser.add_argument("--verify-pilot", type=Path, help="核對 G05.3 與新增題單")
    parser.add_argument(
        "--deadline", type=float, default=float("inf"), help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    try:
        execute(args)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
