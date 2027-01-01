"""Shared-ranking precision plans and offline integrity checks."""

import json
from pathlib import Path

from .g04_scoring import QUESTION_HASH
from .questions import Question
from .scoring import score
from .verification import digest, file_hash, verify_layers

RANKINGS = Path("docs/g05-rankings.json")
RANKING_HASH = "3e29943a3ac5ccef09590df1f831fbd7b5803fd239323c5b70503848da788d66"
BUDGETS = (0, 8, 16, 24, 32)
G04_RUN = "8e0f10fcfd53b1726a59ff3f10b434b300181002054ec07aeaec53db126cd904"
# Canonical hashes after CPU comparison with the original safetensors.
G04_PROOFS = {
    "W4": "5bb94f4c27e78900874872928adc6fa2077f42d9aab53b51968ea36492082800",
    "W8": "51695d1a6fdece335ea8bcec2578e9e50e90a0ef5ac561d06c0088a394a0d231",
}


def read_json(path):
    return json.loads(path.read_bytes())


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def roster(path):
    questions = [Question(**row) for row in read_lines(path)]
    if not questions or any(q.split != "development" for q in questions):
        raise ValueError("只接受非空的 development 題單")
    score(questions, [])  # Validate gold labels before loading a model.
    return questions


def name_for(k):
    return {0: "W4", 32: "W8"}.get(k, f"TAQ-{k}")


def plans(path, budgets, fp16):
    if file_hash(path) != RANKING_HASH:
        raise ValueError("需要 G05.1 原始排名檔")
    report = read_json(path)
    shared = report["rankings"]["shared"]
    order = shared["ranking"]
    if (
        report["simulation"] is not False
        or shared["simulation"] is not False
        or shared["scope"] != "shared"
        or shared["settings"]["seed"] != 20270103
        or sorted(order) != list(range(32))
        or order == report["g04_synthetic"]
    ):
        raise ValueError("需要真實 Shared 排名，種子 20270103")
    if len(set(budgets)) != len(budgets) or (not budgets and not fp16):
        raise ValueError("配置不可重複或為空")
    maps = {}
    previous = set()
    for k in sorted(budgets):
        if type(k) is not int or not 0 <= k <= 32:
            raise ValueError("K 必須為 0–32")
        selected = set(order[:k])
        bits = [8 if i in selected else 4 for i in range(32)]
        if (
            bits.count(8) != k
            or not previous <= selected
            or bits != shared["bit_map"].get(str(k), bits)
            or any(p["bits"] != bits for p in shared["plans"] if p["k"] == k)
        ):
            raise ValueError(f"K={k} 逐層配置不符")
        maps[name_for(k)] = bits
        previous = selected
    if fp16:
        maps["FP16"] = [16] * 32
    return maps


def check_proof(proof, name, bits, run_hash):
    if proof["run_sha256"] != run_hash:
        raise ValueError("權重證據與設定不符")
    if name == "FP16":
        before = proof["before"]
        if (
            bits != [16] * 32
            or len(before) != 291
            or before != proof["after"]
            or any(len(value) != 64 for value in before.values())
        ):
            raise ValueError("FP16 原始參數不符")
    else:
        verify_layers(proof, bits)
    return digest(proof)


def check_record(row, question, config, run_hash, proof_hash):
    data = row.copy()
    checksum = data.pop("record_sha256")
    key = question.id
    ids = row["generated_ids"]
    eos = config["generation"]["eos_token_id"]
    truncated = row["input_tokens"] > config["max_input_tokens"]
    limit = config["generation"]["max_new_tokens"]
    if (
        digest(data) != checksum
        or row["run_sha256"] != run_hash
        or row["id"] != key
        or row["task"] != question.task
        or row["prompt_sha256"] != config["prompt_hashes"][key]
        or row["input_tokens"] != config["input_lengths"][key]
        or row["evidence_sha256"] != proof_hash
        or row["input_truncated"] is not truncated
        or row["output_tokens"] != len(ids)
        or len(ids) > limit
        or row["output_truncated"] is not (len(ids) == limit and ids[-1] not in eos)
        or row["status"] != ("input_truncated" if truncated else "ok")
        or (truncated and (ids or row["text"]))
        or (not truncated and (not ids or (len(ids) < limit and ids[-1] not in eos)))
        or any(i in eos for i in ids[:-1])
        or any(type(i) is not int or not 0 <= i < config["vocab_size"] for i in ids)
    ):
        raise ValueError(f"逐題紀錄不符 {row['configuration']} {key}")


def load_records(run, questions, config, tokenizer=None):
    """A missing pair can resume. Never silently collapse duplicates or corrupt rows."""
    fingerprint = digest(config)
    proofs = {}
    for name, bits in config["bit_maps"].items():
        path = run / f"{name}.json"
        if path.exists():
            proofs[name] = check_proof(read_json(path), name, bits, fingerprint)
    by_id = {q.id: q for q in questions}
    rows = {}
    output = run / "outputs.jsonl"
    for row in read_lines(output) if output.exists() else []:
        name, key = row["configuration"], row["id"]
        if (name, key) in rows or name not in proofs or key not in by_id:
            raise ValueError("重複、未知組合或缺少權重證據")
        check_record(row, by_id[key], config, fingerprint, proofs[name])
        if (
            tokenizer is not None
            and tokenizer.decode(row["generated_ids"], skip_special_tokens=True)
            != row["text"]
        ):
            raise ValueError("解碼不符")
        rows[name, key] = row
    return rows, proofs


def check_g04(config, old):
    if digest(old) != G04_RUN or config["questions_sha256"] != QUESTION_HASH:
        raise ValueError("非固定 G04 設定或題單")
    for key in (
        "model",
        "revision",
        "source_files",
        "source_dtype",
        "runtime_dtype",
        "attention",
        "quantization",
        "prompt_hashes",
        "template_sha256",
        "date_string",
        "seed",
        "batch_size",
        "max_input_tokens",
        "cross_request_prefix_cache",
        "generation",
    ):
        if config[key] != old[key]:
            raise ValueError(f"G04 {key} 不符")
    for key in ("torch", "transformers"):
        if config["packages"][key] != old["packages"][key]:
            raise ValueError(f"G04 {key} 不符")
