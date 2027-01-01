"""Evidence checks for the single-card inference run. No model imports."""

import hashlib
import json
from collections import Counter
from pathlib import Path

PROJECTIONS = {
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
}


def digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def file_hash(path: Path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_atomic(path, text):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def write_json(path, value):
    write_atomic(
        path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def verify_layers(evidence, expected):
    if len(expected) != 32 or len(evidence["layers"]) != 32:
        raise ValueError("需要 32 層證據")
    for name in ("embedding", "lm_head"):
        item = evidence[name]
        if not item["before"] or item["before"] != item["after"]:
            raise ValueError(f"{name} 權重改變")
    for index, (layer, bits) in enumerate(zip(evidence["layers"], expected)):
        if layer["index"] != index or layer["bits"] != bits:
            raise ValueError(f"第 {index} 層位元數或順序不符")
        if set(layer["linear"]) != PROJECTIONS:
            raise ValueError(f"第 {index} 層線性層清單不符")
        for name, sample in layer["linear"].items():
            if (
                sample["bits"] != bits
                or sample["expected"] != sample["actual"]
                or len(sample["actual"]) != 128
                or len(sample["original"]) != 128
                or sample["actual"] == sample["original"]
            ):
                raise ValueError(f"第 {index} 層 {name} 還原值或位元數不符")


def check_negative(evidence, expected):
    wrong = expected.copy()
    wrong[17] = 12 - wrong[17]
    try:
        verify_layers(evidence, wrong)
    except ValueError as error:
        if "第 17 層位元數" in str(error):
            return str(error)
        raise
    raise ValueError("未檢出第 17 層錯誤")


def valid_output(row, fingerprint, evidence_hash, prompt_hash, tokenizer, eos):
    if row.get("status") != "ok" or not evidence_hash:
        return False
    ids = row["generated_ids"]
    text = row["text"]
    return (
        row["run_sha256"] == fingerprint
        and row["evidence_sha256"] == evidence_hash
        and row["prompt_sha256"] == prompt_hash
        and 0 < row["input_tokens"] <= 1024
        and not row["input_truncated"]
        and 0 < len(ids) == row["output_tokens"] <= 512
        and all(type(i) is int and 0 <= i < len(tokenizer) for i in ids)
        and (len(ids) == 512 or ids[-1] in eos)
        and row["output_truncated"] == (len(ids) == 512 and ids[-1] not in eos)
        and row["peak_allocated"] > 0
        and row["peak_reserved"] >= row["peak_allocated"]
        and bool(text.strip())
        and "\ufffd" not in text
        and tokenizer.decode(ids, skip_special_tokens=True) == text
    )


def inventory(rows):
    return {
        "records": len(rows),
        "tasks": dict(Counter(r["task"] for r in rows)),
        "status": dict(Counter(r["status"] for r in rows)),
        "empty": sum(not r["text"].strip() for r in rows),
        "input_truncated": sum(r["input_truncated"] for r in rows),
        "output_truncated": sum(r["output_truncated"] for r in rows),
        "at_limit": sum(r["output_tokens"] == 512 for r in rows),
        "generated_tokens": sum(r["output_tokens"] for r in rows),
        "peak_allocated": max((r["peak_allocated"] for r in rows), default=0),
        "peak_reserved": max((r["peak_reserved"] for r in rows), default=0),
    }
