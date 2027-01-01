"""Read-only CPU audit of saved G04 evidence against the original safetensors."""

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from taqclaw.inference import EOS, MODEL, inputs, tensor_hash
from taqclaw.quantization import quantize_dequantize
from taqclaw.verification import (
    check_negative,
    digest,
    file_hash,
    inventory,
    verify_layers,
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_weights(run, config, maps):
    files = json.loads((MODEL / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    hashes = {}
    with ExitStack() as stack:
        shards = {
            name: stack.enter_context(
                safe_open(MODEL / name, framework="pt", device="cpu")
            )
            for name in set(files.values())
        }
        originals = {}
        for key, name in (
            ("embedding", "model.embed_tokens.weight"),
            ("lm_head", "lm_head.weight"),
        ):
            originals[key] = tensor_hash(shards[files[name]].get_tensor(name).half())
        for variant, bits in maps.items():
            data = json.loads((run / f"{variant}.json").read_bytes())
            require(data["run_sha256"] == digest(config), "configuration mismatch")
            verify_layers(data, bits)
            for key, expected in originals.items():
                require(
                    data[key]["after"] == expected, f"{key} differs from checkpoint"
                )
            groups = 0
            for layer in data["layers"]:
                for name, sample in layer["linear"].items():
                    key = f"model.layers.{layer['index']}.{name}.weight"
                    matrix = shards[files[key]].get_slice(key)
                    require(matrix.get_shape() == sample["shape"], key)
                    row, col = sample["row"], sample["column"]
                    raw = matrix[row : row + 1, col : col + 128].half()
                    require(raw[0].tolist() == sample["original"], key)
                    expected = quantize_dequantize(raw, bits[layer["index"]])
                    require(expected[0].tolist() == sample["actual"], key)
                    groups += 1
            hashes[variant] = digest(data)
            print(
                variant, groups, "groups OK, 已攔下刻意錯配", check_negative(data, bits)
            )
    return hashes


def audit_outputs(output, prompts, tokenizer, fingerprint, evidence):
    """Check every stored row, including duplicate keys that reuse would collapse."""
    rows = {}
    vocab_size = len(tokenizer)
    for line in output.read_bytes().splitlines():
        row = json.loads(line)
        checksum = row.pop("record_sha256")
        require(checksum == digest(row), "record checksum")
        key = (row["configuration"], row["id"])
        require(key not in rows, "duplicate output")
        prompt = prompts[key[1]]
        require(row["task"] == prompt["task"], "task")
        require(row["run_sha256"] == fingerprint, "run fingerprint")
        require(row["evidence_sha256"] == evidence[key[0]], "layer evidence")
        require(row["prompt_sha256"] == prompt["sha256"], "input tokens")
        require(
            row["input_tokens"] == len(prompt["ids"]) and not row["input_truncated"],
            "input length",
        )
        require(row["status"] == "ok" and not row.get("error"), "exception")
        ids = row["generated_ids"]
        require(0 < len(ids) == row["output_tokens"] <= 512, "output length")
        require(all(type(t) is int and 0 <= t < vocab_size for t in ids), "token id")
        require(not set(EOS).intersection(ids[:-1]), "early EOS")
        require(ids[-1] in EOS or len(ids) == 512, "stop reason")
        require(row["output_truncated"] == (ids[-1] not in EOS), "truncation flag")
        text = tokenizer.decode(ids, skip_special_tokens=True)
        require(
            text == row["text"] and text.strip() and "\ufffd" not in text, "decoding"
        )
        require(0 < row["peak_allocated"] <= row["peak_reserved"], "GPU memory")
        rows[key] = row
    return rows


def audit(run):
    torch.set_num_threads(4)
    tokenizer, prompts, maps = inputs()
    config = json.loads((run / "settings.json").read_bytes())
    summary = json.loads((run / "summary.json").read_bytes())
    require(digest(config) == summary["run_sha256"], "settings")
    require(config["bit_maps"] == maps, "precision maps")
    require(
        summary["passed"]
        and summary["verified"] == 48
        and not summary["missing_or_invalid"],
        "acceptance status",
    )
    require(
        config["batch_size"] == 1 and not config["generation"]["do_sample"],
        "generation settings",
    )
    require(config["generation"]["max_new_tokens"] == 512, "token limit")
    require(
        config["template_sha256"] == digest(tokenizer.chat_template), "chat template"
    )
    for name, expected in config["source_files"].items():
        require(file_hash(MODEL / name) == expected, name)
    require(
        config["prompt_hashes"] == {k: v["sha256"] for k, v in prompts.items()},
        "prompts",
    )
    evidence = audit_weights(run, config, maps)
    require(evidence == summary["evidence_sha256"], "layer hashes")
    output = run / "outputs.jsonl"
    require(file_hash(output) == summary["outputs_sha256"], "output hash")
    rows = audit_outputs(output, prompts, tokenizer, digest(config), evidence)
    require(len(output.read_bytes().splitlines()) == 48, "record count")
    require(
        set(rows) == {(name, key) for name in maps for key in prompts},
        "missing outputs",
    )
    require(inventory(list(rows.values())) == summary["total"], "output totals")
    for name in maps:
        selected = [rows[name, key] for key in prompts]
        require(inventory(selected) == summary["configurations"][name], name)
        print(name, "tokens", [row["output_tokens"] for row in selected])
    limits = Counter(key for (_, key), row in rows.items() if row["output_truncated"])
    print(
        "Truncated questions by number of configurations:",
        dict(Counter(limits.values())),
    )
    print("48/48 unique, decodable; no generation performed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    audit(parser.parse_args().run)
