"""Optional CPU audit of both development runs against local model files."""

from safetensors import safe_open
from transformers import AutoTokenizer

from taqclaw.budget import read_json
from taqclaw.development import PILOT, ROOT, split
from taqclaw.development_report import verify_runs
from taqclaw.inference import MODEL, tensor_hash
from taqclaw.verification import digest, file_hash
from tools.check_inference import audit_outputs, audit_weights, require


def main():
    report, _, maps, _ = verify_runs()
    _, pilot, remaining = split()
    run = ROOT / "sweep"
    config = read_json(run / "settings.json")
    for name, expected in config["source_files"].items():
        require(file_hash(MODEL / name) == expected, name)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    require(digest(tokenizer.chat_template) == config["template_sha256"], "template")
    for folder, qs in ((PILOT, pilot), (run, remaining)):
        prompts = {}
        for q in qs:
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": q.prompt}],
                tokenize=True,
                add_generation_prompt=True,
                date_string=config["date_string"],
            )
            prompts[q.id] = {"ids": ids, "sha256": digest(ids), "task": q.task}
        settings = read_json(folder / "settings.json")
        evidence = read_json(folder / "summary.json")["evidence_sha256"]
        rows = audit_outputs(
            folder / "outputs.jsonl",
            prompts,
            tokenizer,
            digest(settings),
            evidence,
            development=True,
        )
        require(set(rows) == {(tag, q.id) for tag in maps for q in qs}, "coverage")
        print(len(rows), "records verified")

    # verify_runs has compared the complete tensor evidence across both runs.
    proofs = audit_weights(run, config, {k: v for k, v in maps.items() if k != "FP16"})
    for name, value in proofs.items():
        require(report["remaining"]["evidence_sha256"][name] == value, name)
    index = read_json(MODEL / "model.safetensors.index.json")["weight_map"]
    hashes = read_json(run / "FP16.json")["after"]
    require(index.keys() == hashes.keys(), "FP16 parameters")
    for shard in sorted(set(index.values())):
        with safe_open(MODEL / shard, framework="pt", device="cpu") as weights:
            for key in sorted(weights.keys()):
                require(tensor_hash(weights.get_tensor(key).half()) == hashes[key], key)
    print(len(hashes), "FP16 parameters verified")


if __name__ == "__main__":
    main()
