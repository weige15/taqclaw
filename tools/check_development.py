"""Optional CPU audit of both development runs against local model files."""

import argparse

from safetensors import safe_open
from transformers import AutoTokenizer

from taqclaw.budget import read_json
from taqclaw.development import PILOT, ROOT, split
from taqclaw.development_report import verify_runs
from taqclaw.inference import MODEL, tensor_hash
from taqclaw.verification import digest, file_hash
from tools.check_inference import audit_outputs, audit_weights, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-ranking", action="store_true", help="一併核對 G05.6")
    args = parser.parse_args()
    report, views, maps, _ = verify_runs()
    _, pilot, remaining = split()
    run = ROOT / "sweep"
    config = read_json(run / "settings.json")
    for name, expected in config["source_files"].items():
        require(file_hash(MODEL / name) == expected, name)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    require(digest(tokenizer.chat_template) == config["template_sha256"], "template")
    runs = [(PILOT, pilot, maps), (run, remaining, maps)]
    if args.task_ranking:
        from taqclaw.development import exclusive_run
        from taqclaw.task_ranking import ROOT as task_root
        from taqclaw.task_ranking import RUN, verify_math

        with exclusive_run(task_root) as lock:
            verified = verify_math(lock)
            settings = read_json(RUN / "settings.json")
            proofs = audit_weights(RUN, settings, settings["bit_maps"])
            require(
                proofs == verified["verification"]["evidence_sha256"], "Math weights"
            )
            runs.append((RUN, views["full"], settings["bit_maps"]))

    for folder, qs, expected_maps in runs:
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
        require(
            set(rows) == {(tag, q.id) for tag in expected_maps for q in qs}, "coverage"
        )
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
    try:
        main()
    except BlockingIOError:
        raise SystemExit("另一個程序正在生成或查驗紀錄，請等它完成後再執行。") from None
