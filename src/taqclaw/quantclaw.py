"""CPU-only adapter. Keep evaluation data and precision decisions outside this module."""

import math
import subprocess
from pathlib import Path

from .verification import file_hash

UPSTREAM = Path("third_party/QuantClaw-plugin")
CONFIG = Path("configs/quantclaw.json")
MODEL = Path("local/bge")
LABELS = ("math", "boolean", "web_of_lies", "logical_deduction")
VERSION = {
    "commit": "81f9f5770cd416dbb30f6092846f7ca47f2d581b",
    "router_sha256": "95f1ed8269b5b7bced06a69ec368bc4e589ef0a95dd17dd64914a4014359135d",
    "config_sha256": "f3a462fcd1f75a0196c48246f033cbfb73d346418d6ef934e23487b41e1cf8b6",
    "model": "BAAI/bge-m3",
    "revision": "5617a9f61b028005a4858fdac845db406aefb181",
    "device": "cpu",
}


def verify_install():
    head = subprocess.check_output(
        ["git", "-C", UPSTREAM, "rev-parse", "HEAD"], text=True
    )
    if (
        head.strip() != VERSION["commit"]
        or file_hash(UPSTREAM / "router/embedding_task_router.py")
        != VERSION["router_sha256"]
        or file_hash(CONFIG) != VERSION["config_sha256"]
    ):
        raise ValueError("QuantClaw 或設定版本不符")
    subprocess.run(
        ["sha256sum", "--check", "--quiet", "../../configs/bge-m3.sha256"],
        cwd=MODEL,
        check=True,
    )


class Router:
    def __init__(self, index):
        import sys

        sys.path.insert(0, str(UPSTREAM.resolve()))
        try:
            from router import embedding_task_router as official
        finally:
            sys.path.pop(0)
        if (
            Path(official.__file__).resolve()
            != (UPSTREAM / "router/embedding_task_router.py").resolve()
        ):
            raise ImportError("QuantClaw import path mismatch")
        self.engine = official.EmbeddingTaskRouter(
            model_name=str(MODEL), config_path=CONFIG, output_dir=index, device="cpu"
        )
        self.engine.build_index()
        self.engine.load_index()

    def predict(self, prompt: str) -> dict:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string")
        try:
            result = self.engine.predict(prompt, top_k=len(LABELS))
            label = result["predicted_task_type_id"]
            confidence = result["confidence"]
            ranked = result["top_k"]
            if (
                len(ranked) != len(LABELS)
                or {r["task_id"] for r in ranked} != set(LABELS)
                or ranked[0]["task_id"] != label
                or ranked[0]["score"] != confidence
                or not all(math.isfinite(r["score"]) for r in ranked)
            ):
                raise ValueError("invalid prediction")
            # The upstream response also echoes the prompt. Never persist it.
            return {
                "predicted_task_type_id": label,
                "confidence": confidence,
                "top_k": ranked,
            }
        except Exception as error:  # noqa: BLE001 - per-request failure is a measured outcome
            return {
                "predicted_task_type_id": None,
                "confidence": None,
                "top_k": [],
                "failure": type(error).__name__,
            }
