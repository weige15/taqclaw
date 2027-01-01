"""Preview the budget for one synthetic request of each task."""

import hashlib
import tomllib
from collections import Counter
from pathlib import Path
from statistics import mean
from uuid import uuid4

SYNTHETIC_REQUESTS = ("Math", "Logic")
DEFAULT_CONFIG = Path(__file__).with_name("experiment.toml")


def preview(config: Path | None = None) -> dict:
    raw = (config or DEFAULT_CONFIG).read_bytes()
    settings = tomllib.loads(raw.decode("utf-8"))
    try:
        blocks = settings["model"]["blocks"]
        main_k = settings["budget"]["main_k"]
        pairs = settings["budget"]["candidate_pairs"]
    except (KeyError, TypeError) as error:
        raise ValueError("需要 model.blocks、budget.main_k 和 budget.candidate_pairs") from error

    if type(blocks) is not int or blocks <= 0:
        raise ValueError("model.blocks 必須是正整數")
    if type(main_k) is not int or not 0 <= main_k <= blocks:
        raise ValueError(f"main_k 必須是 0 到 {blocks} 的整數")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("candidate_pairs 至少需要一組 [Math, Logic]")

    rows = []
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2 or any(
            type(k) is not int or not 0 <= k <= blocks for k in pair
        ):
            raise ValueError(f"每組需要兩個 0 到 {blocks} 的整數")
        by_task = {"Math": pair[0], "Logic": pair[1]}
        mean_k = mean(by_task[task] for task in SYNTHETIC_REQUESTS)
        if mean_k != main_k:
            raise ValueError(f"{pair} 的等權平均 K 必須等於 main_k ({main_k})")
        rows.append({**by_task, "mean_k": mean_k})

    return {
        "simulation": True,
        "notice": "模擬結果，僅用合成請求計算預算，未載入權重，未執行模型推論。",
        "run_id": uuid4().hex,
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "synthetic_requests": Counter(SYNTHETIC_REQUESTS),
        "blocks": blocks,
        "main_k": main_k,
        "candidate_w8_blocks": rows,
    }
