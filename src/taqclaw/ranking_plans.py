"""Resolve configuration identities against their own pinned G05.1 scope."""

from .budget import RANKING_HASH, plans, read_json
from .verification import file_hash

MATH = "Math-TAQ-8"


def scoped_plans(path, budgets, fp16, scope):
    if scope == "shared":
        return plans(path, budgets, fp16)
    if scope != "Math" or list(budgets) != [8] or fp16:
        raise ValueError("只接受 Shared 或獨立的 Math-TAQ-8")
    if file_hash(path) != RANKING_HASH:
        raise ValueError("需要 G05.1 原始排名檔")
    report = read_json(path)
    ranking = report["rankings"][scope]
    order = ranking["ranking"]
    bits = ranking["bit_map"].get("8")
    if (
        report["simulation"] is not False
        or ranking["simulation"] is not False
        or ranking["scope"] != scope
        or ranking["settings"]["seed"] != 20270103
        or sorted(order) != list(range(32))
        or order == report["g04_synthetic"]
        or bits != [8 if i in order[:8] else 4 for i in range(32)]
        or [p["bits"] for p in ranking["plans"] if p["k"] == 8] != [bits]
    ):
        raise ValueError("Math-TAQ-8 排名或精度表不符")
    return {MATH: bits}
