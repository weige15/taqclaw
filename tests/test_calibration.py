import json
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from taqclaw import calibration as c


def questions():
    return [
        {
            "id": str(i),
            "source": str(i),
            "split": "calibration",
            "task": task,
            "method": "test",
            "prompt": f"Question {i}",
            "gold": "private",
        }
        for i, task in enumerate(["Math", "Logic"] * 8)
    ]


def test_selection():
    rows = questions()
    extra = dict(rows[0], id="extra", prompt="extra")
    pool = [*rows, extra]
    selected = c.sample(pool)
    assert selected == c.sample(pool[::-1])
    assert len({q["source"] for q in selected}) == 16
    assert [q["task"] for q in selected].count("Math") == 8


@pytest.mark.parametrize(
    "patch",
    [
        {"split": "development"},
        {"split": "validation"},
        {"task": "other"},
        {"id": "1"},
        {"source": "1"},
        {"prompt": " QUESTION  1 "},
        {"prompt": "  "},
    ],
)
def test_bad_pool(patch):
    rows = questions()
    rows[0].update(patch)
    with pytest.raises(ValueError):
        c.sample(rows)


class Tokenizer:
    def __init__(self, n=3, mask=None):
        self.ids = torch.arange(n).reshape(1, n)
        self.mask = torch.ones_like(self.ids) if mask is None else mask

    def apply_chat_template(self, messages, **kwargs):
        assert messages == [{"role": "user", "content": messages[0]["content"]}]
        assert messages[0]["content"].startswith("Question ")
        assert (
            kwargs["date_string"] == "26 Jul 2024" and kwargs["add_generation_prompt"]
        )
        return {"input_ids": self.ids, "attention_mask": self.mask}


@pytest.mark.parametrize(
    "tokenizer",
    [
        Tokenizer(0),
        Tokenizer(1025),
        Tokenizer(mask=torch.zeros(1, 3)),
        Tokenizer(mask=torch.ones(3)),
        Tokenizer(mask=torch.tensor([[1, 0, 1]])),
    ],
)
def test_bad_input(tokenizer):
    with pytest.raises(ValueError):
        c.encode(tokenizer, questions())


class Model:
    config = SimpleNamespace(hidden_size=2)
    calls = 0
    layers = 32

    def __call__(
        self,
        *,
        input_ids,
        attention_mask,
        output_hidden_states,
        use_cache,
        logits_to_keep,
    ):
        assert output_hidden_states and not use_cache and logits_to_keep == 1
        assert torch.equal(attention_mask, torch.ones_like(input_ids))
        self.calls += 1
        embedding = torch.full((1, 3, 2), float("nan"), dtype=torch.float16)
        return SimpleNamespace(
            hidden_states=(
                embedding,
                *(torch.full_like(embedding, i) for i in range(self.layers)),
            )
        )


def test_stream():
    manifest, inputs = c.encode(Tokenizer(), c.sample(questions()))
    assert not any({"prompt", "gold", "ids"} & q.keys() for q in manifest)
    model = Model()
    timing = {"forward_s": [], "transfer_s": 0}
    reports = c.calibrate(c.forward(model, *item, "cpu", timing) for item in inputs)
    assert model.calls == len(timing["forward_s"]) == 16
    result = c.summarize(reports, manifest)
    assert len(result["comparisons"]) == 6
    for name, r in result["rankings"].items():
        assert r["valid_tokens"] == (48 if name == "shared" else 24)
        assert r["ranking"] == list(range(32))
        for k in (8, 16, 24):
            assert r["bit_map"][str(k)] == [8] * k + [4] * (32 - k)
    reports["Math"]["combined"][0] = float("nan")
    with pytest.raises(ValueError):
        c.summarize(reports, manifest)


def test_missing_layer():
    model = Model()
    model.layers = 31
    with pytest.raises(ValueError, match="32"):
        c.forward(
            model, "Math", torch.ones(1, 3), torch.ones(1, 3), "cpu", {"forward_s": []}
        )


def test_compare():
    order = list(range(32))
    assert c.compare(order, order)["spearman"] == 1
    diff = c.compare(order, order[::-1])
    assert diff["spearman"] == -1
    assert diff["16"]["overlap"] == 0
    assert diff["8"]["left_only"] == list(range(8))
    assert diff["24"]["jaccard"] == 0.5
    with pytest.raises(ValueError):
        c.compare(order, [0] * 32)


def test_saved_rankings():
    """Audit the published pilot without model weights or private inputs."""
    path = Path(__file__).resolve().parents[1] / "docs/g05-rankings.json"
    result = json.loads(path.read_bytes())
    assert result["simulation"] is False
    assert result["g04_synthetic"] == c.G04
    assert len(result["timing"]["forward_s"]) == 16
    reports = result["rankings"]
    assert set(reports) == {"shared", "Math", "Logic"}
    for scope, report in reports.items():
        assert report["simulation"] is False
        assert report["scope"] == scope
        assert report["layer_index"] == sorted(report["ranking"]) == list(range(32))
        assert report["valid_tokens"] > 0
        original = {
            key: report[key]
            for key in (
                "scope",
                "settings",
                "input_sha256",
                "valid_tokens",
                "info",
                "stability",
                "combined",
                "ranking",
            )
        }
        assert c.digest(original) == report["config_sha256"]
        assert report["ranking"] == sorted(
            range(32), key=lambda i: -report["combined"][i]
        )
        for k in (8, 16, 24):
            bits = report["bit_map"][str(k)]
            assert len(bits) == 32 and bits.count(4) == 32 - k and bits.count(8) == k
            assert [i for i, b in enumerate(bits) if b == 8] == sorted(
                report["ranking"][:k]
            )
            assert bits == next(p["bits"] for p in report["plans"] if p["k"] == k)
    assert reports["shared"]["valid_tokens"] == sum(
        reports[t]["valid_tokens"] for t in ("Math", "Logic")
    )
    orders = {key: r["ranking"] for key, r in reports.items()}
    orders["G04"] = c.G04
    for pair, metrics in result["comparisons"].items():
        a, b = (orders[key] for key in pair.split("/"))
        assert metrics == c.compare(a, b)


def test_release_before_ranking(monkeypatch):
    import sys

    events = []
    model = Model()
    model.config = SimpleNamespace(hidden_size=4096)
    model.eval = lambda: model
    model.to = lambda device: model
    loader = SimpleNamespace(from_pretrained=lambda *args, **kwargs: (model, {}))
    monkeypatch.setitem(
        sys.modules, "transformers", SimpleNamespace(AutoModelForCausalLM=loader)
    )
    monkeypatch.setitem(
        sys.modules, "taqclaw.inference", SimpleNamespace(MODEL="local")
    )
    for name in (
        "reset_peak_memory_stats",
        "synchronize",
        "max_memory_allocated",
        "max_memory_reserved",
        "memory_allocated",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(c.gc, "collect", lambda: events.append("collect"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    monkeypatch.setattr(c, "forward", lambda *args: events.append("forward"))
    timing = {"accumulate_s": 0}
    list(c.batches([(), ()], timing))
    assert events == ["forward", "forward", "collect", "empty"]
    assert timing["remaining_allocated_bytes"] == 0
