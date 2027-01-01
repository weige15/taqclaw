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
        "memory_reserved",
    ):
        monkeypatch.setattr(torch.cuda, name, lambda: 0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (10, 12))
    monkeypatch.setattr(c.gc, "collect", lambda: events.append("collect"))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: events.append("empty"))
    monkeypatch.setattr(c, "forward", lambda *args: events.append("forward"))
    timing = {"accumulate_s": 0}
    list(c.batches([(), ()], timing))
    assert events == ["forward", "forward", "collect", "empty"]
    assert timing["remaining_allocated_bytes"] == 0


def test_multi_seed_stream():
    manifest, inputs = c.encode(Tokenizer(), c.sample(questions()))
    model = Model()
    timing = {"forward_s": [], "transfer_s": 0}
    stream = (c.forward(model, *item, "cpu", timing) for item in inputs)
    groups = c.calibrate_many(stream, seeds=c.RANKING_SEEDS)
    assert model.calls == 16
    assert len(groups) == 3
    for seed, group in groups.items():
        for scope, report in c.summarize(group, manifest)["rankings"].items():
            assert report["settings"]["seed"] == seed
            assert report["valid_tokens"] == (48 if scope == "shared" else 24)
            assert report["input_sha256"] == groups[c.SEED][scope]["input_sha256"]
            assert report["stability"] == groups[c.SEED][scope]["stability"]


def test_verify_reference(monkeypatch, tmp_path):
    monkeypatch.setattr(c, "REFERENCE", tmp_path)
    manifest, _ = c.encode(Tokenizer(), c.sample(questions()))
    settings = {"model_seed": 20270104, "code": {}}
    c.write_json(tmp_path / "sample.json", manifest)
    c.write_json(tmp_path / "settings.json", settings)
    # Substitute only the two pinned file hashes for this synthetic fixture.
    hashes = {
        "sample.json": "8cd7fbae6ebfdb7cd727dfdf83474562c66603068d35eb9f1f582f12b461430e",
        "settings.json": "a834c5fda801fcc28286dcb1d2d35ad455482755e7b1cac94bbcb6a10b15f7c6",
    }
    monkeypatch.setattr(c, "file_hash", lambda path: hashes[path.name])
    c.verify_reference(manifest, settings)
    with pytest.raises(ValueError, match="題序"):
        c.verify_reference(manifest[::-1], settings)
    with pytest.raises(ValueError, match="model_seed"):
        c.verify_reference(manifest, dict(settings, model_seed=0))
    manifest[0]["ids_sha256"] = "different"
    with pytest.raises(ValueError, match="token ID"):
        c.verify_reference(manifest, settings)


def test_stability_artifacts():
    import math
    from itertools import combinations
    from statistics import fmean, pstdev

    docs = Path(__file__).resolve().parents[1] / "docs"
    data = json.loads((docs / "g05-stability.json").read_bytes())
    original = json.loads((docs / "g05-rankings.json").read_bytes())
    assert data["simulation"] is False
    assert data["sample_sha256"] == original["sample_sha256"]
    assert len(data["timing"]["forward_s"]) == 16
    assert c.digest(data["settings"]) == data["settings_sha256"]
    rankings = data["rankings"]
    assert list(rankings) == list(map(str, c.RANKING_SEEDS))
    scopes = ("shared", "Math", "Logic")
    for seed, reports in rankings.items():
        assert set(reports) == set(scopes)
        for scope, report in reports.items():
            ref = original["rankings"][scope]
            assert report["settings"] == dict(ref["settings"], seed=int(seed))
            assert report["valid_tokens"] == ref["valid_tokens"]
            assert report["input_sha256"] == ref["input_sha256"]
            assert report["stability"] == ref["stability"]
            assert len(report["position0"]) == 32
            assert all(
                0 <= n <= (16 if scope == "shared" else 8) for n in report["position0"]
            )
            raw = {
                k: v
                for k, v in report.items()
                if k not in ("simulation", "position0", "config_sha256", "bit_map")
            }
            assert c.digest(raw) == report["config_sha256"]
            for key in ("info", "stability", "combined"):
                assert len(report[key]) == 32 and all(map(math.isfinite, report[key]))
            assert report["ranking"] == sorted(
                range(32), key=lambda i: -report["combined"][i]
            )
            for k in c.BUDGETS:
                bits = report["bit_map"][str(k)]
                assert bits == c.allocate_bits(report["ranking"], k)
                assert bits.count(8) == k
            if int(seed) == c.SEED:
                assert all(ref[k] == v for k, v in report.items() if k != "position0")
                assert data["reproduction"][scope]["exact"]

    def check_layers(stats, reports):
        for i in range(32):
            ranks = [r["ranking"].index(i) + 1 for r in reports]
            assert stats["rank_mean"][i] == fmean(ranks)
            assert stats["rank_sd"][i] == pytest.approx(pstdev(ranks))
            for k in c.BUDGETS:
                assert stats["w8_frequency"][str(k)][i] == sum(
                    x <= k for x in ranks
                ) / len(ranks)

    by_scope = {t: {s: g[t] for s, g in rankings.items()} for t in scopes}
    for axis, groups in [("across_seeds", by_scope), ("across_tasks", rankings)]:
        for name, group in groups.items():
            summary = data[axis][name]
            check_layers(summary["layers"], group.values())
            assert len(summary["pairs"]) == 3
            for a, b in combinations(group, 2):
                pair = summary["pairs"][f"{a}/{b}"]
                left, right = group[a], group[b]
                check_layers(pair["layers"], [left, right])
                for k, v in c.compare(left["ranking"], right["ranking"]).items():
                    assert pair[k] == v
                for score in ("info", "stability", "combined"):
                    diff = [abs(x - y) for x, y in zip(left[score], right[score])]
                    assert pair["scores"][score] == {
                        "mae": fmean(diff),
                        "max_abs": max(diff),
                    }


def test_position_replay_matches_live_pools(monkeypatch):
    from taqclaw import taq

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "tools"))
    from check_calibration_positions import first_token_counts

    # Position-coded features make the actual final reservoirs observable.
    sample = [
        {"task": task, "valid_tokens": n}
        for task, n in [("Math", 159), ("Logic", 99)] * 4
    ]
    batches = (
        taq.Batch(
            q["task"],
            torch.arange(q["valid_tokens"], dtype=torch.float32)
            .expand(32, 1, -1)
            .unsqueeze(-1),
        )
        for q in sample
    )
    original = taq._Calibration.report

    def inspect(self, scope):
        report = original(self, scope)
        retained = [int((layer.samples[:, 0] == 0).sum()) for layer in self.layers]
        assert first_token_counts(sample, report) == retained
        return report

    monkeypatch.setattr(taq._Calibration, "report", inspect)
    c.calibrate_many(batches, seeds=c.RANKING_SEEDS)
