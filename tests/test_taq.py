import math
import random

import pytest

torch = pytest.importorskip("torch")
from taqclaw.taq import Batch, allocate_bits, calibrate, simulate


def pair(x, mask=None):
    return [Batch(task, x, mask) for task in ("Math", "Logic")]


def test_known_spectrum_and_rankings():
    # Two orthogonal axes with equal energy, scaled in opposite orders.
    axes = torch.tensor([[[1.0, 0], [-1.0, 0], [0, 1.0], [0, -1.0]]])
    x = torch.arange(1, 33)[:, None, None, None] * axes
    out = calibrate([Batch("Math", x), Batch("Logic", x.flip(0))])
    assert out["Math"]["info"] == pytest.approx([math.log(2)] * 32)
    assert out["Math"]["stability"] == [-i * i / 2 for i in range(1, 33)]
    assert out["Math"]["ranking"] == list(range(32))
    assert out["Logic"]["ranking"] == list(reversed(range(32)))
    assert out["shared"]["ranking"][:2] == [15, 16]
    # The pooled variance uses every element.
    assert out["shared"]["stability"][0] == -(1 + 32**2) / 4


def test_standardization_and_ties():
    x = torch.zeros(32, 1, 2, 1)
    x[16:, 0, 1] = 2
    result = calibrate(pair(x))["Math"]
    assert result["info"] == [0] * 32
    assert result["combined"] == pytest.approx(
        [0.25 / math.sqrt(8 / 31 + 1e-12)] * 16
        + [-0.25 / math.sqrt(8 / 31 + 1e-12)] * 16
    )
    assert result["ranking"] == list(range(32))
    assert result["plans"][1]["bits"] == [8] * 8 + [4] * 24


@pytest.mark.parametrize("valid", [0, 1, 3])
def test_constant_and_padding(valid):
    mask = torch.arange(3)[None, :] < valid
    x = torch.full((32, 1, 3, 2), 7.0)
    x[:, :, valid:] = float("nan")
    result = calibrate(pair(x, mask))
    x[:, :, valid:] = -1000
    assert result == calibrate(pair(x, mask))
    for report in result.values():
        for name in ("combined", "info", "stability"):
            assert report[name] == [0.0] * 32
        assert report["ranking"] == list(range(32))


def test_sampling_is_reproducible_and_local():
    state = random.getstate(), torch.get_rng_state()
    x = torch.arange(32 * 140 * 3).reshape(32, 1, 140, 3).float().sin()
    batches = pair(x) * 2
    a = calibrate(iter(batches), reservoir_size=9)
    assert a == calibrate(batches, reservoir_size=9)
    other = calibrate(batches, reservoir_size=9, seed=1)
    assert a["Math"]["info"] == a["Logic"]["info"]
    assert a["shared"]["info"] != other["shared"]["info"]
    assert a["shared"]["stability"] == other["shared"]["stability"]
    assert a["shared"]["config_sha256"] != other["shared"]["config_sha256"]
    assert state[0] == random.getstate()
    assert torch.equal(state[1], torch.get_rng_state())


def test_plans():
    out = simulate()
    assert out == simulate()
    hashes = set()
    for report in out["rankings"].values():
        assert [p["k"] for p in report["plans"]] == [0, 8, 16, 24, 32]
        for p in report["plans"]:
            assert p["bits"] == [
                8 if i in report["ranking"][: p["k"]] else 4 for i in range(32)
            ]
            assert p["bits"].count(8) == p["k"]
            hashes.add(p["config_sha256"])
    assert len(hashes) == 15


@pytest.mark.parametrize("k", [-1, 1, 12, 33, True, 8.0])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="K"):
        allocate_bits(range(32), k)


@pytest.mark.parametrize("ranking", [range(31), range(33), range(1, 33), [1] * 32])
def test_invalid_ranking(ranking):
    with pytest.raises(ValueError, match="排名"):
        allocate_bits(ranking, 0)


@pytest.mark.parametrize("size", [0, 31, 33])
def test_invalid_layer_count(size):
    with pytest.raises(ValueError, match="32"):
        calibrate(pair(torch.zeros(size, 1, 1, 1)))


def test_invalid_data():
    x = torch.zeros(32, 1, 3, 2)
    with pytest.raises(ValueError, match="等量"):
        calibrate(pair(x)[:1])
    with pytest.raises(ValueError, match="mask"):
        calibrate(pair(x, torch.ones(3)))
    with pytest.raises(ValueError, match="reservoir"):
        calibrate(pair(x), reservoir_size=0)
    x[-1, 0, 2, 1] = torch.inf
    with pytest.raises(ValueError, match="31"):
        calibrate(pair(x))


def test_task_only_and_hash_sensitivity():
    x = torch.ones(32, 2, 1, 1)
    single = calibrate(pair(x)[:1], shared=False)
    assert single == {"Math": calibrate(pair(x))["Math"]}
    x.mul_(2)
    changed = calibrate(pair(x)[:1], shared=False)
    assert changed["Math"]["ranking"] == single["Math"]["ranking"]
    assert changed["Math"]["config_sha256"] != single["Math"]["config_sha256"]


def test_cli(monkeypatch, capsys):
    import json
    import sys

    from taqclaw.__main__ import main

    monkeypatch.setattr(sys, "argv", ["taqclaw", "rank", "--seed", "37"])
    main()
    assert json.loads(capsys.readouterr().out) == simulate(37)
    monkeypatch.setattr(sys, "argv", ["taqclaw", "rank", "--seed", "-1"])
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "seed" in capsys.readouterr().err


def test_export_g04(tmp_path, monkeypatch, capsys):
    import hashlib
    import json
    import sys
    import tomllib

    from taqclaw.__main__ import main
    from taqclaw.demo import DEFAULT_CONFIG

    path = tmp_path / "local" / "g04.json"
    monkeypatch.setattr(sys, "argv", ["taqclaw", "rank", "--save-g04", str(path)])
    main()
    report = json.loads(capsys.readouterr().out)["rankings"]["shared"]
    config = json.loads(path.read_text())
    assert config["simulation"] is True
    assert config["purpose"] == "G04 inference check only"
    assert config["seed"] == report["settings"]["seed"]
    assert config["ranking_sha256"] == report["config_sha256"]
    assert config["k"] == 16
    assert config["bit_map"] == allocate_bits(report["ranking"], 16)
    for key, value in tomllib.loads(DEFAULT_CONFIG.read_text())["quantization"].items():
        assert config["quantization"][key] == value
    digest = config.pop("config_sha256")
    payload = json.dumps(config, sort_keys=True, separators=(",", ":"))
    assert digest == hashlib.sha256(payload.encode()).hexdigest()
    with pytest.raises(SystemExit, match="2"):
        main()
    assert "已存在" in capsys.readouterr().err
    assert json.loads(path.read_text())["config_sha256"] == digest


@pytest.mark.parametrize("seed", [-1, True, 0.5, 2**63])
def test_invalid_seed(seed):
    with pytest.raises(ValueError, match="seed"):
        simulate(seed)


def test_mask_matches_explicit_compaction():
    x = torch.arange(32 * 2 * 4 * 3).reshape(32, 2, 4, 3).float().cos()
    valid = torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=torch.bool)
    compact = x[:, valid, :].reshape(32, 2, 2, 3)
    out = calibrate(pair(x, valid))
    assert out == calibrate(pair(compact))
    assert out["shared"]["valid_tokens"] == 8
    assert out["Math"]["valid_tokens"] == out["Logic"]["valid_tokens"] == 4


def test_independent_reservoirs():
    from taqclaw.taq import calibrate_many

    # Exercise randperm, replacement, masks, and both task-specific streams.
    gen = torch.Generator().manual_seed(123)
    mask = torch.arange(160).reshape(1, -1) % 10 != 0
    batches = [
        Batch(task, torch.randn(32, 1, 160, 4, generator=gen), mask)
        for task in ("Logic", "Math") * 3
    ]
    seeds = (20270103, 20270104, 20270105)
    python_state = random.getstate()
    torch_state = torch.get_rng_state()
    results = calibrate_many(iter(batches), seeds=seeds)
    assert results == calibrate_many(iter(batches), seeds=seeds[::-1])
    assert results == {s: calibrate(batches, seed=s) for s in seeds}
    assert random.getstate() == python_state
    assert torch.equal(torch.get_rng_state(), torch_state)
    for scope in ("shared", "Logic", "Math"):
        reports = [group[scope] for group in results.values()]
        assert len({tuple(r["info"]) for r in reports}) == 3
        assert len({tuple(r["stability"]) for r in reports}) == 1
        assert len({r["input_sha256"] for r in reports}) == 1


@pytest.mark.parametrize("seeds", [(), (1, 1), (0, -1), (1, True)])
def test_invalid_seeds(seeds):
    from taqclaw.taq import calibrate_many

    with pytest.raises(ValueError, match="種子|seed"):
        calibrate_many([], seeds=seeds)
