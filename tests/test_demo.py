import hashlib
import json
import subprocess
import sys
from pathlib import Path
from uuid import UUID

import pytest

from taqclaw.demo import preview

SOURCE_CONFIG = Path(__file__).resolve().parents[1] / "src/taqclaw/experiment.toml"


def cli(cwd, *args):
    return subprocess.run(
        [sys.executable, "-m", "taqclaw", *args],
        cwd=cwd, capture_output=True, text=True, check=False,
    )


def test_help(tmp_path):
    result = cli(tmp_path, "--help")
    assert result.returncode == 0
    assert "demo" in result.stdout


def test_installed_demo(tmp_path):
    result = cli(tmp_path, "demo")
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["simulation"] is True
    assert "模擬" in report["notice"]
    assert "未載入權重" in report["notice"]
    assert report["config_sha256"] == hashlib.sha256(SOURCE_CONFIG.read_bytes()).hexdigest()
    assert report["synthetic_requests"] == {"Math": 1, "Logic": 1}
    assert report["blocks"] == 32
    assert report["main_k"] == 16
    assert report["candidate_w8_blocks"] == [
        {"Math": 8, "Logic": 24, "mean_k": 16},
        {"Math": 16, "Logic": 16, "mean_k": 16},
        {"Math": 24, "Logic": 8, "mean_k": 16},
    ]
    repeat = preview(SOURCE_CONFIG)
    assert UUID(report.pop("run_id")) != UUID(repeat.pop("run_id"))
    assert report == repeat
    assert not list(tmp_path.iterdir())


def test_custom_config(tmp_path):
    config = tmp_path / "custom.toml"
    config.write_text("model.blocks=4\nbudget.main_k=2\nbudget.candidate_pairs=[[0,4]]")
    result = cli(tmp_path, "demo", "--config", config.name)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["candidate_w8_blocks"] == [
        {"Math": 0, "Logic": 4, "mean_k": 2}
    ]


@pytest.mark.parametrize("pairs", ["[]", "[[8]]", "[[true,31]]", "[[-1,33]]", "[[8,16]]"])
def test_invalid_budget(tmp_path, pairs):
    config = tmp_path / "invalid.toml"
    config.write_text(f"model.blocks=32\nbudget.main_k=16\nbudget.candidate_pairs={pairs}")
    with pytest.raises(ValueError):
        preview(config)


@pytest.mark.parametrize("content", [None, "[broken", "", "model.blocks=1"])
def test_config_error(tmp_path, content):
    config = tmp_path / "bad.toml"
    if content is not None:
        config.write_text(content)
    result = cli(tmp_path, "demo", "--config", config.name)
    assert result.returncode == 2
    assert config.name in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout
