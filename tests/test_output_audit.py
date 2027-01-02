import json

import pytest

from taqclaw.verification import digest
from tools.check_inference import audit_outputs


class Tokenizer:
    def __len__(self):
        return 3

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return " " if ids == [1, 2] else ""


def audit(tmp_path, length, *, development=True, **changes):
    prompts = {"q": {"ids": [0] * length, "task": "Math", "sha256": "prompt"}}
    skipped = length > 1024
    row = {
        "id": "q",
        "task": "Math",
        "configuration": "W8",
        "prompt_sha256": "prompt",
        "run_sha256": "run",
        "evidence_sha256": "weights",
        "input_tokens": length,
        "input_truncated": skipped,
        "status": "input_truncated" if skipped else "ok",
        "output_tokens": 0 if skipped else 2,
        "generated_ids": [] if skipped else [1, 2],
        "text": "" if skipped else " ",
        "output_truncated": False,
        "peak_allocated": 1,
        "peak_reserved": 2,
    }
    row.update(changes)
    path = tmp_path / "outputs.jsonl"
    path.write_text(json.dumps(dict(row, record_sha256=digest(row))) + "\n")
    return audit_outputs(
        path,
        prompts,
        Tokenizer(),
        "run",
        {"W8": "weights"},
        development=development,
        eos=[2],
    )


def test_valid_blank_and_skipped_input(tmp_path):
    assert audit(tmp_path, 1024)
    assert audit(tmp_path, 1024, generated_ids=[2], output_tokens=1, text="")
    assert audit(tmp_path, 1025)
    with pytest.raises(ValueError):
        audit(tmp_path, 1024, development=False)


@pytest.mark.parametrize(
    "length,changes",
    [
        (1024, {"text": ""}),
        (1024, {"generated_ids": [2, 2]}),
        (1024, {"input_truncated": True}),
        (1024, {"generated_ids": [3, 2]}),
        (1025, {"status": "ok"}),
        (1025, {"text": " "}),
        (1025, {"peak_allocated": 0}),
        (1025, {"output_truncated": True}),
        (1025, {"generated_ids": [2]}),
        (1025, {"input_truncated": False}),
    ],
)
def test_reject_corrupt_outputs(tmp_path, length, changes):
    with pytest.raises(ValueError):
        audit(tmp_path, length, **changes)
