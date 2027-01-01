"""Exercise the inference acceptance gates without the model or CUDA."""

import pytest

from taqclaw.verification import (
    PROJECTIONS,
    check_negative,
    valid_output,
    verify_layers,
)


def test_layer_evidence():
    bits = [4, 8] * 16
    evidence = {
        "embedding": {"before": "e", "after": "e"},
        "lm_head": {"before": "h", "after": "h"},
        "layers": [
            {
                "index": index,
                "bits": b,
                "linear": {
                    name: {
                        "bits": b,
                        "original": [0.1] * 128,
                        "expected": [0.2] * 128,
                        "actual": [0.2] * 128,
                    }
                    for name in PROJECTIONS
                },
            }
            for index, b in enumerate(bits)
        ],
    }
    verify_layers(evidence, bits)
    assert "17" in check_negative(evidence, bits)
    verify_layers(evidence, bits)
    evidence["lm_head"]["after"] = "wrong"
    with pytest.raises(ValueError, match="lm_head"):
        verify_layers(evidence, bits)
    evidence["lm_head"]["after"] = "h"
    linear = evidence["layers"][31]["linear"]
    linear["mlp.up_proj"]["actual"][3] = 0
    with pytest.raises(ValueError, match="mlp.up_proj"):
        verify_layers(evidence, bits)
    del linear["mlp.up_proj"]
    with pytest.raises(ValueError, match="線性層"):
        verify_layers(evidence, bits)


class Tokenizer:
    def __len__(self):
        return 3

    def decode(self, ids, skip_special_tokens):
        return "ok"


def test_reuse_requires_decodable_output_and_matching_evidence():
    row = {
        "status": "ok",
        "text": "ok",
        "generated_ids": [1, 2],
        "run_sha256": "settings",
        "evidence_sha256": "layers",
        "prompt_sha256": "prompt",
        "input_tokens": 5,
        "output_tokens": 2,
        "input_truncated": False,
        "output_truncated": False,
        "peak_allocated": 4,
        "peak_reserved": 6,
    }

    def valid(**changes):
        return valid_output(
            row | changes, "settings", "layers", "prompt", Tokenizer(), [2]
        )

    assert valid()
    assert not valid(text="")
    assert not valid(text="changed")
    assert not valid(generated_ids=[3, 2])
    assert not valid(run_sha256="old")
    assert not valid(evidence_sha256=None)
    assert not valid(prompt_sha256="wrong")
    assert not valid(status="exception")
    assert not valid(input_truncated=True)
    assert not valid(generated_ids=[1] * 512, output_tokens=512)
    assert valid(generated_ids=[1] * 512, output_tokens=512, output_truncated=True)
