import pytest

torch = pytest.importorskip("torch")
from taqclaw.quantization import quantize_dequantize


@pytest.mark.parametrize("bits", [4, 8])
def test_constants_and_repeated_calls(bits):
    weight = torch.tensor([[-3.5], [0.0], [1.25]]).expand(3, 128).requires_grad_()
    before = weight.detach().clone()
    actual = quantize_dequantize(weight, bits)
    assert not actual.requires_grad
    assert actual.dtype == torch.float16
    assert torch.equal(actual, before.half())
    assert torch.equal(actual, quantize_dequantize(weight, bits))
    assert torch.equal(weight, before)


@pytest.mark.parametrize("bits", [4, 8])
def test_ties_to_even_and_float_zero_point(bits):
    limit = (1 << bits) - 1
    weight = torch.tensor([[0.0, 0.5, 1.5, 2.5, 3.5, limit]])
    expected = torch.tensor([[0, 0, 2, 2, 4, limit]], dtype=torch.float16)
    for offset in (0.0, -0.25):
        assert torch.equal(
            quantize_dequantize(weight + offset, bits, 6), expected + offset
        )


def test_groups_are_per_row_padding_affects_range_and_is_trimmed():
    weight = torch.tensor([[10, 11, 12, 25, 1, 4], [-15, -14, -2, 0, -4, -1]]).float()
    before = weight.clone()
    expected = weight.half()
    # Last group includes two zeroes. Its step is 4/15, not (4-1)/15.
    expected[0, 4] = 16 / 15
    expected[1, 5] = -16 / 15
    actual = quantize_dequantize(weight, 4, 4)
    assert torch.equal(actual, expected)
    assert torch.equal(weight, before)


def test_noncontiguous_input_and_different_precisions():
    weight = torch.tensor([[0, -1], [0.2, -0.8], [0.51, -0.49], [1, 0]]).T
    before = weight.clone()
    w4 = quantize_dequantize(weight, 4, 4)
    w8 = quantize_dequantize(weight, 8, 4)
    assert torch.equal(weight, before)
    assert torch.equal(w8, quantize_dequantize(weight.contiguous(), 8, 4))
    assert (w8 - weight).abs().max() < (w4 - weight).abs().max()


@pytest.mark.parametrize(
    "bits,size",
    [(0, 4), (16, 4), (4.0, 4), (4, 3), (8, 0), (8, -1), (8, True), (4, 2.0)],
)
def test_invalid_settings(bits, size):
    with pytest.raises(ValueError):
        quantize_dequantize(torch.ones(2, 4), bits, size)


@pytest.mark.parametrize(
    "weight",
    [
        torch.empty(0, 4),
        torch.ones(2),
        torch.zeros(1, 2, 3),
        torch.ones(2, 2).long(),
        torch.tensor([[torch.nan]]),
        torch.tensor([[torch.inf]]),
        torch.tensor([[70000.0]]),
    ],
)
def test_invalid_weights(weight):
    with pytest.raises(ValueError):
        quantize_dequantize(weight, 8)
