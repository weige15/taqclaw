"""Weight-only affine quantization for offline quality checks."""

import torch
from torch import Tensor
from torch.nn.functional import pad

GROUP_SIZE = 128
MIN_RANGE = 1e-8
EPSILON = 1e-12


def quantization_settings() -> dict:
    return {
        "method": "groupwise_affine",
        "group_size": GROUP_SIZE,
        "axis": "in_features",
        "padding": "right_zero",
        "compute_dtype": "FP32",
        "min_range": MIN_RANGE,
        "constant_range": 1.0,
        "epsilon": EPSILON,
        "zero_point": "floating",
        "rounding": "nearest_even",
        "weight_bits": [4, 8],
        "dequant_dtype": "FP16",
    }


@torch.no_grad()
def quantize_dequantize(
    weight: Tensor, bits: int, group_size: int = GROUP_SIZE
) -> Tensor:
    """Return FP16 [out, in] weights without modifying the source or packing codes."""
    if type(bits) is not int or bits not in (4, 8):
        raise ValueError("bits 必須是 4 或 8")
    if type(group_size) is not int or group_size <= 0:
        raise ValueError("group_size 必須是正整數")
    if bits == 4 and group_size % 2:
        raise ValueError("W4 每組需偶數個值以相容上游打包方式")
    if (
        not isinstance(weight, Tensor)
        or weight.device.type != "cpu"
        or weight.layout != torch.strided
        or not weight.is_floating_point()
        or weight.ndim != 2
        or not weight.numel()
    ):
        raise ValueError("weight 需要非空的 CPU 浮點矩陣 [out, in]")

    rows, width = weight.shape
    values = weight.float()
    padding = -width % group_size
    if padding:
        values = pad(values, (0, padding))
    groups = values.reshape(rows, -1, group_size)
    low, high = torch.aminmax(groups, dim=-1, keepdim=True)
    span = high - low
    if not torch.isfinite(span).all():
        raise ValueError("權重或組內範圍包含非有限值")
    limit = (1 << bits) - 1
    scale = span.masked_fill_(span < MIN_RANGE, 1.0).div_(limit)
    denominator = scale + EPSILON
    zero = -low / denominator

    # Reuse only the new division result. The input may alias the original weights.
    codes = (groups / denominator).add_(zero).round_().clamp_(0, limit)
    restored = codes.sub_(zero).mul_(scale).reshape(rows, -1)[:, :width].half()
    if not torch.isfinite(restored).all():
        raise ValueError("還原結果超出 FP16 有限範圍")
    return restored
