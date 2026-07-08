import importlib

import pytest
import torch


RHT_SIGNS = torch.tensor(
    [
        1,
        -1,
        1,
        1,
        -1,
        1,
        -1,
        -1,
        1,
        1,
        -1,
        1,
        -1,
        -1,
        1,
        -1,
        1,
        -1,
        -1,
        1,
        1,
        -1,
        1,
        -1,
        -1,
        1,
        1,
        -1,
        1,
        -1,
        -1,
        1,
    ],
    dtype=torch.float32,
)

E2M1_VALUES = torch.tensor(
    [
        0.0,
        0.5,
        1.0,
        1.5,
        2.0,
        3.0,
        4.0,
        6.0,
        -0.0,
        -0.5,
        -1.0,
        -1.5,
        -2.0,
        -3.0,
        -4.0,
        -6.0,
    ],
    dtype=torch.float32,
)


def _extension():
    return importlib.import_module("mxfp4_cuda")


def _requires_hopper():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    major, _minor = torch.cuda.get_device_capability()
    if major != 9:
        pytest.skip("Hopper sm90 device is required")


def _hadamard32(device):
    h = torch.empty((32, 32), dtype=torch.float32, device=device)
    signs = RHT_SIGNS.to(device)
    for row in range(32):
        for col in range(32):
            parity = (row & col).bit_count() & 1
            h[row, col] = (-1.0 if parity else 1.0) * signs[row]
    return h


def _unpack_fp4x2(packed):
    values = E2M1_VALUES.to(packed.device)
    lo = (packed & 0x0F).long()
    hi = (packed >> 4).long()
    out = torch.empty(
        (packed.shape[0], packed.shape[1] * 2),
        device=packed.device,
        dtype=torch.float32,
    )
    out[:, 0::2] = values[lo]
    out[:, 1::2] = values[hi]
    return out


def _reconstruct_input_domain(packed, scales):
    m, packed_k = packed.shape
    k = packed_k * 2
    h = _hadamard32(packed.device)
    rht_domain = _unpack_fp4x2(packed).view(m, k // 32, 32)
    scale = torch.pow(2.0, scales.float() - 127.0).unsqueeze(-1)
    restored_rht = rht_domain * scale
    restored_blocks = torch.matmul(restored_rht, h.t()) / 32.0
    return restored_blocks.reshape(m, k)


def _heavy_tailed_bfloat16(shape, device):
    generator = torch.Generator(device=device).manual_seed(20260707)
    normal = torch.randn(shape, device=device, generator=generator)
    tail = torch.rand(shape, device=device, generator=generator).clamp_min(1.0e-4)
    x = 0.06 * normal / tail.pow(0.35)

    outlier_cols = torch.tensor([3, 17, 41, 58], device=device)
    x[0, outlier_cols] = torch.tensor([2.0, -1.75, 1.5, -2.25], device=device)
    x[37, outlier_cols] = torch.tensor([-2.5, 2.25, -1.25, 1.75], device=device)
    x[-1, outlier_cols] = torch.tensor([1.25, -2.0, 2.5, -1.5], device=device)
    return x.to(torch.bfloat16).contiguous()


def test_stochastic_rounding_expected_value_converges():
    _requires_hopper()
    ext = _extension()
    x = _heavy_tailed_bfloat16((128, 64), "cuda")

    accum = torch.zeros_like(x, dtype=torch.float32)
    for iteration in range(100):
        packed, scales = ext.fused_rht_mxfp4_quant(x, 0xC0FFEE + iteration, 0)
        accum.add_(_reconstruct_input_domain(packed, scales))

    mean_reconstructed = accum / 100.0
    mse = torch.mean((mean_reconstructed - x.float()) ** 2).item()
    assert mse < 0.01, f"expected-value reconstruction MSE too high: {mse:.6f}"


def test_multiple_m_tiles_and_determinism_for_fixed_seed():
    _requires_hopper()
    ext = _extension()
    x = _heavy_tailed_bfloat16((257, 128), "cuda")
    p0, s0 = ext.fused_rht_mxfp4_quant(x, 987654321, 0)
    p1, s1 = ext.fused_rht_mxfp4_quant(x, 987654321, 0)
    assert p0.shape == (257, 64)
    assert s0.shape == (257, 4)
    assert p0.dtype == torch.uint8
    assert s0.dtype == torch.uint8
    torch.testing.assert_close(p0.cpu(), p1.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(s0.cpu(), s1.cpu(), rtol=0, atol=0)


def test_invalid_shapes_raise():
    _requires_hopper()
    ext = _extension()
    with pytest.raises(RuntimeError, match="K must be divisible by 64"):
        ext.fused_rht_mxfp4_quant(
            torch.randn((2, 96), device="cuda", dtype=torch.bfloat16), 0, 0
        )
    with pytest.raises(RuntimeError, match="contiguous"):
        ext.fused_rht_mxfp4_quant(
            torch.randn((64, 64), device="cuda", dtype=torch.bfloat16).t(), 0, 0
        )
