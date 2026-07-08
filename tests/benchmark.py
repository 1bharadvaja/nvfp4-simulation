import importlib
import os

import torch
import triton.testing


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


def _extension():
    return importlib.import_module("mxfp4_cuda")


def _hadamard32(device):
    h = torch.empty((32, 32), dtype=torch.float32, device=device)
    signs = RHT_SIGNS.to(device)
    for row in range(32):
        for col in range(32):
            parity = (row & col).bit_count() & 1
            h[row, col] = (-1.0 if parity else 1.0) * signs[row]
    return h


def _stochastic_e2m1_codes(y):
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device=y.device)
    mag = y.abs()
    sign = torch.signbit(y).to(torch.uint8) << 3

    saturated = mag >= 6.0
    lo = torch.searchsorted(grid, mag.clamp_max(5.999999), right=True) - 1
    lo = lo.clamp_(0, 6)
    lower = grid[lo]
    upper = grid[lo + 1]
    p_up = (mag - lower) / (upper - lower)

    round_up = torch.rand_like(y) < p_up
    magnitude = (lo + round_up.to(torch.long)).clamp_(0, 7).to(torch.uint8)
    magnitude = torch.where(saturated, torch.full_like(magnitude, 7), magnitude)
    return sign | magnitude


def _pack_codes(codes):
    lo = codes[..., 0::2]
    hi = codes[..., 1::2]
    return (lo | (hi << 4)).reshape(codes.shape[0], codes.shape[1] * 16)


def pytorch_unfused_baseline(x, hadamard):
    m, k = x.shape
    blocks = x.float().reshape(m, k // 32, 32)
    transformed = torch.matmul(blocks, hadamard)

    max_abs = transformed.abs().amax(dim=-1, keepdim=True)
    exponent = torch.ceil(torch.log2(max_abs / 6.0))
    exponent = torch.where(max_abs > 0.0, exponent, torch.full_like(exponent, -127.0))
    exponent = exponent.clamp_(-127.0, 127.0)
    scale = torch.pow(2.0, exponent)

    scaled = transformed / scale
    codes = _stochastic_e2m1_codes(scaled)
    packed = _pack_codes(codes)
    scales = (exponent.squeeze(-1) + 127.0).to(torch.uint8)
    return packed, scales


def _bench_dims():
    raw = os.environ.get("MXFP4_BENCH_DIMS")
    if raw:
        return [int(item) for item in raw.replace(",", " ").split()]
    return [1024, 2048, 4096, 8192]


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available; benchmark requires an H100 Modal runtime.")

    major, _minor = torch.cuda.get_device_capability()
    if major != 9:
        raise SystemExit("Hopper sm90 device is required for this benchmark.")

    ext = _extension()
    hadamard = _hadamard32("cuda")
    rows = []

    for n in _bench_dims():
        x = torch.randn((n, n), device="cuda", dtype=torch.bfloat16)
        ext.fused_rht_mxfp4_quant(x, 1234, 0)
        pytorch_unfused_baseline(x, hadamard)
        torch.cuda.synchronize()

        pytorch_ms = triton.testing.do_bench(
            lambda: pytorch_unfused_baseline(x, hadamard),
            warmup=2,
            rep=5,
        )
        fused_ms = triton.testing.do_bench(
            lambda: ext.fused_rht_mxfp4_quant(x, 1234, 0),
            warmup=3,
            rep=10,
        )
        rows.append((f"{n}x{n}", pytorch_ms, fused_ms, pytorch_ms / fused_ms))

    print()
    print("MXFP4 RHT Quantization Benchmark")
    print("=" * 72)
    print(f"{'Matrix':>12} | {'PyTorch (ms)':>14} | {'Fused CuTe (ms)':>16} | {'Speedup':>10}")
    print("-" * 72)
    for matrix, pytorch_ms, fused_ms, speedup in rows:
        print(f"{matrix:>12} | {pytorch_ms:14.3f} | {fused_ms:16.3f} | {speedup:9.2f}x")
    print("=" * 72)


if __name__ == "__main__":
    main()
