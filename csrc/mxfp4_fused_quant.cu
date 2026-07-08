/***************************************************************************************************
 * Fused Random Hadamard Transform + MXFP4 quantization for PyTorch.
 *
 * The Hopper path in this file follows the CUTLASS/CuTe SM90 producer-consumer pattern:
 *   - 1 producer warp issues SM90_TMA_LOAD for a 128 x 64 BF16 activation tile.
 *   - 1 consumer warpgroup (4 warps) initializes the static block-diagonal 64 x 64 Hadamard
 *     operand in GMMA-swizzled shared memory, issues cute::gemm, and runs a software MXFP4 epilogue.
 *   - cutlass::PipelineTmaAsync and mbarriers coordinate the producer and consumer.
 *
 * Hopper does not support Blackwell's cvt.rs.satfinite.e2m1x4.f32 instruction, so E2M1 stochastic
 * rounding is intentionally implemented in software with a Philox-compatible counter RNG.
 **************************************************************************************************/

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>
#include <vector>

#if __has_include("cute/tensor.hpp") && __has_include("cutlass/pipeline/sm90_pipeline.hpp")
#define MXFP4_HAS_CUTE_SM90 1
#include "cute/algorithm/gemm.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cute/arch/copy_sm90.hpp"
#include "cute/atom/copy_atom.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/tensor.hpp"
#include "cutlass/arch/barrier.h"
#include "cutlass/arch/mma_sm90.h"
#include "cutlass/bfloat16.h"
#include "cutlass/cutlass.h"
#include "cutlass/pipeline/sm90_pipeline.hpp"
#else
#define MXFP4_HAS_CUTE_SM90 0
#endif

namespace {

constexpr int kBlock = 32;
constexpr int kPackedPerBlock = kBlock / 2;
constexpr int kTileM = 128;
constexpr int kTileK = 64;
constexpr int kPipelineStages = 2;
constexpr int kProducerWarp = 0;
constexpr int kNumConsumerThreads = 128;
constexpr int kNumKernelThreads = 160;

__device__ __constant__ int8_t kRhtSigns[kBlock] = {
    1,  -1, 1,  1,  -1, 1,  -1, -1,
    1,  1,  -1, 1,  -1, -1, 1,  -1,
    1,  -1, -1, 1,  1,  -1, 1,  -1,
    -1, 1,  1,  -1, 1,  -1, -1, 1};

struct Philox4x32 {
  uint32_t x;
  uint32_t y;
  uint32_t z;
  uint32_t w;
};

__device__ __forceinline__ uint32_t mul_hi_u32(uint32_t a, uint32_t b) {
  return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
}

__device__ __forceinline__ Philox4x32 philox4x32_10(uint64_t seed, uint64_t counter) {
  constexpr uint32_t kPhiloxM0 = 0xD2511F53u;
  constexpr uint32_t kPhiloxM1 = 0xCD9E8D57u;
  constexpr uint32_t kPhiloxW0 = 0x9E3779B9u;
  constexpr uint32_t kPhiloxW1 = 0xBB67AE85u;

  uint32_t ctr0 = static_cast<uint32_t>(counter);
  uint32_t ctr1 = static_cast<uint32_t>(counter >> 32);
  uint32_t ctr2 = 0u;
  uint32_t ctr3 = 0u;
  uint32_t key0 = static_cast<uint32_t>(seed);
  uint32_t key1 = static_cast<uint32_t>(seed >> 32);

#pragma unroll
  for (int round = 0; round < 10; ++round) {
    const uint32_t hi0 = mul_hi_u32(kPhiloxM0, ctr0);
    const uint32_t lo0 = kPhiloxM0 * ctr0;
    const uint32_t hi1 = mul_hi_u32(kPhiloxM1, ctr2);
    const uint32_t lo1 = kPhiloxM1 * ctr2;

    const uint32_t next0 = hi1 ^ ctr1 ^ key0;
    const uint32_t next1 = lo1;
    const uint32_t next2 = hi0 ^ ctr3 ^ key1;
    const uint32_t next3 = lo0;
    ctr0 = next0;
    ctr1 = next1;
    ctr2 = next2;
    ctr3 = next3;
    key0 += kPhiloxW0;
    key1 += kPhiloxW1;
  }

  return Philox4x32{ctr0, ctr1, ctr2, ctr3};
}

__device__ __forceinline__ float uniform01(uint64_t seed, uint64_t counter) {
  const Philox4x32 rnd = philox4x32_10(seed, counter);
  return static_cast<float>(rnd.x >> 8) * 0x1.0p-24f;
}

__device__ __forceinline__ int hadamard_sign(int row, int col) {
  const int parity = __popc(static_cast<unsigned>(row & col)) & 1;
  const int sylvester = parity ? -1 : 1;
  return sylvester * static_cast<int>(kRhtSigns[row]);
}

__device__ __forceinline__ uint8_t stochastic_e2m1_code(float value, float u) {
  constexpr float kGrid[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

  if (isnan(value)) {
    return 0x0Fu;
  }

  const bool neg = signbit(value);
  const float mag = fabsf(value);
  if (!isfinite(mag) || mag >= kGrid[7]) {
    return static_cast<uint8_t>((neg ? 0x08 : 0x00) | 0x07);
  }
  if (mag <= 0.0f) {
    return static_cast<uint8_t>(neg ? 0x08 : 0x00);
  }

  int lo = 0;
#pragma unroll
  for (int i = 0; i < 7; ++i) {
    if (mag >= kGrid[i] && mag <= kGrid[i + 1]) {
      lo = i;
      break;
    }
  }

  const float lower = kGrid[lo];
  const float upper = kGrid[lo + 1];
  const float p_up = (mag - lower) / (upper - lower);
  const int magnitude_code = lo + (u < p_up ? 1 : 0);
  return static_cast<uint8_t>((neg ? 0x08 : 0x00) | magnitude_code);
}

__device__ __forceinline__ uint8_t e8m0_scale_byte(float max_abs, int* exponent_out) {
  int exponent = -127;
  if (max_abs > 0.0f && isfinite(max_abs)) {
    exponent = static_cast<int>(ceilf(log2f(max_abs / 6.0f)));
  } else if (isinf(max_abs)) {
    exponent = 127;
  }

  exponent = exponent < -127 ? -127 : exponent;
  exponent = exponent > 127 ? 127 : exponent;
  *exponent_out = exponent;
  const int biased = exponent + 127;
  return static_cast<uint8_t>(biased < 0 ? 0 : (biased > 254 ? 254 : biased));
}

template <class SmemTensorA>
__device__ __forceinline__ void software_epilogue_one_block32(
    SmemTensorA sA,
    int pipe,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ scales,
    int64_t row,
    int64_t global_k_block64,
    int half,
    int64_t m_size,
    int64_t k_size,
    uint64_t seed,
    uint64_t philox_offset) {
  const int lane = threadIdx.x & 31;
  const int warp_in_consumer = (threadIdx.x - 32) >> 5;
  if (threadIdx.x < 32 || threadIdx.x >= 160) {
    return;
  }

  const int k_base = half * 32;
  for (int local_row = warp_in_consumer; local_row < kTileM && row + local_row < m_size; local_row += 4) {
    float accum = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const float v = static_cast<float>(sA(local_row, k_base + i, pipe));
      accum += static_cast<float>(hadamard_sign(i, lane)) * v;
    }

    float max_abs = fabsf(accum);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, offset));
    }

    int exponent = -127;
    if (lane == 0) {
      const int64_t scale_idx = (row + local_row) * (k_size / 32) + global_k_block64 * 2 + half;
      scales[scale_idx] = e8m0_scale_byte(max_abs, &exponent);
    }
    const int scale_exponent = __shfl_sync(0xffffffffu, exponent, 0);

    if ((lane & 1) == 0) {
      const float scale = ldexpf(1.0f, scale_exponent);
      const int pair = lane >> 1;
      const int64_t element0 = (row + local_row) * k_size + global_k_block64 * 64 + k_base + lane;
      const int64_t element1 = element0 + 1;
      const float u0 = uniform01(seed, philox_offset + static_cast<uint64_t>(element0));
      const float u1 = uniform01(seed, philox_offset + static_cast<uint64_t>(element1));
      const uint8_t lo = stochastic_e2m1_code(accum / scale, u0);

      float accum_next = 0.0f;
#pragma unroll
      for (int i = 0; i < 32; ++i) {
        const float v = static_cast<float>(sA(local_row, k_base + i, pipe));
        accum_next += static_cast<float>(hadamard_sign(i, lane + 1)) * v;
      }
      const uint8_t hi = stochastic_e2m1_code(accum_next / scale, u1);

      packed[(row + local_row) * (k_size / 2) + global_k_block64 * 32 + half * 16 + pair] =
          static_cast<uint8_t>(lo | (hi << 4));
    }
  }
}

__device__ __forceinline__ void software_epilogue_accum_one_block32(
    const float* __restrict__ accum_tile,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ scales,
    int64_t row,
    int64_t global_k_block64,
    int half,
    int64_t m_size,
    int64_t k_size,
    uint64_t seed,
    uint64_t philox_offset) {
  const int lane = threadIdx.x & 31;
  const int warp_in_consumer = (threadIdx.x - 32) >> 5;
  if (threadIdx.x < 32 || threadIdx.x >= 160) {
    return;
  }

  const int k_base = half * 32;
  for (int local_row = warp_in_consumer; local_row < kTileM && row + local_row < m_size; local_row += 4) {
    const float accum = accum_tile[local_row * kTileK + k_base + lane];
    float max_abs = fabsf(accum);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, offset));
    }

    int exponent = -127;
    if (lane == 0) {
      const int64_t scale_idx = (row + local_row) * (k_size / 32) + global_k_block64 * 2 + half;
      scales[scale_idx] = e8m0_scale_byte(max_abs, &exponent);
    }
    const int scale_exponent = __shfl_sync(0xffffffffu, exponent, 0);

    if ((lane & 1) == 0) {
      const float scale = ldexpf(1.0f, scale_exponent);
      const int pair = lane >> 1;
      const int64_t element0 = (row + local_row) * k_size + global_k_block64 * 64 + k_base + lane;
      const int64_t element1 = element0 + 1;
      const float u0 = uniform01(seed, philox_offset + static_cast<uint64_t>(element0));
      const float u1 = uniform01(seed, philox_offset + static_cast<uint64_t>(element1));
      const uint8_t lo = stochastic_e2m1_code(accum / scale, u0);
      const uint8_t hi =
          stochastic_e2m1_code(accum_tile[local_row * kTileK + k_base + lane + 1] / scale, u1);

      packed[(row + local_row) * (k_size / 2) + global_k_block64 * 32 + half * 16 + pair] =
          static_cast<uint8_t>(lo | (hi << 4));
    }
  }
}

__global__ void fused_rht_mxfp4_quant_fallback_kernel(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ scales,
    int64_t m_size,
    int64_t k_size,
    uint64_t seed,
    uint64_t philox_offset) {
  const int row = static_cast<int>(blockIdx.y);
  const int block32 = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);

  if (row >= m_size || lane >= kBlock) {
    return;
  }

  __shared__ float transformed[kBlock];

  float accum = 0.0f;
  const int64_t input_base = static_cast<int64_t>(row) * k_size + block32 * kBlock;
#pragma unroll
  for (int i = 0; i < kBlock; ++i) {
    const float v = __bfloat162float(x[input_base + i]);
    accum += static_cast<float>(hadamard_sign(i, lane)) * v;
  }
  transformed[lane] = accum;
  __syncthreads();

  float max_abs = fabsf(transformed[lane]);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    max_abs = fmaxf(max_abs, __shfl_down_sync(0xffffffffu, max_abs, offset));
  }

  __shared__ int scale_exponent;
  if (lane == 0) {
    int exponent = -127;
    scales[static_cast<int64_t>(row) * (k_size / kBlock) + block32] =
        e8m0_scale_byte(max_abs, &exponent);
    scale_exponent = exponent;
  }
  __syncthreads();

  if ((lane & 1) == 0) {
    const int out_pair = lane >> 1;
    const float scale = ldexpf(1.0f, scale_exponent);
    const int64_t elem0 = input_base + lane;
    const int64_t elem1 = input_base + lane + 1;
    const float y0 = transformed[lane] / scale;
    const float y1 = transformed[lane + 1] / scale;
    const float u0 = uniform01(seed, philox_offset + static_cast<uint64_t>(elem0));
    const float u1 = uniform01(seed, philox_offset + static_cast<uint64_t>(elem1));
    const uint8_t lo = stochastic_e2m1_code(y0, u0);
    const uint8_t hi = stochastic_e2m1_code(y1, u1);
    packed[static_cast<int64_t>(row) * (k_size / 2) + block32 * kPackedPerBlock + out_pair] =
        static_cast<uint8_t>(lo | (hi << 4));
  }
}

#if MXFP4_HAS_CUTE_SM90

using BFloat16 = cutlass::bfloat16_t;

template <class SmemLayoutA, class SmemLayoutH>
struct HopperSharedStorage {
  alignas(128) cute::ArrayEngine<BFloat16, cute::cosize_v<SmemLayoutA>> activations;
  alignas(128) cute::ArrayEngine<BFloat16, cute::cosize_v<SmemLayoutH>> hadamard;
  alignas(128) cute::array_aligned<float, kTileM * kTileK> accumulators;
  typename cutlass::PipelineTmaAsync<kPipelineStages>::SharedStorage pipeline;
};

template <class SmemTensorH>
__device__ void initialize_hadamard_smem(SmemTensorH sH) {
  for (int linear = threadIdx.x; linear < kTileK * kTileK; linear += blockDim.x) {
    const int n = linear / kTileK;
    const int k = linear % kTileK;
    const bool same_half = (n / 32) == (k / 32);
    const float value = same_half ? static_cast<float>(hadamard_sign(k & 31, n & 31)) : 0.0f;
    sH(n, k) = BFloat16(value);
  }
}

template <class TmaLoadA, class TiledMma, class SmemLayoutA, class SmemLayoutH>
__global__ __launch_bounds__(kNumKernelThreads) void fused_rht_mxfp4_quant_hopper_kernel(
    const BFloat16* __restrict__ x,
    TmaLoadA tma_load_a,
    uint8_t* __restrict__ packed,
    uint8_t* __restrict__ scales,
    int64_t m_size,
    int64_t k_size,
    uint64_t seed,
    uint64_t philox_offset,
    TiledMma tiled_mma) {
  using namespace cute;
  using MainloopPipeline = cutlass::PipelineTmaAsync<kPipelineStages>;
  using PipelineState = cutlass::PipelineState<kPipelineStages>;
  using SharedStorage = HopperSharedStorage<SmemLayoutA, SmemLayoutH>;

  extern __shared__ char shared_memory[];
  SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(shared_memory);

  Tensor sA = make_tensor(make_smem_ptr(shared_storage.activations.begin()), SmemLayoutA{});
  Tensor sH = make_tensor(make_smem_ptr(shared_storage.hadamard.begin()), SmemLayoutH{});

  const int warp_idx = cutlass::canonical_warp_idx_sync();
  const int lane_predicate = elect_one_sync();
  const bool is_producer = warp_idx == kProducerWarp;
  const bool is_consumer = warp_idx >= 1 && warp_idx <= 4;

  typename MainloopPipeline::Params pipeline_params;
  pipeline_params.transaction_bytes = kTileM * kTileK * sizeof(BFloat16);
  pipeline_params.role = is_producer ? MainloopPipeline::ThreadCategory::Producer
                                     : (is_consumer ? MainloopPipeline::ThreadCategory::Consumer
                                                    : MainloopPipeline::ThreadCategory::NonParticipant);
  pipeline_params.is_leader = is_producer && lane_predicate;
  pipeline_params.num_consumers = kNumConsumerThreads;
  pipeline_params.num_producers = 1;
  pipeline_params.initializing_warp = 0;

  MainloopPipeline pipeline(shared_storage.pipeline, pipeline_params, Shape<_1, _1, _1>{});
  initialize_hadamard_smem(sH);
  cute::cluster_sync();

  Tensor mA = tma_load_a.get_tma_tensor(make_shape(static_cast<int>(m_size), static_cast<int>(k_size)));
  Tensor gA = local_tile(
      mA,
      make_shape(Int<kTileM>{}, Int<kTileK>{}),
      make_coord(static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.x)));

  Tensor sA_stage0 = sA(_, _, Int<0>{});
  auto [tAgA, tAsA] = tma_partition(tma_load_a, Int<0>{}, Layout<_1>{}, sA_stage0, gA);

  PipelineState write_state = cutlass::make_producer_start_state<MainloopPipeline>();
  PipelineState read_state;

  if (is_producer) {
    auto token = pipeline.producer_try_acquire(write_state);
    pipeline.producer_acquire(write_state, token);
    if (lane_predicate) {
      copy(tma_load_a.with(*pipeline.producer_get_barrier(write_state)), tAgA, tAsA);
    }
    ++write_state;
    pipeline.producer_tail(write_state);
  }

  if (is_consumer) {
    auto token = pipeline.consumer_try_wait(read_state);
    pipeline.consumer_wait(read_state, token);

    auto consumer_thread = threadIdx.x - 32;
    auto thr_mma = tiled_mma.get_thread_slice(consumer_thread);
    Tensor tCsA = thr_mma.partition_A(sA);
    Tensor tCsH = thr_mma.partition_B(sH);

    Tensor dummy_c = make_identity_tensor(make_shape(Int<kTileM>{}, Int<kTileK>{}));
    Tensor tCgC = thr_mma.partition_C(dummy_c);
    Tensor tCrC = thr_mma.make_fragment_C(tCgC);
    clear(tCrC);

    Tensor tCrA = thr_mma.make_fragment_A(tCsA);
    Tensor tCrH = thr_mma.make_fragment_B(tCsH);

    warpgroup_arrive();
    gemm(tiled_mma, tCrA(_, _, _, read_state.index()), tCrH, tCrC);
    warpgroup_commit_batch();
    warpgroup_wait<0>();

    CUTE_UNROLL
    for (int i = 0; i < size(tCrC); ++i) {
      auto coord = tCgC(i);
      const int local_m = static_cast<int>(get<0>(coord));
      const int local_n = static_cast<int>(get<1>(coord));
      if (local_m < kTileM && local_n < kTileK) {
        shared_storage.accumulators[local_m * kTileK + local_n] = static_cast<float>(tCrC(i));
      }
    }

    pipeline.consumer_release(read_state);
  }

  __syncthreads();

  if (is_consumer) {
    const int row_base = static_cast<int>(blockIdx.y) * kTileM;
    const int k_block64 = static_cast<int>(blockIdx.x);
    software_epilogue_accum_one_block32(
        shared_storage.accumulators.data(),
        packed,
        scales,
        row_base,
        k_block64,
        0,
        m_size,
        k_size,
        seed,
        philox_offset);
    software_epilogue_accum_one_block32(
        shared_storage.accumulators.data(),
        packed,
        scales,
        row_base,
        k_block64,
        1,
        m_size,
        k_size,
        seed,
        philox_offset);
  }
}

template <class T>
void launch_hopper_kernel(
    const torch::Tensor& x,
    torch::Tensor& packed,
    torch::Tensor& scales,
    uint64_t seed,
    uint64_t philox_offset,
    cudaStream_t stream) {
  using namespace cute;

  auto bM = Int<kTileM>{};
  auto bK = Int<kTileK>{};
  auto bP = Int<kPipelineStages>{};

  using SmemLayoutA = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom{}, make_shape(bM, bK, bP)));
  using SmemLayoutH = decltype(tile_to_shape(GMMA::Layout_MN_SW128_Atom{}, make_shape(bK, bK)));
  using SharedStorage = HopperSharedStorage<SmemLayoutA, SmemLayoutH>;

  auto m = static_cast<int>(x.size(0));
  auto k = static_cast<int>(x.size(1));
  auto dA = make_stride(k, Int<1>{});
  Tensor mA = make_tensor(
      reinterpret_cast<const BFloat16*>(x.data_ptr<at::BFloat16>()),
      make_shape(m, k),
      dA);

  auto sA = SmemLayoutA{}(_, _, Int<0>{});
  auto tma_load_a = make_tma_atom(SM90_TMA_LOAD{}, mA, sA, make_shape(bM, bK));
  auto tiled_mma = make_tiled_mma(SM90_64x64x16_F32BF16BF16_SS{});

  dim3 grid(static_cast<unsigned>(k / kTileK), static_cast<unsigned>((m + kTileM - 1) / kTileM), 1);
  dim3 block(kNumKernelThreads, 1, 1);
  const int smem_size = static_cast<int>(sizeof(SharedStorage));

  auto* kernel = &fused_rht_mxfp4_quant_hopper_kernel<
      decltype(tma_load_a),
      decltype(tiled_mma),
      SmemLayoutA,
      SmemLayoutH>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  kernel<<<grid, block, smem_size, stream>>>(
      reinterpret_cast<const BFloat16*>(x.data_ptr<at::BFloat16>()),
      tma_load_a,
      packed.data_ptr<uint8_t>(),
      scales.data_ptr<uint8_t>(),
      x.size(0),
      x.size(1),
      seed,
      philox_offset,
      tiled_mma);
}

#endif  // MXFP4_HAS_CUTE_SM90

void validate_input(const torch::Tensor& x) {
  TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must have dtype torch.bfloat16");
  TORCH_CHECK(x.dim() == 2, "x must be rank-2 with shape [M, K]");
  TORCH_CHECK(x.is_contiguous(), "x must be contiguous");
  TORCH_CHECK(x.size(1) % 64 == 0, "K must be divisible by 64");
}

}  // namespace

std::vector<torch::Tensor> fused_rht_mxfp4_quant_cuda(
    torch::Tensor x,
    uint64_t seed,
    uint64_t philox_offset) {
  validate_input(x);
  c10::cuda::CUDAGuard device_guard(x.device());

  const auto m = x.size(0);
  const auto k = x.size(1);
  auto packed = torch::empty({m, k / 2}, x.options().dtype(torch::kUInt8));
  auto scales = torch::empty({m, k / 32}, x.options().dtype(torch::kUInt8));

  if (m == 0) {
    return {packed, scales};
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

#if MXFP4_HAS_CUTE_SM90 && defined(CUTLASS_ARCH_MMA_SM90_SUPPORTED)
  launch_hopper_kernel<void>(x, packed, scales, seed, philox_offset, stream);
#else
  dim3 grid(static_cast<unsigned>(k / 32), static_cast<unsigned>(m), 1);
  dim3 block(32, 1, 1);
  fused_rht_mxfp4_quant_fallback_kernel<<<grid, block, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
      packed.data_ptr<uint8_t>(),
      scales.data_ptr<uint8_t>(),
      m,
      k,
      seed,
      philox_offset);
#endif

  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {packed, scales};
}
