#include <torch/extension.h>

#include <cstdint>
#include <vector>


std::vector<torch::Tensor> fused_rht_mxfp4_quant_cuda(
    torch::Tensor x,
    uint64_t seed,
    uint64_t philox_offset);


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.doc() = "Fused RHT + MXFP4 quantization kernels for Hopper";
  m.def(
      "fused_rht_mxfp4_quant",
      &fused_rht_mxfp4_quant_cuda,
      pybind11::arg("x"),
      pybind11::arg("seed") = uint64_t{0},
      pybind11::arg("philox_offset") = uint64_t{0},
      "Quantize a contiguous BF16 [M, K] CUDA tensor to packed MXFP4.");
}
