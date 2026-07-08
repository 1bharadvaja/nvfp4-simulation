import os
import sys
from pathlib import Path

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


ROOT = Path(__file__).resolve().parent


def cutlass_include_dirs():
    include_dirs = []
    cutlass_root = os.environ.get("CUTLASS_DIR") or os.environ.get("CUTLASS_PATH")
    if cutlass_root:
        root = Path(cutlass_root).expanduser().resolve()
        include_dirs.extend([str(root / "include"), str(root / "tools" / "util" / "include")])
    return include_dirs


os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")

BUILD_COMMANDS = {"build", "build_ext", "develop", "install", "bdist_wheel"}
building_extension = any(arg in BUILD_COMMANDS for arg in sys.argv[1:])
if CUDA_HOME is None and building_extension:
    raise RuntimeError(
        "CUDA_HOME is not set. Building mxfp4 requires a CUDA 12.x toolkit "
        "with Hopper sm_90a compiler support."
    )

ext_modules = []
cmdclass = {}
if CUDA_HOME is not None:
    ext_modules.append(
        CUDAExtension(
            name="mxfp4_cuda",
            sources=[
                str(ROOT / "csrc" / "bindings.cpp"),
                str(ROOT / "csrc" / "mxfp4_fused_quant.cu"),
            ],
            include_dirs=cutlass_include_dirs(),
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17", "-Wall", "-Wextra"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "--expt-relaxed-constexpr",
                    "--expt-extended-lambda",
                    "-lineinfo",
                    "-gencode=arch=compute_90a,code=sm_90a",
                    "-U__CUDA_NO_HALF_OPERATORS__",
                    "-U__CUDA_NO_HALF_CONVERSIONS__",
                    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
                ],
            },
        )
    )
    cmdclass["build_ext"] = BuildExtension.with_options(no_python_abi_suffix=True)

setup(
    name="mxfp4",
    version="0.1.0",
    packages=["mxfp4"],
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
