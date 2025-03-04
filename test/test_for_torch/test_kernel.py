from quark.torch.kernel.hw_emulation.extensions import compile_kernel
from quark.shares.utils.testing_utils import require_torch_hip, require_torch_cuda, require_linux
from torch.utils.cpp_extension import _get_build_directory
import re
import subprocess
import os

def detect_architecture_from_binary(binary_path: str):
    try:
        result = subprocess.run("/opt/rocm/lib/llvm/bin/llvm-objdump --full-contents " + binary_path + " | grep gfx",
                                shell=True,
                                capture_output=True,
                                text=True)
        return set(re.findall(r'gfx\d+[a-zA-Z]+', result.stdout.strip()))
    except Exception as e:
        print(f"Error processing {binary_path}: {e}")
        return set()

@require_torch_cuda
@require_torch_hip
@require_linux
def test_compile_kernel_rocm():
    os.environ.pop('PYTORCH_ROCM_ARCH', None)
    is_cuda_runtime = 0
    extra_cuda_cflags = ["-DIS_CUDA_RUNTIME=" + str(is_cuda_runtime)]
    extra_cflags = ["-DIS_CUDA_RUNTIME=" + str(is_cuda_runtime)]
    extra_cuda_cflags.extend(["-O2"])
    kernel_name = "test_kernel_ext"

    compile_kernel(kernel_name, None, extra_cuda_cflags, extra_cflags)

    compile_dir = _get_build_directory(kernel_name, False)
    detected_architectures = set()
    regex = re.compile(r'--offload-arch=(\w+)')
    with open(compile_dir + "/build.ninja", 'r') as file:
        detected_architectures = {match for line in file for match in regex.findall(line)}
    binary_architectures = detect_architecture_from_binary(compile_dir + "/*.so")

    assert binary_architectures == detected_architectures, "Kernels are compiled for more than just the user architectures!"
