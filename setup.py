import os
from pathlib import Path
import subprocess

from setuptools import setup
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent
FUSIONRT_DIR = Path(os.environ.get("FUSIONRT_DIR", ROOT.parent / "fusionrt")).resolve()
WINDOWS = os.name == "nt"


class FusionRTBuildExtension(BuildExtension):
    def build_extensions(self):
        if not (FUSIONRT_DIR / "CMakeLists.txt").is_file():
            raise RuntimeError(f"Set FUSIONRT_DIR to the FusionRT source tree (looked in {FUSIONRT_DIR})")
        if WINDOWS:
            if os.environ.get("VSCMD_ARG_TGT_ARCH") != "x64":
                raise RuntimeError("Run the build from an x64 Visual Studio Developer Command Prompt (vcvars64.bat)")
            os.environ.setdefault("DISTUTILS_USE_SDK", "1")

        build_dir = ROOT / "build" / "fusionrt-ops"
        arch = os.environ.get("FUSIONRT_CUDA_ARCHITECTURES", "120")
        nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if WINDOWS else "nvcc")
        if not nvcc.is_file():
            raise RuntimeError(f"CUDA compiler not found at {nvcc}")
        configure = [
            "cmake", "-S", str(FUSIONRT_DIR), "-B", str(build_dir), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={arch}",
            f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCUDAToolkit_ROOT={CUDA_HOME}",
            "-DFUSIONRT_BUILD_OPS_ONLY=ON", "-DFUSIONRT_ENABLE_CUDA=ON",
        ]
        if WINDOWS:
            configure.append("-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL")
        subprocess.run(configure, check=True)

        build_env = os.environ.copy()
        build_env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "3")
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "fusionrt_ops"],
            check=True, env=build_env,
        )

        library = build_dir / ("fusionrt_ops.lib" if WINDOWS else "libfusionrt_ops.a")
        for extension in self.extensions:
            extension.extra_objects.append(str(library))
            extension.depends.append(str(library))
        super().build_extensions()


if CUDA_HOME is None:
    raise RuntimeError("Build with the host's CUDA-enabled PyTorch and set CUDA_PATH or CUDA_HOME to the CUDA Toolkit")

setup(
    ext_modules=[CUDAExtension(
        name="fusionrt_comfy._C",
        sources=["csrc/fusionrt_ops_ext.cpp"],
        include_dirs=[str(FUSIONRT_DIR / "include")],
        libraries=["cuda", "cublas", "cublasLt"],
        extra_compile_args={"cxx": ["/std:c++20", "/MD", "/utf-8"] if WINDOWS else ["-std=c++20"]},
    )],
    cmdclass={"build_ext": FusionRTBuildExtension.with_options(use_ninja=False)},
)
