import hashlib
import os
from pathlib import Path
import re
import runpy
import shlex
import subprocess
import sys

from setuptools import setup
import torch
import torch.utils.cpp_extension as _cpp_ext
from torch.utils.cpp_extension import CUDA_HOME, BuildExtension, CUDAExtension


ROOT = Path(__file__).resolve().parent
# Read the helper without importing the ComfyUI plugin into the build process.
_fingerprint = runpy.run_path(str(ROOT / "fusionrt_comfy" / "_build_fingerprint.py"))
FUSIONRT_DIR = _fingerprint["fusionrt_source_dir"]()
WINDOWS = os.name == "nt"
if WINDOWS and len(getattr(_cpp_ext, "SUBPROCESS_DECODE_ARGS", ())) == 1:
    # Localized MSVC banners can emit non-UTF8 bytes under UTF-8 Windows code pages.
    _cpp_ext.SUBPROCESS_DECODE_ARGS = (_cpp_ext.SUBPROCESS_DECODE_ARGS[0], "replace")


def cuda_architectures(spec):
    if spec == "native":
        targets = {major * 10 + minor for major, minor in (
            torch.cuda.get_device_capability(device) for device in range(torch.cuda.device_count())
        ) if major >= 8}
        if not targets:
            raise RuntimeError("FusionRT MMQ kernels require sm_80+. No supported CUDA GPU is visible; "
                               "set FUSIONRT_CUDA_ARCHITECTURES explicitly for a cross-build.")
        # CMake's native mode emits cubins only. Resolve the exact same kind of
        # targets here so CMake and the runtime device check use one list.
        spec = ";".join(f"{sm}-real" for sm in sorted(targets))
    real, virtual = set(), set()
    for target in spec.split(";"):
        match = re.fullmatch(r"([0-9]{1,3})(?:-(real|virtual))?", target)
        if match is None:
            raise RuntimeError("FUSIONRT_CUDA_ARCHITECTURES must be native or a semicolon-separated "
                               "list of CUDA architectures such as 80;89-real;120-virtual.")
        sm, kind = int(match[1]), match[2]
        if sm < 80:
            raise RuntimeError(f"FusionRT MMQ kernels require sm_80+ (got sm_{sm}).")
        if kind != "virtual":
            real.add(sm)
        if kind != "real":
            virtual.add(sm)
    macros = [(name, "{" + ",".join(map(str, sorted(targets))) + "}") for name, targets in (
        ("FUSIONRT_CUDA_REAL_SMS", real), ("FUSIONRT_CUDA_PTX_SMS", virtual)
    )]
    return spec, macros


def cuda_driver_stub_dirs():
    if not sys.platform.startswith("linux"):
        return []
    toolkit = Path(CUDA_HOME)
    lib_dirs = [toolkit / "lib64", toolkit / "lib"]
    stub_dirs = [directory / "stubs" for directory in lib_dirs if (directory / "stubs" / "libcuda.so").is_file()]
    if not stub_dirs or any((directory / "libcuda.so").is_file() for directory in lib_dirs):
        return []
    compiler = shlex.split(os.environ.get("CXX", "c++"))
    result = subprocess.run([*compiler, "-print-file-name=libcuda.so"], capture_output=True, text=True, check=False)
    if result.returncode == 0 and Path(result.stdout.strip()).is_file():
        return []
    # Link against the toolkit stub only. Runtime resolution must use the installed driver.
    return [str(stub_dirs[0])]


class FusionRTBuildExtension(BuildExtension):
    def build_extensions(self):
        if WINDOWS:
            if os.environ.get("VSCMD_ARG_TGT_ARCH") != "x64":
                raise RuntimeError("Run the build from an x64 Visual Studio Developer Command Prompt (vcvars64.bat)")
            os.environ.setdefault("DISTUTILS_USE_SDK", "1")

        cache_key = hashlib.sha256(os.fsencode(os.path.normcase(FUSIONRT_DIR))).hexdigest()[:16]
        cache_root = ROOT / "build" / "fusionrt-ops"
        build_dir = cache_root / cache_key
        nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if WINDOWS else "nvcc")
        if not nvcc.is_file():
            raise RuntimeError("CUDA compiler not found under the configured CUDA Toolkit.")
        configure = [
            "cmake", "-S", str(FUSIONRT_DIR), "-B", str(build_dir), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={CUDA_ARCHITECTURES}",
            f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCUDAToolkit_ROOT={CUDA_HOME}",
            "-DFUSIONRT_BUILD_OPS_ONLY=ON", "-DFUSIONRT_ENABLE_CUDA=ON",
        ]
        if WINDOWS:
            configure.append("-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL")
        fingerprint = _fingerprint["source_fingerprint"](FUSIONRT_DIR)
        subprocess.run(configure, check=True)

        build_env = os.environ.copy()
        build_env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "3")
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "fusionrt_ops"],
            check=True, env=build_env,
        )

        if _fingerprint["source_fingerprint"](FUSIONRT_DIR) != fingerprint:
            raise RuntimeError("FusionRT sources changed during the build. Run build_ext again.")
        # The binding's output path is shared across CMake caches. Update its
        # dependency even when switching back to an older, already-built archive.
        header = cache_root / "fusionrt_build_fingerprint.h"
        header_content = (
            f'// CMake cache: {cache_key}\n#define FUSIONRT_BUILD_FINGERPRINT "{fingerprint}"\n'
        ).encode("ascii")
        if not header.is_file() or header.read_bytes() != header_content:
            header.write_bytes(header_content)

        library = build_dir / ("fusionrt_ops.lib" if WINDOWS else "libfusionrt_ops.a")
        for extension in self.extensions:
            extension.extra_objects.append(str(library))
            extension.include_dirs.append(str(cache_root))
            extension.depends.extend((str(library), str(header)))
        super().build_extensions()


if not all((FUSIONRT_DIR / path).is_file() for path in ("CMakeLists.txt", "include/fusionrt/dit_ops.h")):
    raise RuntimeError("Set FUSIONRT_DIR to a compatible FusionRT checkout containing CMakeLists.txt "
                       "and include/fusionrt/dit_ops.h.")
if CUDA_HOME is None:
    raise RuntimeError("Build with the host's CUDA-enabled PyTorch and set CUDA_PATH or CUDA_HOME to the CUDA Toolkit")
CUDA_ARCHITECTURES, ARCH_MACROS = cuda_architectures(os.environ.get("FUSIONRT_CUDA_ARCHITECTURES", "native"))

setup(
    ext_modules=[CUDAExtension(
        name="fusionrt_comfy._C",
        sources=["csrc/fusionrt_ops_ext.cpp"],
        include_dirs=[str(FUSIONRT_DIR / "include")],
        library_dirs=cuda_driver_stub_dirs(),
        libraries=["cuda", "cublas", "cublasLt"],
        define_macros=ARCH_MACROS,
        extra_compile_args={"cxx": ["/std:c++20", "/MD", "/utf-8"] if WINDOWS else ["-std=c++20"]},
    )],
    cmdclass={"build_ext": FusionRTBuildExtension.with_options(use_ninja=False)},
)
