import hashlib
import json
import os
from pathlib import Path
import platform
import re
import runpy
import shlex
import shutil
import subprocess
import sys
import sysconfig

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


def build_identity(nvcc):
    cxx = shlex.split(os.environ.get("CXX", "cl" if WINDOWS else "c++"), posix=not WINDOWS)
    compiler = shutil.which(cxx[0].strip('"'))
    if compiler is None:
        raise RuntimeError("The host C++ compiler was not found. Activate the intended toolchain before building FusionRT.")
    cuda_banner = subprocess.check_output([str(nvcc), "--version"], text=True, errors="replace")
    cuda_release = re.search(r"\brelease ([\d.]+),\s*V([\d.]+)", cuda_banner)
    if cuda_release is None:
        raise RuntimeError("Could not identify the CUDA Toolkit version from nvcc --version")
    cxx_version = os.environ.get("VCToolsVersion", "") if WINDOWS else subprocess.check_output(
        [compiler, *cxx[1:], "--version"], text=True, errors="replace",
    ).splitlines()[0].strip()
    manifest = {
        "schema_version": "fusionrt.comfy_build.v1",
        "platform": f"{sys.platform}-{platform.machine()}",
        "python_abi": sysconfig.get_config_var("SOABI") or sys.implementation.cache_tag,
        "torch": str(torch.__version__),
        "torch_cuda": torch.version.cuda,
        "cxx11_abi": None if WINDOWS else int(torch.compiled_with_cxx11_abi()),
        "cuda_toolkit": cuda_release[2],
        "cuda_architectures": CUDA_ARCHITECTURES,
        "host_compiler": Path(compiler).name,
        "host_compiler_version": cxx_version,
    }
    def tool_path(path):
        binary = Path(path).resolve()
        stat = binary.stat()
        return str(binary), stat.st_size, stat.st_mtime_ns

    identity = {
        "manifest": manifest,
        "source_dir": os.path.normcase(FUSIONRT_DIR),
        "cuda_root": str(Path(CUDA_HOME).resolve()),
        "nvcc": tool_path(nvcc),
        "host_compiler": tool_path(compiler),
        "flags": {name: os.environ.get(name) for name in (
            "CC", "CXX", "CXXFLAGS", "CUDAFLAGS", "CUDAHOSTCXX", "CMAKE_TOOLCHAIN_FILE", "SDKROOT", "WindowsSDKVersion",
        )},
    }
    cache_key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    return cache_key, manifest


class FusionRTBuildExtension(BuildExtension):
    def build_extensions(self):
        if WINDOWS:
            if os.environ.get("VSCMD_ARG_TGT_ARCH") != "x64":
                raise RuntimeError("Run the build from an x64 Visual Studio Developer Command Prompt (vcvars64.bat)")
            os.environ.setdefault("DISTUTILS_USE_SDK", "1")

        nvcc = Path(CUDA_HOME) / "bin" / ("nvcc.exe" if WINDOWS else "nvcc")
        if not nvcc.is_file():
            raise RuntimeError("CUDA compiler not found under the configured CUDA Toolkit.")
        cache_key, manifest = build_identity(nvcc)
        build_dir = ROOT / "build" / "fusionrt-ops" / cache_key
        configure = [
            "cmake", "-S", str(FUSIONRT_DIR), "-B", str(build_dir), "-G", "Ninja",
            "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_CUDA_ARCHITECTURES={CUDA_ARCHITECTURES}",
            f"-DCMAKE_CUDA_COMPILER={nvcc}", f"-DCUDAToolkit_ROOT={CUDA_HOME}",
            "-DFUSIONRT_BUILD_OPS_ONLY=ON", "-DFUSIONRT_ENABLE_CUDA=ON", "-DFUSIONRT_ENABLE_VULKAN=OFF",
        ]
        if WINDOWS:
            configure.append("-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL")
        else:
            configure.append(f"-DFUSIONRT_GLIBCXX_USE_CXX11_ABI={manifest['cxx11_abi']}")
        fingerprint = _fingerprint["source_fingerprint"](FUSIONRT_DIR)
        cuda_files = build_dir / "fusionrt_ops_cuda.txt"
        # The same build directory can be reused after switching to an older checkout.
        cuda_files.unlink(missing_ok=True)
        subprocess.run(configure, check=True)

        build_env = os.environ.copy()
        build_env.setdefault("CMAKE_BUILD_PARALLEL_LEVEL", "3")
        subprocess.run(
            ["cmake", "--build", str(build_dir), "--target", "fusionrt_ops"],
            check=True, env=build_env,
        )

        if _fingerprint["source_fingerprint"](FUSIONRT_DIR) != fingerprint:
            raise RuntimeError("FusionRT sources changed during the build. Run build_ext again.")
        header = build_dir / "fusionrt_build_fingerprint.h"
        manifest_text = json.dumps({**manifest, "fusionrt_sources": fingerprint}, sort_keys=True)
        header_content = (
            f"#define FUSIONRT_BUILD_FINGERPRINT {json.dumps(fingerprint)}\n"
            f"#define FUSIONRT_BUILD_MANIFEST {json.dumps(manifest_text)}\n"
        ).encode("ascii")
        if not header.is_file() or header.read_bytes() != header_content:
            header.write_bytes(header_content)

        library = build_dir / ("fusionrt_ops.lib" if WINDOWS else "libfusionrt_ops.a")
        for extension in self.extensions:
            extension.extra_objects.append(str(library))
            if cuda_files.is_file():
                extension.extra_objects.extend(cuda_files.read_text(encoding="utf-8").splitlines())
            else:
                extension.libraries.extend(["cuda", "cublas", "cublasLt"])
            extension.include_dirs.append(str(build_dir))
            extension.depends.extend((str(library), str(header)))
        # The output module has a stable import name even when returning to an older cache.
        # Rebuild the one binding translation unit while retaining Ninja's incremental archive.
        if self.build_temp:
            self.build_temp = str(Path(self.build_temp) / cache_key)
        self.force = True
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
        define_macros=ARCH_MACROS,
        extra_compile_args={"cxx": ["/std:c++20", "/MD", "/utf-8"] if WINDOWS else ["-std=c++20"]},
    )],
    cmdclass={"build_ext": FusionRTBuildExtension.with_options(use_ninja=False)},
)
