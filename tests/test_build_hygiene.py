"""Verify the setuptools/CMake handoff without running a CUDA toolchain."""

import json
import os
from pathlib import Path
import runpy
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch.utils.cpp_extension as cpp_extension
from setuptools import Distribution


class BuildCacheTests(unittest.TestCase):
    def test_fingerprint_tracks_ops_includes_not_model_sources(self):
        module = Path(__file__).resolve().parents[1] / "fusionrt_comfy" / "_build_fingerprint.py"
        fingerprint = runpy.run_path(str(module))["source_fingerprint"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / "CMakeLists.txt").write_text(
                "add_library(fusionrt_ops STATIC src/linear.cu)\n"
                "if(FUSIONRT_BUILD_OPS_ONLY)\n  return()\nendif()\n"
                "add_library(fusionrt_model STATIC src/model.cpp)\n",
                encoding="ascii",
            )
            (source / "src").mkdir()
            (source / "src/linear.cu").write_text('#include "tile.cuh"\n', encoding="ascii")
            tile = source / "src/tile.cuh"
            tile.write_text("// ops header\n", encoding="ascii")
            before = fingerprint(source)

            (source / "src/model.cpp").write_text("// unrelated model\n", encoding="ascii")
            self.assertEqual(fingerprint(source), before)
            tile.write_text("// modified ops header\n", encoding="ascii")
            self.assertNotEqual(fingerprint(source), before)

    def test_source_switch_reuses_only_the_matching_cmake_cache_and_refreshes_binding(self):
        setup = Path(__file__).resolve().parents[1] / "setup.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = [root / name for name in ("checkout A", "checkout B")]
            for index, source in enumerate(sources):
                (source / "include" / "fusionrt").mkdir(parents=True)
                (source / "include" / "fusionrt" / "dit_ops.h").touch()
                (source / "CMakeLists.txt").write_text(f"project(fixture_{index} NONE)\n", encoding="utf-8")
            toolkit = root / "fake toolkit"
            (toolkit / "bin").mkdir(parents=True)
            (toolkit / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).touch()
            compiler = root / ("cl.exe" if os.name == "nt" else "c++")
            compiler.touch()
            with (
                patch.dict(os.environ, FUSIONRT_DIR=str(sources[0]),
                           FUSIONRT_CUDA_ARCHITECTURES="80-real", VSCMD_ARG_TGT_ARCH="x64"),
                patch.object(cpp_extension, "CUDA_HOME", str(toolkit)),
                patch.object(cpp_extension, "CUDAExtension"),
                patch("setuptools.setup"),
            ):
                cls = runpy.run_path(str(setup))["FusionRTBuildExtension"]
                cls.build_extensions.__globals__["ROOT"] = root
                build_dirs, headers = [], []

                def run_cmake(command, **_):
                    if "-B" in command:
                        build_dir = Path(command[command.index("-B") + 1])
                        build_dir.mkdir(parents=True, exist_ok=True)
                        build_dirs.append(build_dir)
                        if len(build_dirs) == 1:
                            (build_dir / "fusionrt_ops_cuda.txt").write_text(
                                "path with spaces/nvrtc.lib\nnvml.lib\n", encoding="utf-8")

                def version(command, **_):
                    return "14.2.0" if command[0] == str(compiler) else "release 13.4, V13.4.67"

                with (patch("subprocess.run", side_effect=run_cmake),
                      patch("subprocess.check_output", side_effect=version),
                      patch("shutil.which", side_effect=lambda name: str(compiler) if name in {"cl", "c++"} else None),
                      patch.object(cpp_extension.BuildExtension, "build_extensions")):
                    for source, arch in [(sources[0], "80-real"), (sources[1], "80-real"),
                                         (sources[0], "120-real"), (sources[0], "80-real")]:
                        cls.build_extensions.__globals__.update(FUSIONRT_DIR=source, CUDA_ARCHITECTURES=arch)
                        extension = SimpleNamespace(extra_objects=[], include_dirs=[], depends=[], libraries=[])
                        command = cls(Distribution(), use_ninja=False)
                        command.extensions = [extension]
                        command.build_extensions()
                        if len(build_dirs) == 1:
                            self.assertEqual(extension.extra_objects[1:], ["path with spaces/nvrtc.lib", "nvml.lib"])
                            self.assertFalse(extension.libraries)
                        else:
                            self.assertEqual(len(extension.extra_objects), 1)
                            self.assertEqual(extension.libraries, ["cuda", "cublas", "cublasLt"])
                        library, header = map(Path, extension.depends)
                        self.assertEqual(library.parent, build_dirs[-1])
                        self.assertEqual(header.parent, library.parent)
                        self.assertTrue(command.force)
                        headers.append(header.read_text(encoding="ascii"))
                        encoded = headers[-1].split("#define FUSIONRT_BUILD_MANIFEST ")[1].strip()
                        manifest = json.loads(json.loads(encoded))
                        self.assertEqual(manifest["cuda_architectures"], arch)
                        self.assertEqual(manifest["cuda_toolkit"], "13.4.67")

        self.assertEqual(build_dirs[0], build_dirs[3])
        self.assertEqual(len(set(build_dirs)), 3)
        self.assertEqual(headers[0], headers[3])
        self.assertNotEqual(headers[0], headers[1])
        self.assertTrue(all(str(root) not in header for header in headers))
