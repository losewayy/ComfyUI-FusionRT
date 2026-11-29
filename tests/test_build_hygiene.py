"""Verify the setuptools/CMake handoff without running a CUDA toolchain."""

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
    def test_source_switch_reuses_only_the_matching_cmake_cache_and_refreshes_binding(self):
        setup = Path(__file__).resolve().parents[1] / "setup.py"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = [root / name for name in ("checkout A", "checkout B")]
            for source in sources:
                (source / "include" / "fusionrt").mkdir(parents=True)
                (source / "include" / "fusionrt" / "dit_ops.h").touch()
                (source / "CMakeLists.txt").write_text("project(fixture NONE)\n", encoding="utf-8")
            toolkit = root / "fake toolkit"
            (toolkit / "bin").mkdir(parents=True)
            (toolkit / "bin" / ("nvcc.exe" if os.name == "nt" else "nvcc")).touch()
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

                with patch("subprocess.run", side_effect=run_cmake), patch.object(cpp_extension.BuildExtension, "build_extensions"):
                    for source in (*sources, sources[0]):
                        cls.build_extensions.__globals__["FUSIONRT_DIR"] = source
                        extension = SimpleNamespace(extra_objects=[], include_dirs=[], depends=[])
                        command = cls(Distribution(), use_ninja=False)
                        command.extensions = [extension]
                        command.build_extensions()
                        library, header = map(Path, extension.depends)
                        self.assertEqual(library.parent, build_dirs[-1])
                        headers.append(header.read_text(encoding="ascii"))

        self.assertEqual(build_dirs[0], build_dirs[2])
        self.assertNotEqual(build_dirs[0], build_dirs[1])
        self.assertEqual(headers[0], headers[2])
        self.assertNotEqual(headers[0], headers[1])
        self.assertTrue(all(str(root) not in header for header in headers))
