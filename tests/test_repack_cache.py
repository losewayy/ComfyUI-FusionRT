"""Exercise the optional repack cache without loading ComfyUI or Torch."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


CACHE_PATH = Path(__file__).resolve().parents[1] / "fusionrt_comfy" / "repack_cache.py"
SPEC = importlib.util.spec_from_file_location("repack_cache", CACHE_PATH)
cache_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache_module)


class RepackCacheTests(unittest.TestCase):
    def setUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.cache = cache_module.RepackCache(root, 4096, "codec-main")
        self.source = b"source packed weight"
        self.payload = b"repacked weight"
        self.key = self.cache.key(self.source, "Q4_K", "Q4_KA", 2, 256)

    def test_opt_in_and_limit(self):
        def fingerprint():
            return "codec-main"

        def unexpected():
            self.fail("Disabled cache reads native build metadata")

        def invalid_manifest():
            raise ValueError("Invalid manifest")

        with patch.dict(os.environ, {"FUSIONRT_REPACK_CACHE_DIR": ""}):
            self.assertIsNone(self.cache.from_environment(unexpected, unexpected))
        with patch.dict(os.environ, {
            "FUSIONRT_REPACK_CACHE_DIR": str(self.cache.directory.parent), "FUSIONRT_REPACK_CACHE_MIB": "2",
        }):
            enabled = self.cache.from_environment(fingerprint, lambda: {"cuda": "13.0"})
            self.assertEqual(enabled.directory, self.cache.directory)
            self.assertEqual(enabled.max_bytes, 2 * 1024**2)
            self.assertEqual(enabled.codec_identity, ("codec-main", {"cuda": "13.0"}))
            self.assertEqual(self.cache.from_environment(fingerprint).codec_identity, ("codec-main", None))
            with self.assertLogs(cache_module.__name__, "WARNING"):
                self.assertIsNone(self.cache.from_environment(lambda: None))
            with self.assertLogs(cache_module.__name__, "WARNING"):
                self.assertIsNone(self.cache.from_environment(fingerprint, invalid_manifest))
            os.environ["FUSIONRT_REPACK_CACHE_MIB"] = "0"
            with self.assertLogs(cache_module.__name__, "WARNING"):
                self.assertIsNone(self.cache.from_environment(fingerprint))

    def test_key_covers_source_bytes_layout_geometry_and_codec(self):
        self.assertEqual(self.key, self.cache.key(memoryview(self.source), "Q4_K", "Q4_KA", 2, 256))
        for recipe in (
            (self.source + b"x", "Q4_K", "Q4_KA", 2, 256),
            (self.source, "Q5_K", "Q4_KA", 2, 256),
            (self.source, "Q4_K", "Q5_KA", 2, 256),
            (self.source, "Q4_K", "Q4_KA", 3, 256),
            (self.source, "Q4_K", "Q4_KA", 2, 512),
        ):
            self.assertNotEqual(self.key, self.cache.key(*recipe))
        other = cache_module.RepackCache(self.cache.directory.parent, self.cache.max_bytes, "codec-next")
        self.assertNotEqual(self.key, other.key(self.source, "Q4_K", "Q4_KA", 2, 256))

    def test_build_architectures_and_toolchain_are_part_of_the_key(self):
        def key(manifest):
            cache = cache_module.RepackCache(self.cache.directory.parent, 4096, "codec-main", manifest)
            return cache.key(self.source, "Q4_K", "Q4_KA", 2, 256)

        current = key({"cuda": "13.0", "compiler": "msvc", "arch": "120-real"})
        self.assertEqual(current, key({"arch": "120-real", "compiler": "msvc", "cuda": "13.0"}))
        self.assertNotEqual(current, key({"arch": "89-real", "compiler": "msvc", "cuda": "13.0"}))
        self.assertNotEqual(current, key({"arch": "120-real", "compiler": "gcc", "cuda": "13.0"}))
        self.assertNotEqual(current, self.key)

    def test_roundtrip_and_corruption_recovery(self):
        size = len(self.payload)
        self.assertEqual(self.cache.read(self.key, size), (None, "miss"))
        self.assertEqual(self.cache.write(self.key, self.payload), "stored")
        self.assertEqual(self.cache.read(self.key, size), (self.payload, "hit"))
        path = self.cache._path(self.key)
        original = path.read_bytes()
        for corrupt in (original[:-1], original[:-1] + b"!", b"X" + original[1:]):
            with self.subTest(corrupt=corrupt):
                path.write_bytes(corrupt)
                self.assertEqual(self.cache.read(self.key, size), (None, "corrupt"))
                self.assertFalse(path.exists())
                self.assertEqual(self.cache.write(self.key, self.payload), "stored")
                self.assertEqual(self.cache.read(self.key, size), (self.payload, "hit"))

    def test_quota_evicts_oldest_and_cleans_abandoned_temporaries(self):
        size = cache_module._HEADER.size + len(self.payload)
        self.cache.max_bytes = 2 * size
        keys = [self.cache.key(bytes([i]), "Q4_K", "Q4_KA", 2, 256) for i in range(3)]
        for i, key in enumerate(keys[:2], 1):
            self.assertEqual(self.cache.write(key, self.payload), "stored")
            os.utime(self.cache._path(key), (i, i))
        abandoned = self.cache.directory / f"{self.key.hex()}.{'a' * 32}.part"
        abandoned.write_bytes(b"incomplete")
        unrelated = self.cache.directory / "notes.txt"
        unrelated.write_bytes(b"keep")
        self.assertEqual(self.cache.write(keys[2], self.payload), "stored")
        self.assertFalse(abandoned.exists())
        self.assertFalse(self.cache._path(keys[0]).exists())
        self.assertEqual(unrelated.read_bytes(), b"keep")
        self.assertEqual(sum(path.stat().st_size for path in self.cache.directory.glob("*.packed")), 2 * size)
        self.assertEqual(self.cache.write(self.key, bytes(2 * size)), "quota")

    def test_failed_publication_leaves_no_partial_entry(self):
        with patch.object(cache_module.os, "replace", side_effect=OSError("simulated publish failure")):
            self.assertEqual(self.cache.write(self.key, self.payload), "unavailable")
        self.assertFalse(self.cache._path(self.key).exists())
        self.assertFalse(list(self.cache.directory.glob("*.part")))
        self.assertEqual(self.cache.write(self.key, self.payload), "stored")

    def test_quota_counts_temporary_file_that_cannot_be_removed(self):
        self.cache.max_bytes = cache_module._HEADER.size + len(self.payload)
        with self.cache._lock():
            temporary = self.cache.directory / f"{self.key.hex()}.{'b' * 32}.part"
            temporary.write_bytes(b"locked")
        with patch.object(cache_module.Path, "unlink", side_effect=PermissionError):
            self.assertEqual(self.cache.write(self.key, self.payload), "quota")
        self.assertEqual(list(self.cache.directory.glob("*.part")), [temporary])
        self.assertFalse(self.cache._path(self.key).exists())

    def test_lower_quota_prunes_on_publish(self):
        size = cache_module._HEADER.size + len(self.payload)
        second = self.cache.key(b"second", "Q4_K", "Q4_KA", 2, 256)
        third = self.cache.key(b"third", "Q4_K", "Q4_KA", 2, 256)
        for key in (self.key, second):
            self.assertEqual(self.cache.write(key, self.payload), "stored")
        smaller = cache_module.RepackCache(self.cache.directory.parent, size, "codec-main")
        self.assertEqual(smaller.read(self.key, len(self.payload)), (self.payload, "hit"))
        self.assertEqual(len(list(smaller.directory.glob("*.packed"))), 2)
        self.assertEqual(smaller.write(third, self.payload), "stored")
        self.assertEqual(list(smaller.directory.glob("*.packed")), [smaller._path(third)])

    def test_concurrent_process_skips_locked_directory_then_retries(self):
        script = """
import importlib.util
import sys
spec = importlib.util.spec_from_file_location("repack_cache", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
cache = module.RepackCache(sys.argv[2], 4096, "codec-main")
key = bytes.fromhex(sys.argv[3])
payload = sys.argv[4].encode()
print(cache.read(key, len(payload))[1], cache.write(key, payload))
"""
        args = [sys.executable, "-B", "-c", script, str(CACHE_PATH), str(self.cache.directory.parent),
                self.key.hex(), self.payload.decode()]
        with self.cache._lock():
            busy = subprocess.run(args, check=True, capture_output=True, text=True, timeout=10)
            self.assertEqual(busy.stdout.strip(), "unavailable unavailable")
            self.assertFalse(self.cache._path(self.key).exists())
        available = subprocess.run(args, check=True, capture_output=True, text=True, timeout=10)
        self.assertEqual(available.stdout.strip(), "miss stored")
        self.assertEqual(self.cache.read(self.key, len(self.payload)), (self.payload, "hit"))


if __name__ == "__main__":
    unittest.main()
