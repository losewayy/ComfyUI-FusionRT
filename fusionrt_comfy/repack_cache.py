"""Optional local cache of transformed GGUF weight bytes."""

import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import struct
from contextlib import contextmanager, suppress
from uuid import uuid4


_LOG = logging.getLogger(__name__)
_FORMAT = b"FRTREPK1"
_HEADER = struct.Struct("<8s32sQ32s")
_ENTRY_NAME = re.compile(r"[0-9a-f]{64}\.packed\Z")
_TEMP_NAME = re.compile(r"[0-9a-f]{64}\.[0-9a-f]{32}\.part\Z")
_MIB = 1024**2


class RepackCache:
    def __init__(self, directory, max_bytes, codec_fingerprint, build_manifest=None):
        self.directory = Path(directory) / "fusionrt-repack-v1"
        self.max_bytes = max_bytes
        self.codec_identity = (codec_fingerprint, build_manifest)

    @classmethod
    def from_environment(cls, get_codec_fingerprint, get_build_manifest=None):
        directory = os.environ.get("FUSIONRT_REPACK_CACHE_DIR")
        if not directory:
            return None
        limit = os.environ.get("FUSIONRT_REPACK_CACHE_MIB", "8192")
        try:
            max_bytes = int(limit) * _MIB
            if max_bytes <= 0:
                raise ValueError
        except ValueError:
            _LOG.warning("Repack cache disabled. Set FUSIONRT_REPACK_CACHE_MIB to a positive integer.")
            return None
        codec_fingerprint = get_codec_fingerprint()
        if not codec_fingerprint:
            _LOG.warning("Repack cache disabled because the FusionRT codec build fingerprint is unavailable.")
            return None
        try:
            build_manifest = get_build_manifest() if get_build_manifest is not None else None
            return cls(Path(directory).expanduser(), max_bytes, codec_fingerprint, build_manifest)
        except (OSError, RuntimeError, TypeError, ValueError):
            _LOG.warning("Repack cache disabled because its directory or native build manifest is invalid.")
            return None

    def key(self, raw, source, target, rows, columns):
        recipe = json.dumps([*self.codec_identity, source, target, rows, columns],
                            separators=(",", ":"), sort_keys=True)
        digest = hashlib.sha256(_FORMAT + recipe.encode("utf-8") + b"\0")
        digest.update(raw)
        return digest.digest()

    @contextmanager
    def _lock(self):
        # This file is never replaced. Closing the handle releases its lock,
        # including when a process exits before it publishes an entry.
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with (self.directory / ".lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield

    def _path(self, key):
        return self.directory / f"{key.hex()}.packed"

    def read(self, key, expected_bytes):
        if _HEADER.size + expected_bytes > self.max_bytes:
            return None, "quota"
        path = self._path(key)
        try:
            with self._lock():
                try:
                    mode = path.lstat().st_mode
                except FileNotFoundError:
                    return None, "miss"
                if not stat.S_ISREG(mode):
                    return None, "unavailable"
                with path.open("rb") as file:
                    header = file.read(_HEADER.size)
                    valid = len(header) == _HEADER.size and os.fstat(file.fileno()).st_size == _HEADER.size + expected_bytes
                    if valid:
                        magic, cached_key, size, checksum = _HEADER.unpack(header)
                        valid = (magic, cached_key, size) == (_FORMAT, key, expected_bytes)
                    if valid:
                        payload = bytearray(expected_bytes)
                        valid = file.readinto(payload) == expected_bytes and hashlib.sha256(payload).digest() == checksum
                if not valid:
                    with suppress(OSError):
                        path.unlink()
                    return None, "corrupt"
                with suppress(OSError):
                    os.utime(path)
                return payload, "hit"
        except (OSError, MemoryError):
            return None, "unavailable"

    def _reserve(self, new_bytes):
        if new_bytes > self.max_bytes:
            return False
        total = 0
        entries = []
        for path in self.directory.iterdir():
            temporary = _TEMP_NAME.fullmatch(path.name)
            if not temporary and not _ENTRY_NAME.fullmatch(path.name):
                continue
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                continue
            if temporary:
                # A temporary file cannot belong to an active writer while
                # we hold the directory lock.
                try:
                    path.unlink()
                    continue
                except OSError:
                    pass
            else:
                entries.append((info.st_mtime_ns, path, info.st_size))
            total += info.st_size
        free = shutil.disk_usage(self.directory).free
        for _, path, size in sorted(entries):
            if total + new_bytes <= self.max_bytes and free >= new_bytes:
                break
            try:
                path.unlink()
            except OSError:
                continue
            total -= size
            free += size
        return total + new_bytes <= self.max_bytes and shutil.disk_usage(self.directory).free >= new_bytes

    def write(self, key, payload):
        path = self._path(key)
        size = len(payload)
        try:
            with self._lock():
                if path.exists() or path.is_symlink():
                    return "exists"
                # Hold the lock until the temporary file is committed or
                # removed, so other processes include its entire reservation.
                if not self._reserve(_HEADER.size + size):
                    return "quota"
                checksum = hashlib.sha256(payload).digest()
                temporary = self.directory / f"{key.hex()}.{uuid4().hex}.part"
                file = temporary.open("xb")
                try:
                    with file:
                        file.write(_HEADER.pack(_FORMAT, key, size, checksum))
                        file.write(payload)
                        file.flush()
                        os.fsync(file.fileno())
                    os.replace(temporary, path)
                finally:
                    with suppress(OSError):
                        temporary.unlink()
                return "stored"
        except OSError:
            return "unavailable"
