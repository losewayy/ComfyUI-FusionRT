"""Build and runtime use the same fingerprint for the FusionRT source checkout."""

import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess


_OPS_RETURN = re.compile(rb"(?m)^\s*if\(FUSIONRT_BUILD_OPS_ONLY\s*\)")
_OPS_SOURCE = re.compile(rb"\bsrc/[\w./-]+\.(?:cpp|cu|cuh|h)\b")
_LOCAL_INCLUDE = re.compile(rb'^\s*#\s*include\s*[<"]([^>"\r\n]+)[>"]', re.MULTILINE)
_BRIDGE_HEADERS = ("cost_model.h", "dit_ops.h", "nvfp4_ops.h", "ops.h", "repack.h", "tensor.h", "weight_codec.h")


def fusionrt_source_dir() -> Path:
    default = Path(__file__).resolve().parents[2] / "fusionrt"
    return Path(os.environ.get("FUSIONRT_DIR", default)).resolve()


def source_fingerprint(source_dir: Path) -> str:
    source_dir = source_dir.resolve()
    head = "unknown"
    git = shutil.which("git.exe" if os.name == "nt" else "git")
    if git and (source_dir / ".git").exists():
        result = subprocess.run([git, "-C", str(source_dir), "rev-parse", "--verify", "HEAD"],
                                capture_output=True, check=False)
        if result.returncode == 0:
            head = result.stdout.decode("ascii").strip()

    # Only the standalone target is linked. Follow its local includes rather
    # than reading the rest of a checkout that may be edited independently.
    cmake = source_dir / "CMakeLists.txt"
    cmake_bytes = cmake.read_bytes()
    ops_config = _OPS_RETURN.split(cmake_bytes, maxsplit=1)[0]
    pending = [source_dir / path.decode("utf-8") for path in _OPS_SOURCE.findall(ops_config)]
    pending.extend(source_dir / "include" / "fusionrt" / name for name in _BRIDGE_HEADERS)
    inputs = {cmake: hashlib.sha256(cmake_bytes).digest()}
    while pending:
        path = pending.pop().resolve()
        if path in inputs or not path.is_relative_to(source_dir) or not path.is_file():
            continue
        contents = path.read_bytes()
        inputs[path] = hashlib.sha256(contents).digest()
        for raw_include in _LOCAL_INCLUDE.findall(contents):
            include = raw_include.decode("utf-8")
            for parent in (path.parent, source_dir / "include"):
                candidate = (parent / include).resolve()
                if candidate.is_relative_to(source_dir) and candidate.is_file():
                    pending.append(candidate)
                    break

    digest = hashlib.sha256()
    for path in sorted(inputs):
        digest.update(path.relative_to(source_dir).as_posix().encode("utf-8") + b"\0")
        digest.update(inputs[path])
    return f"git={head} sha256={digest.hexdigest()}"
