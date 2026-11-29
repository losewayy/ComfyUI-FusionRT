"""Build and runtime use the same fingerprint for the FusionRT source checkout."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess


def fusionrt_source_dir() -> Path:
    default = Path(__file__).resolve().parents[2] / "fusionrt"
    return Path(os.environ.get("FUSIONRT_DIR", default)).resolve()


def source_fingerprint(source_dir: Path) -> str:
    head = "unknown"
    git = shutil.which("git.exe" if os.name == "nt" else "git")
    if git and (source_dir / ".git").exists():
        result = subprocess.run([git, "-C", str(source_dir), "rev-parse", "--verify", "HEAD"],
                                capture_output=True, check=False)
        if result.returncode == 0:
            head = result.stdout.decode("ascii").strip()

    # Hash the working tree bytes, including untracked source files and headers.
    paths = [source_dir / "CMakeLists.txt"]
    for directory in ("include", "src"):
        paths.extend(path for path in (source_dir / directory).rglob("*") if path.is_file())
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(source_dir).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return f"git={head} sha256={digest.hexdigest()}"
