"""Records which code, packages and machine produced a result file.

  provenance(ROOT, packages=("torch", "sb3-contrib"))
  -> {"date": ..., "git_commit": ..., "git_dirty": ..., "python": ..., "system": ...,
      "machine": ..., "packages": {"torch": "2.15.0", ...}}

Package versions come from installed metadata, so nothing is imported. Standard library
only: the measurement scripts run on plain python3.
"""

import datetime
import platform
import subprocess
from importlib import metadata


def git_state(root):
    """Current commit, and whether tracked files have uncommitted changes (the same check
    as sweep.py's meta.json). None for both outside a git checkout."""
    def git(*args):
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"git_commit": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no"))}
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": None, "git_dirty": None}


def package_versions(names):
    versions = {}
    for name in names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def provenance(root, packages=()):
    return {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        **git_state(root),
        "python": platform.python_version(),
        "system": platform.system(),      # e.g. Darwin, Linux
        "machine": platform.machine(),    # e.g. arm64, x86_64
        # OS version: exact training results can change with it (low-level math libraries)
        "os": platform.platform(),        # e.g. macOS-26.2-arm64-arm-64bit
        "packages": package_versions(packages),
    }
