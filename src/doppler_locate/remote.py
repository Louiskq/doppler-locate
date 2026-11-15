"""Run the data-heavy steps on a remote machine (the VM) and copy back only small results.

The ADS-B day downloads (~3 GB each, streamed and filtered) and the Copernicus DEM tiles
(~30 MB each) live on the VM; the machine doing the search only receives the filtered ADS-B
slice (typically < 5 MB) and a compact ground-height grid (< 5 MB).
"""

from __future__ import annotations

import shlex
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path


class RemoteError(RuntimeError):
    pass


@dataclass(frozen=True)
class Remote:
    host: str = "vm"
    repo: str = "~/geo-locator"  # checkout of this project on the remote machine
    uv: str = "~/.local/bin/uv"
    timeout_s: float = 3600.0

    def _ssh(self, command: str, timeout: float | None = None) -> str:
        proc = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", self.host, command],
            capture_output=True, text=True, timeout=timeout or self.timeout_s, check=False,
        )  # fmt: skip
        if proc.returncode != 0:
            raise RemoteError(f"remote command failed ({proc.returncode}): {command}\n{proc.stderr.strip()[-1500:]}")
        return proc.stdout

    def run(self, args: list[str], timeout: float | None = None) -> str:
        """`doppler-locate <args>` on the remote machine; returns its stdout."""
        cmd = f"cd {self.repo} && {self.uv} run doppler-locate " + " ".join(shlex.quote(a) for a in args)
        return self._ssh(cmd, timeout)

    def temp_path(self, suffix: str) -> str:
        return f"/tmp/doppler-locate-{uuid.uuid4().hex[:12]}{suffix}"

    def fetch(self, remote_path: str, local_path: Path) -> int:
        """Copy a remote file here, delete the remote copy, and return its size in bytes."""
        local_path = Path(local_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", f"{self.host}:{remote_path}", str(local_path)],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        if proc.returncode != 0:
            raise RemoteError(f"scp failed: {proc.stderr.strip()[-800:]}")
        self._ssh(f"rm -f {shlex.quote(remote_path)}")
        return local_path.stat().st_size

    def upload(self, local_path: Path, remote_path: str) -> None:
        proc = subprocess.run(
            ["scp", "-q", "-o", "BatchMode=yes", str(local_path), f"{self.host}:{remote_path}"],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        if proc.returncode != 0:
            raise RemoteError(f"scp failed: {proc.stderr.strip()[-800:]}")
