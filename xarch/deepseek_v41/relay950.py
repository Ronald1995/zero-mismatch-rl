"""Local PC SHA-256 verified relay between GPU rollout cluster and Ascend 950 training cluster.

Security:
  - NEVER opens reverse SSH tunnels (-o ClearAllForwardings=yes on every Ascend 950 call).
  - Atomic push: verifies SHA-256 on remote temp file BEFORE atomic mv -f in one SSH call.
  - Auto-retries transient TCP/22 flaps (up to 80 attempts).
"""

from __future__ import annotations

import base64
import hashlib
import os
import subprocess
import time
from pathlib import Path
from typing import Callable


H20_HOST = os.environ.get("XARCH_GPU_SSH_HOST", "gpu-cluster-head")
N950_HOSTS = {
    "n0": os.environ.get("XARCH_NPU_SSH_HOST_0", "npu-node-0"),
    "n1": os.environ.get("XARCH_NPU_SSH_HOST_1", "npu-node-1"),
    "950": os.environ.get("XARCH_NPU_SSH_HOST_0", "npu-node-0"),
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _ssh_base(target: str) -> list[str]:
    if target == "h20":
        return [
            "ssh",
            "-o", "ConnectTimeout=20",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=60",
            H20_HOST,
        ]
    elif target in N950_HOSTS:
        return [
            "ssh",
            "-o", "ClearAllForwardings=yes",
            "-o", "ConnectTimeout=15",
            "-o", "BatchMode=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=60",
            N950_HOSTS[target],
        ]
    raise ValueError(f"Unknown target: {target}")


def _run_with_retry(
    build_cmd: Callable[[], list[str]],
    retries: int = 80,
    **kwargs,
) -> subprocess.CompletedProcess:
    last_err = None
    for attempt in range(1, retries + 1):
        cmd = build_cmd()
        try:
            res = subprocess.run(cmd, **kwargs)
            if res.returncode == 0:
                return res
            last_err = res
        except subprocess.TimeoutExpired as exc:
            last_err = exc
        if attempt < retries:
            sleep_s = 5 if attempt <= 3 else 20
            print(f"[relay950 retry {attempt}/{retries}] failed, sleeping {sleep_s}s...", flush=True)
            time.sleep(sleep_s)
    raise RuntimeError(f"Command failed after {retries} attempts: {last_err}")


def ssh_exec(target: str, script: str, retries: int = 80, timeout: int = 600) -> str:
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    remote_cmd = f"echo {b64} | base64 -d | bash -s"
    res = _run_with_retry(
        lambda: _ssh_base(target) + [remote_cmd],
        retries=retries,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return res.stdout


def docker_exec_950(target: str, script: str, container: str = os.environ.get("XARCH_NPU_CONTAINER", "xarch_npu_trainer"), retries: int = 20, timeout: int = 600) -> str:
    wrapped = (
        "for s in /usr/local/Ascend/ascend-toolkit/set_env.sh "
        "/usr/local/Ascend/nnal/atb/set_env.sh "
        "/usr/local/Ascend/cann/set_env.sh; do "
        "[ -f \"$s\" ] && source \"$s\" || true; done\n"
        + script
    )
    b64 = base64.b64encode(wrapped.encode("utf-8")).decode("ascii")
    outer = f"docker exec {container} bash -lc 'echo {b64} | base64 -d | bash -s'"
    return ssh_exec(target, outer, retries=retries, timeout=timeout)


def push_file(target: str, local_path: Path, remote_path: str, retries: int = 80) -> str:
    local_path = Path(local_path)
    expected = sha256_file(local_path)
    data = local_path.read_bytes()
    remote_dir = remote_path.rsplit("/", 1)[0]
    tmp_path = f"{remote_path}.tmp.{int(time.time() * 1000)}"

    script = (
        f"set -e; mkdir -p '{remote_dir}'; cat > '{tmp_path}'; "
        f"actual=$(sha256sum '{tmp_path}' | awk '{{print $1}}'); "
        f"if [ \"$actual\" != '{expected}' ]; then rm -f '{tmp_path}'; echo \"SHA_MISMATCH $actual\" >&2; exit 42; fi; "
        f"mv -f '{tmp_path}' '{remote_path}'"
    )
    _run_with_retry(
        lambda: _ssh_base(target) + [script],
        retries=retries,
        input=data,
        capture_output=True,
        timeout=600,
    )
    return expected


def pull_file(target: str, remote_path: str, local_path: Path, retries: int = 80) -> str:
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    expected = ssh_exec(target, f"sha256sum '{remote_path}' | awk '{{print $1}}'", retries=retries).strip()
    assert len(expected) == 64, f"Unexpected remote sha256: {expected!r}"
    res = _run_with_retry(
        lambda: _ssh_base(target) + [f"cat '{remote_path}'"],
        retries=retries,
        capture_output=True,
        timeout=600,
    )
    tmp = local_path.with_suffix(local_path.suffix + ".tmp")
    tmp.write_bytes(res.stdout)
    actual = sha256_file(tmp)
    assert actual == expected, f"Pull SHA256 mismatch for {remote_path}: {actual} != {expected}"
    tmp.replace(local_path)
    return actual
