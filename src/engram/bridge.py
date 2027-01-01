"""Synchronize a downloaded iCloud vault with the already seeded cloud replica."""

import argparse
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path

from .vault import is_available


def _check_local(root: Path) -> None:
    if (
        root.is_symlink()
        or not (root / "index.md").is_file()
        or not (root / "Raw/Notes").is_dir()
    ):
        raise ValueError("Missing local replica")
    folders = [root]
    while folders:
        for path in folders.pop().iterdir():
            if path.name.endswith(".icloud"):
                raise ValueError("Download the iCloud vault before syncing")
            if path.name.startswith("."):
                continue
            if path.is_symlink() or not is_available(path):
                raise ValueError("Incomplete local replica")
            if path.is_dir():
                folders.append(path)


def sync(
    root: Path, remote: str, state: Path, unison: str, profile: Path | None = None
) -> int:
    _check_local(root)
    if state.is_symlink() or state.resolve().is_relative_to(root.resolve()):
        raise ValueError("Bridge state must be outside the vault")
    state.mkdir(parents=True, mode=0o700, exist_ok=True)
    # No winner is chosen for concurrent edits. Conflicts require manual resolution.
    args = [
        unison,
        str(root),
        remote,
        "-batch",
        "-silent",
        "-log=false",
        "-ignore",
        "Name .*",
        "-links",
        "false",
        "-rsrc",
        "false",
        "-perms",
        "0",
        "-dontchmod",
        "-backup",
        "Name *",
        "-backuploc",
        "central",
        "-maxbackups",
        "3",
        "-confirmbigdel",
        "-fastcheck",
        "false",
    ]
    if profile is not None:
        args.extend(
            [
                "-sshcmd",
                "/usr/bin/ssh",
                "-sshargs",
                shlex.join(["-F", str(profile)]),
                "-servercmd",
                "sudo -n -Hu engram /opt/engram/unison-server",
            ]
        )
    env = {
        k: os.environ[k]
        for k in ("HOME", "USER", "PATH", "LANG", "TMPDIR")
        if k in os.environ
    }
    env.update(
        UNISON=str(state),
        UNISONLOCALHOSTNAME="engram-mac",
        CLOUDSDK_CORE_DISABLE_PROMPTS="true",
        CLOUDSDK_CORE_DISABLE_FILE_LOGGING="true",
    )
    for attempt in range(2):
        result = subprocess.run(
            args,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=180,
            check=False,
        )
        if (
            attempt or result.returncode != 2
            or b"has been modified during synchronization." not in result.stdout
        ):
            break
        # A new capture raced the read. Reconcile both replicas again without forcing a winner.
        _check_local(root)
    if result.returncode:
        (state / "last-error.txt").write_bytes(result.stdout[-8192:])
    return result.returncode


def _replica_stamp(root: Path, profile: Path) -> tuple[int, bytes] | None:
    # Only metadata is compared here. Unison remains the sole writer and checks file contents.
    remote = (
        "sudo -n -Hu engram find /var/lib/engram/2brain -name '.*' -prune "
        r"-o -printf '%i:%C@:%s\0' | sha256sum"
    )
    try:
        probe = subprocess.run(
            ["/usr/bin/ssh", "-F", str(profile), "-o", "BatchMode=yes", "engram-cloud",
             "bash -o pipefail -c " + shlex.quote(remote)],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
        if probe.returncode or not re.fullmatch(rb"[a-f0-9]{64}  -\n", probe.stdout):
            return None
        entries = []
        for folder, dirs, files in os.walk(root, onerror=_raise_scan_error):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in [*dirs, *sorted(f for f in files if not f.startswith("."))]:
                path = Path(folder) / name
                stat = path.lstat()
                entries.append((path, stat.st_ino, stat.st_ctime_ns, stat.st_size, getattr(stat, "st_flags", 0)))
        return hash(tuple(entries)), probe.stdout
    except (OSError, subprocess.TimeoutExpired):
        return None


def _raise_scan_error(error: OSError) -> None:
    raise error


def _rescan_delay(state: Path, code: int) -> int:
    if code == 0:
        return 2
    if code == 2:
        try:
            errors = (state / "last-error.txt").read_bytes()
        except OSError:
            return 30
        if re.fullmatch(
            rb"(?:Failed \[[^\n]+\]: The source file [^\n]+\n"
            rb"has been modified during synchronization\. +Transfer aborted\.\n?)+",
            errors,
        ):
            return 2
    return 30


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vault", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--ssh-config", type=Path, required=True)
    parser.add_argument("--unison", required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    state = args.state
    if (
        not state.is_absolute()
        or state.is_symlink()
        or state.resolve().is_relative_to(args.vault.resolve())
    ):
        parser.error("Use a private, absolute state directory outside the vault")
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    previous = None
    reconcile = 0.0
    while True:
        try:
            stamp = None if args.once else _replica_stamp(args.vault, args.ssh_config)
            if stamp is not None and stamp == previous and time.monotonic() < reconcile:
                time.sleep(2)
                continue
            previous = None
            code = sync(
                args.vault,
                "ssh://engram-cloud//var/lib/engram/2brain",
                state,
                args.unison,
                args.ssh_config,
            )
            if code == 0:
                previous = stamp
                reconcile = time.monotonic() + 60
        except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
            code = 3
            (state / "last-error.txt").write_text(type(exc).__name__)
        tmp = state / "status.tmp"
        tmp.write_text(json.dumps({"finished": time.time(), "exit": code}))
        tmp.replace(state / "status.json")
        if args.once:
            raise SystemExit(code)
        time.sleep(_rescan_delay(state, code))


if __name__ == "__main__":
    main()
