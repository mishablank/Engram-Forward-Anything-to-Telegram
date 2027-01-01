import os
import shutil
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from engram import bridge


def vault_at(root: Path) -> Path:
    (root / "Raw/Notes").mkdir(parents=True)
    (root / "Raw/Notes/test.json").write_text("{}")
    (root / "index.md").write_text("Index")
    return root


def test_bridge_refuses_missing_mounts_and_incomplete_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = vault_at(tmp_path / "vault")
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    for case in ("unavailable", "symlink", "missing"):
        note = root / "note.md"
        if case == "unavailable":
            note.write_text("pending")
            monkeypatch.setattr(bridge, "is_available", lambda p, note=note: p != note)
        elif case == "symlink":
            note.unlink()
            note.symlink_to(tmp_path / "elsewhere")
        else:
            note.unlink()
            (root / "index.md").unlink()
        with pytest.raises(ValueError):
            bridge.sync(root, "remote", tmp_path / "state", "unison")
    run.assert_not_called()


def test_cloud_transport_uses_only_pinned_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = vault_at(tmp_path / "vault")
    profile = tmp_path / "private config"
    profile.write_text("Host engram-cloud")
    runner = Mock(return_value=subprocess.CompletedProcess([], 0, b""))
    monkeypatch.setattr(subprocess, "run", runner)
    assert (
        bridge.sync(
            root,
            "ssh://engram-cloud//var/lib/engram/2brain",
            tmp_path / "state",
            "unison",
            profile,
        )
        == 0
    )
    command = runner.call_args.args[0]
    assert "-F" in command[command.index("-sshargs") + 1]
    assert str(profile) in command[command.index("-sshargs") + 1]
    assert "-force" not in command and "-prefer" not in command
    assert "TELEGRAM_BOT_TOKEN" not in runner.call_args.kwargs["env"]


@pytest.mark.skipif(
    not shutil.which("unison"), reason="requires the optional Unison bridge"
)
def test_sleep_catchup_conflicts_and_hidden_files(tmp_path: Path) -> None:
    local = vault_at(tmp_path / "iCloud" / "2brain")
    remote = vault_at(tmp_path / "server" / "2brain")
    state = tmp_path / "private"
    (local / ".obsidian").mkdir()
    (local / ".obsidian/workspace.json").write_text("local settings")
    (remote / ".env").write_text("secret")
    assert bridge.sync(local, str(remote), state, "unison") == 0
    (remote / "AI").mkdir()
    page = Path("AI/Cloud article.md")
    (remote / page).write_text("captured while offline")
    (local / "mobile.md").write_text("edited on phone")
    assert bridge.sync(local, str(remote), state, "unison") == 0
    assert bridge.sync(local, str(remote), state, "unison") == 0
    assert (local / page).read_text() == "captured while offline"
    assert (remote / "mobile.md").read_text() == "edited on phone"
    assert not (local / ".env").exists() and not (remote / ".obsidian").exists()
    (remote / page).write_text("cloud edit")
    (local / page).write_text("different iCloud edit")
    assert bridge.sync(local, str(remote), state, "unison") == 1
    assert (local / page).read_text() == "different iCloud edit"
    assert (remote / page).read_text() == "cloud edit"
    assert os.stat(state).st_mode & 0o077 == 0


@pytest.mark.parametrize(("code", "delay"), [(0, 2), (1, 30), (3, 30)])
def test_bridge_rescans_promptly_only_after_success(tmp_path, monkeypatch, code, delay):
    import sys

    root = vault_at(tmp_path / "vault")
    monkeypatch.setattr(sys, "argv", [
        "bridge", "--vault", str(root), "--state", str(tmp_path / "state"),
        "--ssh-config", "profile", "--unison", "unison",
    ])
    monkeypatch.setattr(bridge, "_replica_stamp", lambda *_: None)
    monkeypatch.setattr(bridge, "sync", lambda *args: code)
    sleep = Mock(side_effect=SystemExit)
    monkeypatch.setattr(bridge.time, "sleep", sleep)
    old = os.umask(0o077)
    try:
        with pytest.raises(SystemExit):
            bridge.main()
    finally:
        os.umask(old)
    sleep.assert_called_once_with(delay)


@pytest.mark.parametrize("code,reason,calls", [
    (2, b"has been modified during synchronization.  Transfer aborted.", 2),
    (1, b"conflict", 1),
    (2, b"disk full", 1),
    (3, b"connection lost", 1),
])
def test_retry_only_a_racing_transfer_once(tmp_path, monkeypatch, code, reason, calls):
    root = vault_at(tmp_path / "vault")
    result = subprocess.CompletedProcess([], code, reason)
    run = Mock(return_value=result)
    monkeypatch.setattr(subprocess, "run", run)
    assert bridge.sync(root, "remote", tmp_path / "state", "unison") == code
    assert run.call_count == calls


def test_retry_rechecks_replica_before_running_unison(tmp_path, monkeypatch):
    root = vault_at(tmp_path / "vault")

    def race(*args, **kwargs):
        (root / "note.icloud").touch()
        return subprocess.CompletedProcess([], 2, b"has been modified during synchronization.")

    run = Mock(side_effect=race)
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ValueError, match="Download"):
        bridge.sync(root, "remote", tmp_path / "state", "unison")
    run.assert_called_once()


def test_idle_probe_tracks_local_edits_remote_changes_and_probe_errors(tmp_path, monkeypatch):
    root = vault_at(tmp_path / "vault")
    profile = tmp_path / "config"
    probe = Mock(return_value=subprocess.CompletedProcess([], 0, b"a" * 64 + b"  -\n"))
    monkeypatch.setattr(subprocess, "run", probe)
    first = bridge._replica_stamp(root, profile)
    assert first and bridge._replica_stamp(root, profile) == first
    assert str(profile) in probe.call_args.args[0]
    note = root / "index.md"
    before = note.stat()
    note.write_text("Other")
    os.utime(note, ns=(before.st_atime_ns, before.st_mtime_ns))
    second = bridge._replica_stamp(root, profile)
    assert second != first
    probe.return_value = subprocess.CompletedProcess([], 0, b"b" * 64 + b"  -\n")
    assert bridge._replica_stamp(root, profile) != second
    probe.return_value = subprocess.CompletedProcess([], 1, b"b" * 64 + b"  -\n")
    assert bridge._replica_stamp(root, profile) is None


def test_bridge_skips_only_verified_idle_cycles_and_reconciles_periodically(tmp_path, monkeypatch):
    import sys

    root = vault_at(tmp_path / "vault")
    monkeypatch.setattr(sys, "argv", [
        "bridge", "--vault", str(root), "--state", str(tmp_path / "state"),
        "--ssh-config", "profile", "--unison", "unison",
    ])
    stamps = iter(["A", "A", "B", "B", "B", None])
    monkeypatch.setattr(bridge, "_replica_stamp", lambda *_: next(stamps))
    run = Mock(return_value=0)
    monkeypatch.setattr(bridge, "sync", run)
    ticks = [0]
    monkeypatch.setattr(bridge.time, "monotonic", lambda: ticks[0])
    expected = iter([1, 1, 2, 2, 3, 4])

    def sleep(delay):
        assert run.call_count == next(expected)
        ticks[0] += 31
        if ticks[0] == 186:
            raise SystemExit

    monkeypatch.setattr(bridge.time, "sleep", sleep)
    old = os.umask(0o077)
    try:
        with pytest.raises(SystemExit):
            bridge.main()
    finally:
        os.umask(old)


def test_second_race_uses_short_delay_without_masking_other_errors(tmp_path):
    error = tmp_path / "last-error.txt"
    race = (
        b"Failed [index.md]: The source file /vault/index.md\n"
        b"has been modified during synchronization.  Transfer aborted.\n"
    )
    error.write_bytes(race * 2)
    assert bridge._rescan_delay(tmp_path, 2) == 2
    assert bridge._rescan_delay(tmp_path, 1) == 30
    error.write_bytes(race + b"Failed [other.md]: Disk full\n")
    assert bridge._rescan_delay(tmp_path, 2) == 30
    error.unlink()
    assert bridge._rescan_delay(tmp_path, 2) == 30
