import shutil
import sqlite3
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from engram import protect, wiki


@pytest.mark.skipif(not shutil.which("age-keygen"), reason="age required")
def test_full_recovery_and_corruption(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = tmp_path / "vault"
    state = tmp_path / "state"
    root.mkdir()
    state.mkdir()
    for p in (
        root / "Reading/a.md",
        root / ".obsidian/app.json",
        root / "Raw/Notes/a.json",
        state / "pending_files/1/photo.jpg",
    ):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"private test body")
    (root / ".env").write_text("skip")
    with sqlite3.connect(state / "captures.sqlite3") as db:
        db.execute("create table identity (vault text)")
        db.execute("insert into identity values (?)", (str(root),))
    key = tmp_path / "key"
    subprocess.run(["age-keygen", "-o", str(key)], check=True, capture_output=True)
    pub = subprocess.check_output(["age-keygen", "-y", str(key)], text=True).strip()
    path = protect.snapshot(root, state, pub)
    assert b"private test body" not in path.read_bytes()
    dest = tmp_path / "check"
    assert protect.restore(path, key, dest) == 5
    assert not (dest / "vault/.env").exists()
    assert (dest / "state/pending_files/1/photo.jpg").read_bytes() == b"private test body"
    assert (dest / "vault/.obsidian/app.json").is_file()
    with pytest.raises(FileExistsError):
        protect.restore(path, key, dest)
    (state / "protection").mkdir()
    (state / "protection/recipient").write_text(pub)
    replica = tmp_path / "independent"
    replica.mkdir()
    result = protect.run(root, state, key, replica)
    encrypted = state / "sealed" / result["file"]
    assert protect.digest(encrypted) == protect.digest(replica / encrypted.name)
    assert protect.restore(replica / encrypted.name, key, tmp_path / "verify-copy") == 5
    assert wiki.backup(root, state) == encrypted
    assert not (state / "wiki-backups").exists()
    assert protect.run(root, state, key, replica) == result
    clock = protect.time.time()
    monkeypatch.setattr(protect.time, "time", lambda: clock + 3650)
    checked = protect.run(root, state, key, replica)
    assert checked["file"] == result["file"] and checked["verified_at"] > result["verified_at"]
    (root / "Reading/a.md").write_text("modified anywhere in the vault")
    monkeypatch.setattr(protect.time, "time", lambda: clock + 7300)
    assert protect.run(root, state, key, replica)["file"] != result["file"]
    assert protect.run(root, state, key, replica, force=True)["file"] != result["file"]
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.raises(subprocess.CalledProcessError):
        protect.restore(path, key, tmp_path / "fail")
    assert not (tmp_path / "fail").exists()
    (root / "link").symlink_to(key)
    with pytest.raises(ValueError):
        protect.snapshot(root, state, pub)


def test_retention_keeps_representatives_and_recent_snapshots() -> None:
    now = datetime(2026, 12, 10, tzinfo=UTC)
    stamps = [now - timedelta(hours=i) for i in range(24 * 400)]
    kept = protect.retain(stamps, now)
    assert set(stamps[:48]) <= kept
    assert len({d.date() for d in kept}) >= 30
    assert len({(d.year, d.month) for d in kept}) >= 12
    assert len(kept) < 110


def test_unavailable_icloud_placeholder_is_not_silently_ignored(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    root.mkdir()
    (root / "ready.md").write_text("local")
    (root / ".missing.md.icloud").touch()
    with pytest.raises(ValueError):
        protect.inventory(root, tmp_path / "state")
