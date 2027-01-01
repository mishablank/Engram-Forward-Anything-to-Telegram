"""Private snapshots. The .age identity must live outside both repositories."""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from .vault import is_available


def digest(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(root: Path, state: Path) -> dict[str, Path]:
    result = {}
    for base, directory, label in (
        (root, root, "vault"),
        (state, state / "pending_files", "state"),
        (state, state / "curation", "state"),
    ):
        if directory.is_symlink():
            raise ValueError("Linked directory")
        if not directory.is_dir():
            continue
        for p in directory.rglob("*"):
            rel = p.relative_to(base)
            if p.name.endswith(".icloud"):
                raise ValueError("Undownloaded iCloud placeholder")
            if any(t.startswith(".") and t != ".obsidian" for t in rel.parts):
                continue
            if p.is_symlink() or not is_available(p):
                raise ValueError("Linked or unavailable file")
            if p.is_file():
                result[f"{label}/{rel.as_posix()}"] = p
    if (state / "pending.json").is_file():
        if (state / "pending.json").is_symlink():
            raise ValueError("Linked pending file")
        result["state/pending.json"] = state / "pending.json"
    if not any(k.startswith("vault/") for k in result):
        raise ValueError("Empty vault")
    return result


def check_db(p: Path, root: Path | None = None) -> None:
    with closing(sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        if db.execute("pragma integrity_check").fetchall() != [("ok",)]:
            raise ValueError("Damaged journal")
        if root and db.execute("select vault from identity").fetchall() != [(str(root.resolve()),)]:
            raise ValueError("Wrong vault")


def snapshot(root: Path, state: Path, recipient: str) -> Path:
    db = state / "captures.sqlite3"
    out = state / "sealed"
    if (
        state.resolve().is_relative_to(root.resolve())
        or out.is_symlink()
        or db.is_symlink()
        or not db.is_file()
        or not recipient.startswith("age1")
    ):
        raise ValueError("Unsafe backup configuration")
    out.mkdir(mode=0o700, exist_ok=True)
    name = datetime.now(UTC).strftime("2brain-%Y%m%dT%H%M%S%fZ.zip.age")
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        journal = stage / "captures.sqlite3"
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as src:
            version = src.execute("pragma data_version").fetchone()
            with closing(sqlite3.connect(journal)) as dst:
                src.backup(dst)
            check_db(journal, root)
            files = inventory(root, state)
            hashes = {k: digest(p) for k, p in files.items()}
            with ZipFile(stage / "data.zip", "x", compression=ZIP_DEFLATED) as archive:
                for k, p in files.items():
                    archive.write(p, k)
                archive.write(journal, "state/captures.sqlite3")
                archive.writestr(
                    "manifest.json",
                    json.dumps({**hashes, "state/captures.sqlite3": digest(journal)}),
                )
            if version != src.execute("pragma data_version").fetchone() or hashes != {
                k: digest(p) for k, p in inventory(root, state).items()
            }:
                raise ValueError("Vault changed during backup, retry required")
        subprocess.run(
            ["age", "-r", recipient, "-o", str(stage / name), str(stage / "data.zip")], check=True
        )
        (stage / name).chmod(0o600)
        (stage / name).rename(out / name)
    return out / name


def restore(archive: Path, identity: Path, dest: Path) -> int:
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        data = stage / "data.zip"
        subprocess.run(
            ["age", "-d", "-i", str(identity), "-o", str(data), str(archive)], check=True
        )
        target = stage / "restored"
        target.mkdir(mode=0o700)
        with ZipFile(data) as z:
            manifest = json.loads(z.read("manifest.json"))
            if sorted(z.namelist()) != sorted([*manifest, "manifest.json"]):
                raise ValueError("Unexpected archive contents")
            for k, expected in manifest.items():
                if (
                    not k.startswith(("vault/", "state/"))
                    or ".." in Path(k).parts
                    or Path(k).as_posix() != k
                ):
                    raise ValueError("Unsafe path")
                f = target / k
                f.parent.mkdir(parents=True, exist_ok=True)
                with z.open(k) as inp, f.open("xb") as out:
                    shutil.copyfileobj(inp, out)
                if digest(f) != expected:
                    raise ValueError("Snapshot hash mismatch")
        check_db(target / "state/captures.sqlite3")
        target.rename(dest)
    return len(manifest)


def retain(stamps: list[datetime], now: datetime) -> set[datetime]:
    keep = {d for d in stamps if now - d < timedelta(hours=48)}
    for unit, count in (("%Y-%m-%d", 30), ("%G-%V", 12), ("%Y-%m", 12), ("%Y", 5)):
        periods = set()
        for d in sorted(stamps, reverse=True):
            if d.strftime(unit) not in periods:
                keep.add(d)
                periods.add(d.strftime(unit))
            if len(periods) == count:
                break
    return keep


FORMAT = "2brain-%Y%m%dT%H%M%S%fZ.zip.age"


def rotate(folder: Path) -> None:
    known = {}
    for p in folder.glob("2brain-*Z.zip.age"):
        try:
            stamp = datetime.strptime(p.name, FORMAT).replace(tzinfo=UTC)
        except ValueError:
            continue
        if p.is_file() and not p.is_symlink():
            known[stamp] = p
    keep = retain(list(known), datetime.now(UTC))
    for stamp in known.keys() - keep:
        known[stamp].unlink()


def copy_sealed(path: Path, folder: Path) -> None:
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Backup destination unavailable")
    target = folder / path.name
    if target.is_symlink():
        raise ValueError("Linked backup destination")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp) / path.name
            shutil.copyfile(path, stage)
            if digest(stage) != digest(path):
                raise ValueError("Incomplete backup copy")
            stage.rename(target)
    if digest(target) != digest(path):
        raise ValueError("Conflicting backup copy")


def fingerprint(root: Path, state: Path) -> str:
    files = inventory(root, state)
    for name in ("captures.sqlite3", "captures.sqlite3-wal"):
        p = state / name
        if p.is_symlink():
            raise ValueError("Linked journal")
        if p.is_file() and p.stat().st_size:
            files[f"state/{name}"] = p
    hashes = {k: digest(p) for k, p in files.items()}
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def run(
    root: Path, state: Path, identity: Path, replica: Path | None = None, *, force: bool = False
) -> dict:
    conf = state / "protection"
    if conf.is_symlink() or (state / "sealed").is_symlink():
        raise ValueError("Linked backup folder")
    if replica and any(replica.resolve().is_relative_to(d.resolve()) for d in (root, state)):
        raise ValueError("Keep the replica separate")
    status = conf / "last.json"
    last = json.loads(status.read_text()) if status.is_file() else {}
    recent = state / "sealed" / Path(last.get("file", "")).name
    reusable = not force and recent.is_file() and not recent.is_symlink()
    if reusable and 0 <= time.time() - last.get("verified_at", 0) < 3500:
        snap = recent
        result = last
    else:
        pub = (conf / "recipient").read_text().strip()
        current = fingerprint(root, state)
        if (
            reusable
            and last.get("fingerprint") == current
            and last.get("recipient") == pub
            and time.time() - recent.stat().st_mtime < 86400
            and last.get("encrypted_hash") == digest(recent)
        ):
            snap = recent
        else:
            snap = snapshot(root, state, pub)
        with tempfile.TemporaryDirectory(dir=state) as tmp:
            count = restore(snap, identity, Path(tmp) / "check")
        if fingerprint(root, state) != current:
            raise ValueError("Backup inputs changed during verification")
        result = {
            "file": snap.name,
            "files": count,
            "verified_at": time.time(),
            "replica": None,
            "fingerprint": current,
            "encrypted_hash": digest(snap),
            "recipient": pub,
        }
        save_status(conf, result)
        rotate(snap.parent)
    if replica:
        copy_sealed(snap, replica)
        rotate(replica)
        if result.get("replica") != str(replica):
            result["replica"] = str(replica)
            save_status(conf, result)
    return result


def save_status(conf: Path, result: dict) -> None:
    with tempfile.TemporaryDirectory(dir=conf) as tmp:
        f = Path(tmp) / "status"
        f.write_text(json.dumps(result))
        f.replace(conf / "last.json")


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--identity", type=Path, default=Path.home() / ".config/engram/2brain-recovery.agekey"
    )
    parser.add_argument("--replica", type=Path)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--to", type=Path)
    args = parser.parse_args()
    if args.restore:
        if not args.to:
            parser.error("Specify a new --to directory")
        print(restore(args.restore, args.identity, args.to), "files restored")
        return
    from dotenv import dotenv_values

    cfg = {**dotenv_values(Path.cwd() / ".env"), **os.environ}
    root = Path(cfg["BASE_DIR"]).expanduser()
    state = Path(cfg.get("ENGRAM_STATE_DIR", "~/.engram")).expanduser()
    result = run(root, state, args.identity, args.replica, force=args.force)
    print({k: result[k] for k in ("file", "files", "verified_at", "replica")})


if __name__ == "__main__":
    main()
