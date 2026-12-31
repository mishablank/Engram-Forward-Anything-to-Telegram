"""Offline handoff and single-worker startup for an initialized Engram wiki."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from . import bot, wiki
from .config import Config, load_config
from .vault import is_available

_DATABASES = ("captures.sqlite3", "embeddings.db")
_MARKER = "cloud-ready.json"


def _digest(path: Path) -> str:
    if path.is_symlink() or not path.is_file() or not is_available(path):
        raise ValueError("Required file is missing, linked or unavailable")
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _vault(root: Path) -> dict[str, str]:
    files = {}

    def visit(folder: Path) -> None:
        for path in folder.iterdir():
            if path.name.startswith("."):
                continue
            if path.is_symlink():
                raise ValueError("Linked files are unsafe for handoff")
            if path.is_dir():
                visit(path)
            else:
                files[path.relative_to(root).as_posix()] = _digest(path)

    if not wiki.initialized(root):
        raise ValueError("Missing or unverified wiki")
    visit(root)
    return files


def _fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _settings(cfg: Config) -> str:
    return _fingerprint(
        [
            sorted(cfg.allowed_user_ids),
            sorted(cfg.private_folders),
            cfg.categories,
            cfg.capture_provider,
            bool(cfg.openai_api_key),
            cfg.folder_first,
        ]
    )


def _separate(root: Path, *directories: Path) -> None:
    resolved = []
    for path in (root, *directories):
        if not path.is_absolute() or path.is_symlink():
            raise ValueError("Use absolute directories without symlinks")
        current = path.resolve()
        if any(
            current.is_relative_to(p) or p.is_relative_to(current) for p in resolved
        ):
            raise ValueError("Keep the vault, bundle and private state separate")
        resolved.append(current)


def _read(path: Path) -> sqlite3.Connection:
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked database")
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _identity(db: sqlite3.Connection, cfg: Config, *, moving: bool = False) -> None:
    rows = db.execute("SELECT bot,vault FROM identity").fetchall()
    if len(rows) != 1 or rows[0][0] != cfg.telegram_token.partition(":")[0]:
        raise ValueError("Journal belongs to a different bot")
    if not moving and rows[0][1] != str(cfg.base_dir.resolve()):
        raise ValueError("Journal belongs to a different vault")


def _idle(db: sqlite3.Connection, state: Path) -> None:
    legacy = state / "pending.json"
    staged = state / "pending_files"
    if (
        db.execute("SELECT 1 FROM jobs WHERE status IS NOT 'done' LIMIT 1").fetchone()
        or db.execute("SELECT 1 FROM pending LIMIT 1").fetchone()
        or db.execute(
            "SELECT 1 FROM operations WHERE status='writing' LIMIT 1"
        ).fetchone()
        or legacy.is_symlink()
        or (legacy.exists() and json.loads(legacy.read_text())["items"])
        or staged.is_symlink()
        or any(p.is_symlink() or p.is_file() for p in staged.rglob("*"))
    ):
        raise ValueError("Resolve unfinished captures before migration")


def check(cfg: Config, state: Path) -> int:
    """Read-only eligibility check. Never starts a Telegram client."""
    _separate(cfg.base_dir, state)
    with closing(_read(state / "captures.sqlite3")) as db:
        _identity(db, cfg)
        _idle(db, state)
    for name in _DATABASES:
        with closing(_read(state / name)) as db:
            if db.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                raise ValueError("Invalid database")
    return len(_vault(cfg.base_dir))


@contextmanager
def _staging(destination: Path) -> Iterator[Path]:
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp)
        yield stage
        if destination.exists():
            raise FileExistsError(destination)
        stage.rename(destination)


def export_state(cfg: Config, state: Path, bundle: Path) -> None:
    _separate(cfg.base_dir, state, bundle)
    with _staging(bundle) as stage, closing(_read(state / "captures.sqlite3")) as db:
        version = db.execute("PRAGMA data_version").fetchone()
        _identity(db, cfg)
        _idle(db, state)
        files = _vault(cfg.base_dir)
        for name in _DATABASES:
            target = stage / name
            target.touch(mode=0o600)
            with (
                closing(_read(state / name)) as source,
                closing(sqlite3.connect(target)) as copy,
            ):
                source.backup(copy)
                copy.execute("PRAGMA journal_mode=DELETE")
                if copy.execute("PRAGMA integrity_check").fetchall() != [("ok",)]:
                    raise ValueError("Invalid snapshot")
        if (
            _vault(cfg.base_dir) != files
            or db.execute("PRAGMA data_version").fetchone() != version
        ):
            raise ValueError("Journal or vault changed during export")
        manifest = {
            "vault": _fingerprint(files),
            "settings": _settings(cfg),
            "databases": {name: _digest(stage / name) for name in _DATABASES},
        }
        (stage / "manifest.json").write_text(json.dumps(manifest))


def restore_state(cfg: Config, state: Path, bundle: Path) -> None:
    _separate(cfg.base_dir, state, bundle)
    with _staging(state) as stage:
        manifest = bundle / "manifest.json"
        if manifest.is_symlink() or not manifest.is_file():
            raise ValueError("Missing migration manifest")
        expected = json.loads(manifest.read_text())
        if _settings(cfg) != expected["settings"]:
            raise ValueError("Access, provider or capture settings differ")
        if _fingerprint(_vault(cfg.base_dir)) != expected["vault"]:
            raise ValueError("Synced vault does not match the source")
        for name in _DATABASES:
            source = bundle / name
            if source.is_symlink() or not source.is_file():
                raise ValueError("Invalid bundle")
            target = stage / name
            target.touch(mode=0o600)
            shutil.copyfile(source, target)
            if _digest(target) != expected["databases"][name]:
                raise ValueError("Database copy failed verification")
        with closing(sqlite3.connect(stage / "captures.sqlite3")) as db, db:
            _identity(db, cfg, moving=True)
            _idle(db, stage)
            db.execute("UPDATE identity SET vault=?", (str(cfg.base_dir.resolve()),))
        (stage / _MARKER).write_text(_settings(cfg))


def run(cfg: Config, state: Path) -> None:
    """Lock one installed worker per state directory, including across restarts."""
    _separate(cfg.base_dir, state)
    marker = state / _MARKER
    if (
        marker.is_symlink()
        or not marker.is_file()
        or marker.read_text() != _settings(cfg)
    ):
        raise ValueError("Cloud handoff is missing or settings differ")
    with marker.open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not wiki.initialized(cfg.base_dir):
            raise ValueError("Expected a synchronized wiki")
        with closing(_read(state / "captures.sqlite3")) as db:
            _identity(db, cfg)
        bot.main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("check", "run", "export", "restore"):
        sub = commands.add_parser(name)
        if name in ("export", "restore"):
            sub.add_argument("bundle", type=Path)
    args = parser.parse_args()
    cfg = load_config()
    state = Path(os.environ.get("ENGRAM_STATE_DIR", bot.DEFAULT_STATE_DIR)).expanduser()
    if args.action == "check":
        print(f"Handoff check passed for {check(cfg, state)} local files")
    elif args.action == "export":
        export_state(cfg, state, args.bundle)
    elif args.action == "restore":
        restore_state(cfg, state, args.bundle)
    else:
        run(cfg, state)


if __name__ == "__main__":
    main()
