"""Local capture journal. One bot and vault per state directory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from .vault import excluded, is_available


class Conflict(Exception):
    """The file no longer matches the recorded version."""


def read_current(path: Path) -> bytes | None:
    if path.is_symlink():
        raise Conflict
    try:
        path.stat()
    except FileNotFoundError:
        return None
    if not is_available(path):
        raise Conflict
    return path.read_bytes()


def atomic_write(path: Path, data: bytes, expected: bytes | None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if expected is None:
            try:
                os.link(tmp, path)
            except FileExistsError as exc:
                raise Conflict from exc
        else:
            if read_current(path) != expected:
                raise Conflict
            tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def capture_id(data: bytes) -> str | None:
    header, sep, _ = data.partition(b"\n---\n")
    if not sep or not header.startswith(b"---\n"):
        return None
    match = re.search(rb"^engram-id: ([0-9a-f]{64})$", header, re.MULTILINE)
    return match[1].decode() if match else None


class Journal:
    def __init__(self, directory: Path | None, vault: Path, bot_id: str):
        self.vault = vault.resolve()
        if directory:
            if directory.resolve().is_relative_to(self.vault) or directory.is_symlink():
                raise ValueError("ENGRAM_STATE_DIR must be outside the vault")
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            if directory.resolve() in (Path.home(), Path("/"), Path("/tmp").resolve()):
                raise ValueError("Use a dedicated ENGRAM_STATE_DIR")
            directory.chmod(0o700)
            path = directory / "captures.sqlite3"
            if path.is_symlink():
                raise ValueError("Journal cannot be a symlink")
            path.touch(mode=0o600, exist_ok=True)
            path.chmod(0o600)
        self.db = sqlite3.connect(path if directory else ":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.executescript("""
            PRAGMA journal_mode=WAL;
            PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS identity(bot TEXT, vault TEXT);
            CREATE TABLE IF NOT EXISTS operations(
                token TEXT PRIMARY KEY, chat INTEGER, path TEXT,
                before BLOB, after BLOB NOT NULL, status TEXT, created REAL, source TEXT, fallback INTEGER
            );
            CREATE TABLE IF NOT EXISTS pending(token TEXT PRIMARY KEY, payload TEXT);
            CREATE TABLE IF NOT EXISTS jobs(
                token TEXT PRIMARY KEY, chat INTEGER, owner INTEGER, album TEXT,
                status TEXT, due REAL, receipt INTEGER, attempts INTEGER DEFAULT 0,
                folder TEXT, result TEXT, retry_of TEXT UNIQUE
            );
            CREATE INDEX IF NOT EXISTS work ON jobs(status, due);
            CREATE TABLE IF NOT EXISTS messages(
                update_id INTEGER PRIMARY KEY, chat INTEGER, message_id INTEGER,
                token TEXT, payload TEXT, UNIQUE(chat, message_id)
            );
            CREATE INDEX IF NOT EXISTS members ON messages(token, message_id);
        """)
        identity = self.db.execute("SELECT * FROM identity").fetchone()
        expected = (bot_id, str(self.vault))
        if identity and tuple(identity) != expected:
            raise ValueError("State belongs to another bot or vault")
        if not identity:
            with self.db:
                self.db.execute("INSERT INTO identity VALUES (?,?)", expected)

    def operation(self, token: str) -> sqlite3.Row | None:
        return self.db.execute(
            "SELECT * FROM operations WHERE token=?", (token,)
        ).fetchone()

    def recent_original(self, source: str) -> sqlite3.Row | None:
        # OCR can wrap a sentence differently from the same text in a document.
        unwrapped = source.replace("\n", " ") if "\n\n" not in source else None
        return self.db.execute(
            """SELECT path, after FROM operations
               WHERE rowid > (SELECT max(rowid) - 64 FROM operations)
                 AND status='saved' AND before IS NULL AND fallback=0
                 AND length(after) <= 65536 AND length(source)=length(?)
                 AND (source=? OR (instr(source, char(10) || char(10))=0
                                   AND replace(source, char(10), ' ')=?))
               ORDER BY rowid DESC LIMIT 1""",
            (source, source, unwrapped),
        ).fetchone()

    def latest(self) -> dict[int, Path]:
        rows = self.db.execute(
            "SELECT chat,path FROM operations WHERE status='saved' ORDER BY created"
        )
        return {r["chat"]: self.vault / r["path"] for r in rows}

    def relative(self, path: Path) -> str:
        if path.is_symlink() or not path.resolve().is_relative_to(self.vault):
            raise Conflict
        return path.resolve().relative_to(self.vault).as_posix()

    def save(
        self,
        token: str,
        chat: int,
        path: Path,
        before: bytes | None,
        after: bytes,
        source: str,
        fallback: bool = False,
    ) -> None:
        relative = self.relative(path)
        if read_current(path) != before:
            raise Conflict
        with self.db:
            self.db.execute(
                "INSERT INTO operations VALUES (?,?,?,?,?,'writing',?,?,?)",
                (
                    token,
                    chat,
                    relative,
                    before,
                    after,
                    time.time(),
                    source,
                    int(fallback),
                ),
            )
        self.finish(token)

    def finish(self, token: str) -> Path:
        row = self.operation(token)
        if not row or row["status"] == "undone":
            raise Conflict
        path = self.vault / row["path"]
        self.relative(path)
        if row["status"] == "writing":
            current = read_current(path)
            if current != row["after"]:
                atomic_write(path, row["after"], row["before"])
            with self.db:
                self.db.execute(
                    "UPDATE operations SET status='saved' WHERE token=?", (token,)
                )
        return path

    def relocate(
        self, old: Path, new: Path, *, reviewed: tuple[bytes, bytes] | None = None
    ) -> None:
        """A move belongs to every version. Only an explicit review accepts new bytes."""
        previous, current = self.relative(old), self.relative(new)
        with self.db as db:
            if previous != current:
                if db.execute(
                    "SELECT 1 FROM operations WHERE status='saved' AND path=?",
                    (current,),
                ).fetchone():
                    raise Conflict
                db.execute(
                    "UPDATE operations SET path=? WHERE status='saved' AND path=?",
                    (current, previous),
                )
            if reviewed is not None:
                before, after = reviewed
                db.execute(
                    "UPDATE operations SET after=? WHERE status='saved' AND path=? AND after=?",
                    (after, current, before),
                )

    def reconcile(
        self, candidates: set[Path], ignore: tuple[str, ...]
    ) -> dict[Path, Path]:
        """Rebind missing captures only with unique, verifiable identity."""
        missing = {}
        occupied = set()
        for row in self.db.execute(
            "SELECT DISTINCT path FROM operations WHERE status='saved'"
        ):
            if not row["path"]:
                continue
            path = self.vault / row["path"]
            if (
                not path.is_relative_to(self.vault)
                or ".." in path.parts
                or excluded(path, self.vault, ignore)
            ):
                continue
            if path.exists():
                occupied.add(path)
            else:
                missing[path] = self.db.execute(
                    "SELECT after FROM operations WHERE path=? AND status='saved' ORDER BY rowid DESC LIMIT 1",
                    (row["path"],),
                ).fetchone()[0]
        if not missing:
            return {}
        keys = defaultdict(set)
        for old, data in missing.items():
            keys[hashlib.sha256(data).hexdigest()].add(old)
            if identity := capture_id(data):
                keys[identity].add(old)
        # Pre-ID notes may have been edited since capture. Match only a checksum-verified edition.
        folder = self.vault / "Raw/Notes"
        if folder.resolve() == folder:
            for snapshot in folder.glob("*.json"):
                if snapshot.is_symlink() or not is_available(snapshot):
                    continue
                try:
                    data = snapshot.read_bytes()
                    if hashlib.sha256(data).hexdigest() != snapshot.stem:
                        continue
                    record = json.loads(data)
                    old = self.vault / record["note"]
                    if old in missing and not capture_id(missing[old]):
                        keys[
                            hashlib.sha256(record["markdown"].encode()).hexdigest()
                        ].add(old)
                except (OSError, KeyError, AttributeError, ValueError, TypeError):
                    continue
        matches = defaultdict(set)
        versions = {}
        for path in candidates:
            if excluded(path, self.vault, ignore):
                continue
            if not is_available(path) or path.resolve() != path:
                return {}
            raw = read_current(path)
            if not raw:
                continue
            digest = hashlib.sha256(raw).hexdigest()
            identity = capture_id(raw)
            owners = keys.get(identity, set()) if identity else keys.get(digest, set())
            if not owners:
                continue
            for owner in owners:
                matches[owner].add(path)
            if len(owners) == 1 and path not in occupied:
                versions[path] = raw
        moves = {}
        for old, paths in matches.items():
            if len(paths) != 1:
                continue
            new = next(iter(paths))
            if (
                new in versions
                and not old.exists()
                and read_current(new) == versions[new]
            ):
                self.relocate(old, new)
                moves[old] = new
        return moves

    def undo(self, chat: int, token: str | None = None) -> Path | None:
        row = self.db.execute(
            """SELECT * FROM operations WHERE chat=? AND status='saved'
               AND (? IS NULL OR token=?) ORDER BY created DESC LIMIT 1""",
            (chat, token, token),
        ).fetchone()
        if not row:
            return None
        path = self.vault / row["path"]
        self.relative(path)
        if read_current(path) != row["after"]:
            raise Conflict
        if row["before"] is None:
            path.unlink()
        else:
            atomic_write(path, row["before"], row["after"])
        with self.db:
            self.db.execute(
                "UPDATE operations SET status='undone' WHERE token=?", (row["token"],)
            )
        return path

    def enqueue(
        self,
        update_id: int,
        chat: int,
        owner: int,
        message_id: int,
        payload: str,
        album: str | None,
        delay: float,
    ) -> str | None:
        with self.db as db:
            if db.execute(
                "SELECT 1 FROM messages WHERE update_id=? OR (chat=? AND message_id=?)",
                (update_id, chat, message_id),
            ).fetchone():
                return None
            group = (
                db.execute(
                    "SELECT token FROM jobs WHERE album=? AND chat=? AND owner=? AND status='queued'",
                    (album, chat, owner),
                ).fetchone()
                if album
                else None
            )
            due = time.time() + delay
            if group:
                token = group["token"]
                db.execute("UPDATE jobs SET due=? WHERE token=?", (due, token))
            else:
                token = secrets.token_urlsafe(10)
                db.execute(
                    "INSERT INTO jobs(token,chat,owner,album,status,due) VALUES (?,?,?,?,'queued',?)",
                    (token, chat, owner, album, due),
                )
            db.execute(
                "INSERT INTO messages VALUES (?,?,?,?,?)",
                (update_id, chat, message_id, token, payload),
            )
        return token

    def job(self, token: str) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM jobs WHERE token=?", (token,)).fetchone()

    def claim(self) -> sqlite3.Row | None:
        with self.db as db:
            row = db.execute(
                """SELECT * FROM jobs WHERE status IN ('queued','notify') AND due<=?
                              ORDER BY due LIMIT 1""",
                (time.time(),),
            ).fetchone()
            if row:
                db.execute(
                    "UPDATE jobs SET status='running' WHERE token=?", (row["token"],)
                )
        return row

    def schedule(
        self, token: str, status: str, *, delay: float = 0, result: str | None = None
    ) -> None:
        with self.db as db:
            if status == "done":
                db.execute("UPDATE messages SET payload=NULL WHERE token=?", (token,))
            db.execute(
                """UPDATE jobs SET status=?,due=?,result=coalesce(?,result),
                        attempts=attempts+? WHERE token=?""",
                (status, time.time() + delay, result, int(delay > 0), token),
            )

    def retry_enrichment(self, token: str) -> bool:
        with self.db as db:
            result = db.execute(
                """INSERT OR IGNORE INTO jobs (token,chat,owner,status,due,receipt,retry_of)
                SELECT ?,chat,owner,'queued',?,receipt,token FROM jobs WHERE token=? AND status='done'""",
                (secrets.token_urlsafe(10), time.time(), token),
            )
        return bool(result.rowcount)

    def retry(self, token: str, folder: str | None = None) -> bool:
        with self.db as db:
            changed = db.execute(
                """UPDATE jobs SET status='queued',attempts=0,due=?,
                                   folder=coalesce(?,folder) WHERE token=? AND status IN ('waiting','failed')""",
                (time.time(), folder, token),
            )
        return bool(changed.rowcount)
