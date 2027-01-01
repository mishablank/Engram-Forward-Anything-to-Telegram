"""Private Google Form intake via one read-only response spreadsheet."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit

import httpx

from .fetcher import JINA_READER, MAX_CHARS
from .inbox import reason
from .journal import Journal, read_current
from .note_writer import extract_urls

if TYPE_CHECKING:
    from .bot import BotState

log = logging.getLogger("engram")
SCOPE = "https://www.googleapis.com/auth/spreadsheets.readonly"
BLOCKED = (
    "internal",
    "local",
    "lan",
    "localhost",
    "home",
    "corp",
    "slack.com",
    "drive.google.com",
    "docs.google.com",
    "sharepoint.com",
    "notion.so",
)
SENSITIVE = re.compile(
    r"(?:^|[?&#;])(?:[^=&#;]*(?:token|password|secret|signature|credential|api[_-]?key)"
    r"|sig|key|auth|code|jwt|session|pwd|access|x-amz-[^=]+)\s*=",
    re.IGNORECASE,
)


class Reader:
    def __init__(self, sheet: str, credential: Path) -> None:
        from google.auth.transport.requests import AuthorizedSession
        from google.oauth2.service_account import Credentials

        if not re.fullmatch(r"[\w-]{20,100}", sheet, re.ASCII):
            raise ValueError("Invalid spreadsheet ID")
        self.url = f"https://sheets.googleapis.com/v4/spreadsheets/{sheet}/values/A:D"
        self.session = AuthorizedSession(
            Credentials.from_service_account_file(str(credential), scopes=[SCOPE])
        )
        self.session.trust_env = False

    def read(self) -> list:
        response = self.session.get(
            self.url,
            params={"valueRenderOption": "UNFORMATTED_VALUE"},
            timeout=20,
            allow_redirects=False,
        )
        if response.status_code != 200:
            raise RuntimeError(f"Google Sheets HTTP {response.status_code}")
        return response.json()["values"]


def validate(text: str) -> None:
    if (
        not text.strip()
        or len(text) > 12000
        or re.search(r"(?i)\b(?!https://)\w+://", text)
    ):
        raise ValueError("Expected text or public HTTPS links")
    urls = extract_urls(text)
    if len(urls) > 5 or text.lower().count("https://") != len(urls):
        raise ValueError("Unrecognized or excessive links")
    for url in urls:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".")
        if (
            parts.username is not None
            or parts.port not in (None, 443)
            or not re.fullmatch(r"[a-z0-9.-]+\.[a-z]{2,}", host)
            or any(host == d or host.endswith("." + d) for d in BLOCKED)
            or SENSITIVE.search(unquote(url))
            or "\\" in url
        ):
            raise ValueError("Unsupported or sensitive link")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            continue
        raise ValueError("IP literals are not supported")


def public_pages(urls: list[str]) -> dict[str, str]:
    # Untrusted links are read only through the fixed public reader, never by the VM.
    pages = {}
    for url in urls:
        validate(url)
        try:
            r = httpx.get(
                JINA_READER + url,
                follow_redirects=False,
                timeout=25,
                headers={"Accept": "text/markdown"},
                trust_env=False,
            )
            if r.status_code == 200:
                pages[url] = r.text.strip()[:MAX_CHARS]
        except httpx.HTTPError:
            continue
    return pages


def stage(journal: Journal, sheet: str, email: str, rows: list) -> tuple[int, int]:
    if (
        not rows
        or len(rows[0]) != 4
        or rows[0][2:] != ["Link or text", "Why save this?"]
    ):
        raise ValueError("Unexpected response sheet layout")
    added = rejected = 0
    with journal.db as db:
        db.execute("""CREATE TABLE IF NOT EXISTS form_inbox(
                       token TEXT PRIMARY KEY, body TEXT, attempts INTEGER DEFAULT 0)""")
        for row in rows[1:]:
            if not row:
                continue
            if (
                len(row) not in (3, 4)
                or not row[0]
                or not email
                or str(row[1]).casefold() != email.casefold()
                or not str(row[2]).strip()
            ):
                rejected += 1
                continue
            text = "\n\n".join(str(x).strip() for x in row[2:] if str(x).strip())
            try:
                validate(text)
            except ValueError:
                rejected += 1
                continue
            key = json.dumps([sheet, row[0], text]).encode()
            token = "gf-" + hashlib.sha256(key).hexdigest()[:32]
            added += db.execute(
                "INSERT OR IGNORE INTO form_inbox(token,body) VALUES(?,?)",
                (token, text),
            ).rowcount
    return added, rejected


async def drain(state: BotState) -> int:
    from .bot import _process_messages

    (owner,) = state.config.allowed_user_ids
    db = state.journal.db
    count = 0
    rows = db.execute(
        "SELECT token,body FROM form_inbox WHERE body IS NOT NULL ORDER BY attempts,rowid LIMIT 10"
    ).fetchall()
    for token, text in rows:
        try:
            operation = state.journal.operation(token)
            if not operation or operation["status"] == "writing":
                await _process_messages(
                    state,
                    [],
                    extra_text=text,
                    token=token,
                    chat_id=owner,
                    google_form=True,
                )
        except Exception as exc:  # noqa: BLE001 - isolate retries without logging response data
            log.error("Form capture deferred (%s)", type(exc).__name__)
            with db:
                db.execute(
                    "UPDATE form_inbox SET attempts=attempts+1 WHERE token=?", (token,)
                )
            continue
        with db:
            db.execute("UPDATE form_inbox SET body=NULL WHERE token=?", (token,))
        count += 1
    return count


async def recover(state: BotState, due: dict[str, float], *, now: float) -> None:
    from .bot import _process_messages

    (owner,) = state.config.allowed_user_ids
    rows = state.journal.db.execute(
        """SELECT o.* FROM operations o JOIN form_inbox f USING(token)
           WHERE o.status='saved' AND o.fallback=1 AND o.chat=? AND o.created<=?
           AND NOT EXISTS (SELECT 1 FROM operations n WHERE n.token=o.token||'-retry'
             OR (n.path=o.path AND n.rowid>o.rowid AND n.status!='undone'))
           ORDER BY o.created""",
        (owner, now - 300),
    ).fetchall()
    for row in rows:
        token = row["token"]
        if now < due.get(token, 0):
            continue
        due[token] = now + 3600
        path = state.config.base_dir / row["path"]
        try:
            if (
                not state.capture_target(path)
                or "enrichment failed" not in reason(row["after"].decode())
                or read_current(path) != row["after"]
            ):
                continue
            validate(row["source"])
            await _process_messages(
                state,
                [],
                extra_text=row["source"],
                replace_path=path,
                token=token + "-retry",
                chat_id=owner,
                google_form=True,
            )
            due.pop(token, None)
            log.info("Recovered form capture")
        except Exception as exc:  # noqa: BLE001 - one bad note must not stop intake
            log.warning("Form recovery deferred (%s)", type(exc).__name__)
        break


async def poll(state: BotState) -> None:
    sheet = os.environ["ENGRAM_RESPONSE_SHEET"]
    email = os.environ["ENGRAM_FORM_OWNER"]
    if len(state.config.allowed_user_ids) != 1:
        raise ValueError("Personal form requires a single vault owner")
    reader = Reader(
        sheet, Path(os.environ["CREDENTIALS_DIRECTORY"]) / "sheets-reader.json"
    )
    due: dict[str, float] = {}
    try:
        while True:
            try:
                rows = await asyncio.to_thread(reader.read)
                added, rejected = stage(state.journal, sheet, email, rows)
                if added or rejected:
                    log.info("Form rows queued %d, excluded %d", added, rejected)
            except Exception as exc:  # noqa: BLE001 - keep pending captures available during outages
                log.error("Form polling failed (%s)", type(exc).__name__)
            if state.journal.db.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='form_inbox'"
            ).fetchone():
                saved = await drain(state)
                if saved:
                    log.info("Form captures finished %d", saved)
                await recover(state, due, now=time.time())
            await asyncio.sleep(60)
    finally:
        reader.session.close()
