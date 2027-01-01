"""Private X bookmark review and durable owner notifications."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from pathlib import Path

from telegram import Bot

from .journal import Conflict, atomic_write, read_current
from .wiki import _checked

FOLDER = Path("Maintenance/Private X Review")
OUTBOX = "bookmark-alerts"
log = logging.getLogger("engram")


def filename(key: str) -> str:
    # Keep the permalink and post ID out of notifications.
    return f"X review {hashlib.sha256(key.encode()).hexdigest()[:16]}.md"


def enqueue(state: Path, name: str) -> None:
    folder = _checked(state, state / OUTBOX)
    pending = folder / f"{name}.pending"
    if not (folder / f"{name}.sent").exists() and not pending.exists():
        atomic_write(pending, b"", None)


def save(
    root: Path, state: Path, key: str, reason: str, text: str, fetched: str
) -> None:
    path = _checked(root, root / FOLDER / filename(key))
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    # Quote untrusted Markdown, including embedded code fences, as literal text.
    fence = "`" * max(3, 1 + max(map(len, re.findall(r"`+", text)), default=0))
    url = f"https://x.com/i/web/status/{key}"
    content = (
        f"# Private X review\n\n{reason}\n\nRetrieved {fetched}\n\n{url}\n\n"
        f"## Available source text\n\n{fence}text\n{text}\n{fence}\n"
    ).encode()
    before = read_current(path)
    if before is None:
        atomic_write(path, content, None)
    elif before != content:
        raise Conflict("Private review already edited")
    enqueue(state, path.stem)


async def deliver(state: Path, owners: set[int], tg: Bot) -> None:
    if len(owners) != 1 or min(owners) <= 0:
        raise ValueError("Bookmark notifications require a single private owner")
    folder = _checked(state, state / OUTBOX)
    for event in sorted(folder.glob("*.pending")):
        if event.is_symlink() or not event.is_file():
            continue
        if re.fullmatch(r"X review [0-9a-f]{16}", event.stem):
            message = (
                "An X bookmark needs your review. Open this note in 2brain.\n\n"
                f"{FOLDER}/{event.stem}.md"
            )
        elif re.fullmatch(r"delay-[0-9]+", event.stem):
            message = "X bookmark import is delayed. Engram will retry automatically."
        else:
            continue
        sent = event.with_suffix(".sent")
        if read_current(sent) is None:
            reply = await tg.send_message(
                chat_id=next(iter(owners)), text=message, protect_content=True
            )
            atomic_write(sent, str(reply.message_id).encode(), None)
        event.unlink(missing_ok=True)


async def worker(state: Path, owners: set[int], tg: Bot) -> None:
    while True:
        try:
            await deliver(state, owners, tg)
        except Exception:  # Telegram may be temporarily unavailable.
            log.exception("Bookmark alert delivery deferred")
            await asyncio.sleep(60)
        else:
            await asyncio.sleep(5)
