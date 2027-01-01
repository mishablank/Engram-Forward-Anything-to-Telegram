"""Private X bookmark review and durable owner notifications."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from pathlib import Path

from telegram import Bot, CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.error import BadRequest

from .bookmarks import review_stem
from .journal import Conflict, atomic_write, read_current
from .wiki import _checked

FOLDER = Path("Maintenance/Private X Review")
OUTBOX = "bookmark-alerts"
DECISIONS = "bookmark-decisions"
DESTINATIONS = {"approve": "Approved", "keep": "Kept", "dismiss": "Dismissed"}
log = logging.getLogger("engram")


def filename(key: str) -> str:
    # Keep the permalink and post ID out of notifications.
    return f"{review_stem(key)}.md"


def card(stem: str) -> dict:
    token = stem.split()[-1]
    return {
        "text": (
            f"Review this X bookmark in 2brain.\n\n{FOLDER}/{stem}.md\n\n"
            "Approve sends the saved text to OpenAI and includes it in search, synthesis "
            "and digests. Keep private retains it outside search. Dismiss archives it privately."
        ),
        "reply_markup": InlineKeyboardMarkup(
            [
                [
                    InlineKeyboardButton(label, callback_data=f"x|{token}|{action}")
                    for action, label in (
                        ("approve", "Approve"),
                        ("keep", "Keep private"),
                        ("dismiss", "Dismiss"),
                    )
                ]
            ]
        ),
    }


async def choose(
    root: Path, state: Path, owners: set[int], query: CallbackQuery
) -> None:
    match = re.fullmatch(r"x\|([0-9a-f]{16})\|(approve|keep|dismiss)", query.data or "")
    message = query.message
    if (
        not match
        or not message
        or message.chat.type != "private"
        or owners != {query.from_user.id}
        or message.chat_id != query.from_user.id
    ):
        await query.answer("Unauthorized.", show_alert=True)
        return
    stem = f"X review {match[1]}"
    sent = _checked(state, state / OUTBOX / f"{stem}.sent")
    if read_current(sent) != str(message.message_id).encode():
        await query.answer("This review is unavailable.", show_alert=True)
        return
    choice = _checked(state, state / DECISIONS / f"{stem}.choice")
    if choice.exists():
        await query.answer("Already handled.")
        return
    body = read_current(_checked(root, root / FOLDER / f"{stem}.md"))
    if not body:
        await query.answer("Review note missing. Check 2brain.", show_alert=True)
        return
    if match[2] == "approve" and re.search(rb"`{3,}text\n\s*\n`{3,}\n$", body):
        await query.answer(
            "No source text to enrich. Check the original post.", show_alert=True
        )
        return
    try:
        atomic_write(
            choice, f"{match[2]} {hashlib.sha256(body).hexdigest()}".encode(), None
        )
    except Conflict:
        await query.answer("Already handled.")
        return
    await query.answer("Choice saved. Engram will update this message.")


def decision(root: Path, state: Path, key: str, text: str) -> tuple[str, Path, Path]:
    stem = review_stem(key)
    choice = _checked(state, state / DECISIONS / f"{stem}.choice")
    action, digest = choice.read_text().split()
    path = _checked(root, root / FOLDER / filename(key))
    dest = _checked(root, path.parent / DESTINATIONS[action] / path.name)
    body = read_current(path)
    if body is None:
        body = read_current(dest)
    elif dest.exists() and not path.samefile(dest):
        raise Conflict("Review destination occupied")
    if not body or hashlib.sha256(body).hexdigest() != digest:
        raise Conflict("Review changed after selection")
    # Only the immutable queued original may be sent for enrichment.
    if action == "approve" and (not text.strip() or f"\n{text}\n".encode() not in body):
        raise Conflict("Source differs from the reviewed post")
    return action, path, dest


def finish(state: Path, selection: tuple[str, Path, Path]) -> None:
    action, path, dest = selection
    dest.parent.mkdir(mode=0o700, exist_ok=True)
    if path.exists():
        if not dest.exists():
            os.link(path, dest, follow_symlinks=False)
        if not path.samefile(dest):
            raise Conflict("Review destination occupied")
        path.unlink()
    result = _checked(state, state / OUTBOX / f"{path.stem}.result")
    if read_current(result) is None:
        atomic_write(result, action.encode(), None)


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
            payload = card(event.stem)
        elif re.fullmatch(r"delay-[0-9]+", event.stem):
            payload = {
                "text": "X bookmark import is delayed. Engram will retry automatically."
            }
        else:
            continue
        sent = event.with_suffix(".sent")
        if read_current(sent) is None:
            reply = await tg.send_message(
                chat_id=next(iter(owners)), protect_content=True, **payload
            )
            atomic_write(sent, str(reply.message_id).encode(), None)
            if "reply_markup" in payload:
                atomic_write(sent.with_suffix(".display"), b"buttons", None)
        event.unlink(missing_ok=True)
    for sent in folder.glob("X review *.sent"):
        if not re.fullmatch(r"X review [0-9a-f]{16}", sent.stem) or sent.is_symlink():
            continue
        display = sent.with_suffix(".display")
        previous = read_current(display)
        choice = _checked(state, state / DECISIONS / sent.with_suffix(".choice").name)
        result = read_current(sent.with_suffix(".result"))
        status = result or (b"queued" if choice.exists() else b"buttons")
        if previous == status:
            continue
        if result:
            action = result.decode()
            label = {
                "approve": "Approved. Saved to Reading and queued for indexing.",
                "keep": "Kept private. Excluded from search and synthesis.",
                "dismiss": "Dismissed. Archived privately.",
            }[action]
            payload = {
                "text": f"{label}\n\n{FOLDER}/{DESTINATIONS[action]}/{sent.stem}.md"
            }
        elif status == b"queued":
            payload = {"text": f"Processing your choice for {sent.stem}…"}
        else:
            payload = card(sent.stem)
        try:
            await tg.edit_message_text(
                chat_id=next(iter(owners)), message_id=int(sent.read_text()), **payload
            )
        except BadRequest as exc:
            error = str(exc).lower()
            if (
                "message to edit not found" in error
                or "message can't be edited" in error
            ):
                reply = await tg.send_message(
                    chat_id=next(iter(owners)), protect_content=True, **payload
                )
                atomic_write(sent, str(reply.message_id).encode(), read_current(sent))
            elif "message is not modified" not in error:
                raise
        atomic_write(display, status, previous)


async def worker(state: Path, owners: set[int], tg: Bot) -> None:
    while True:
        try:
            await deliver(state, owners, tg)
        except Exception:  # Telegram may be temporarily unavailable.
            log.exception("Bookmark alert delivery deferred")
            await asyncio.sleep(60)
        else:
            await asyncio.sleep(5)
