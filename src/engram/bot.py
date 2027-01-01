from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import socket
import sqlite3
import tempfile
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import timedelta
from logging.handlers import RotatingFileHandler
from pathlib import Path
from weakref import WeakValueDictionary

import httpx
from anthropic import Anthropic, AnthropicError, DefaultHttpxClient
from openai import OpenAI, OpenAIError
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from telegram.error import BadRequest, RetryAfter, TelegramError
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)
from telegram.request import HTTPXRequest

from . import claims, gitsafe, inbox, pending_store, wiki
from .config import (
    DEFAULT_CATEGORY,
    ENTITY_TYPE_FOLDERS,
    OPENAI_CAPTURE_MODEL,
    SUMMARY_MODEL,
    Config,
    load_config,
)
from .dedupe import find_semantic_duplicate
from .embeddings import OpenAIEmbedder, SemanticIndex, hybrid_search
from .entities import (
    entity_path,
    extract_entities,
    rebuild_entity_pages,
    upsert_entity_page,
)
from .fetcher import fetch_urls
from .inbox import find_pending, move_note, preview
from .journal import Conflict, Journal, atomic_write, capture_id, read_current
from .linker import Enrichment, answer_from_vault, enrich_note, photo_note
from .links import Links
from .note_writer import (
    EMBED_RE,
    CapturedMessage,
    build_content,
    build_filename,
    extract_urls,
    render_merge,
)
from .openai_capture import openai_http
from .pdf import extract_pdf_text
from .relinker import relink_note
from .retro import merge_duplicate_notes
from .vault import (
    SEARCH_EXCLUDES,
    VaultIndex,
    excluded,
    is_available,
    load_note_body,
    scan_vault,
    search_vault,
)
from .vision import ocr_image
from .whisper import transcribe

LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
DEFAULT_LOG_PATH = Path.home() / ".engram.log"
DEFAULT_STATE_DIR = Path.home() / ".engram"

for name in ("httpx", "httpcore"):
    logging.getLogger(name).setLevel(logging.WARNING)
log = logging.getLogger("engram")


class _SafeFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        # Emit known templates and numeric measurements only. Library exceptions
        # and HTTP errors can contain full request URLs, tokens and note text.
        safe = logging.makeLogRecord(record.__dict__.copy())
        if not record.name.startswith("engram"):
            safe.msg, safe.args = "Library event", ()
        elif record.args:
            safe.args = tuple(
                value if isinstance(value, (int, float)) else "[private]" for value in record.args
            )
        if record.exc_info and record.exc_info[0]:
            safe.msg = str(safe.msg) + " (" + record.exc_info[0].__name__ + ")"
        safe.exc_info = safe.exc_text = safe.stack_info = None
        return super().format(safe)


class _PrivateLog(RotatingFileHandler):
    def _open(self):
        return open(
            self.baseFilename,
            self.mode,
            encoding="utf-8",
            opener=lambda path, flags: os.open(path, flags, 0o600),
        )


def _attach_file_logging(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for candidate in [path, *(Path(f"{path}.{i}") for i in range(1, 4))]:
        if candidate.is_symlink():
            raise ValueError("Log path cannot be a symlink")
        if candidate.exists():
            candidate.chmod(0o600)
    root = logging.getLogger()
    if not root.handlers:
        root.addHandler(logging.StreamHandler())
    root.setLevel(logging.INFO)
    root.addHandler(_PrivateLog(path, maxBytes=5_000_000, backupCount=3, encoding="utf-8"))
    for handler in root.handlers:
        handler.setFormatter(_SafeFormatter(LOG_FORMAT))


def _error_message(exc: Exception) -> str:
    code = secrets.randbelow(1_000_000)
    log.error("Operation failed, reference %06d", code, exc_info=exc)
    return f"Operation failed. Reference {code:06d}."


VAULT_REFRESH_SECONDS = 600
OVERVIEW_QUIET_SECONDS = 45
OVERVIEW_MAX_WAIT_SECONDS = 180
MEDIA_GROUP_DEBOUNCE = 2.0
PENDING_TTL_SECONDS = 3600
SEARCH_RESULT_LIMIT = 8
TG_MESSAGE_CHAR_LIMIT = 4000
ASK_THREAD_TTL_SECONDS = 3600
ASK_THREAD_MAX_TURNS = 6


@dataclass
class _GroupBuffer:
    messages: list[Message] = field(default_factory=list)
    task: asyncio.Task | None = None


@dataclass
class _PendingCapture:
    messages: list[Message]
    extra_text: str = ""
    created_at: float = 0.0
    pending_files: list[Path] = field(default_factory=list)
    forward_info: dict | None = None
    owner: int | None = None
    chat_id: int | None = None


@dataclass
class _AskThread:
    turns: list[tuple[str, str]]  # (question, answer) pairs in chronological order
    created_at: float = 0.0
    sources: list[Path] = field(default_factory=list)


@dataclass
class _ReviewItem:
    path: Path
    owner: int
    chat_id: int
    version: bytes
    created_at: float = 0.0


class BotState:
    def __init__(
        self, config: Config, state_dir: Path | None = None, *, anthropic: Anthropic | None = None
    ):
        config.base_dir = config.base_dir.resolve()
        self.config = config
        self.anthropic = anthropic or Anthropic(api_key=config.anthropic_api_key)
        self.capture_client = (
            OpenAI(
                api_key=config.openai_api_key, max_retries=1, timeout=25, http_client=openai_http()
            )
            if config.capture_provider == "openai"
            else self.anthropic
        )
        self._vault_index: VaultIndex = VaultIndex()
        self._vault_loaded_at: float = 0.0
        self._media_groups: dict[str, _GroupBuffer] = {}
        self._pending: dict[str, _PendingCapture] = {}
        self._ask_threads: dict[tuple[int, int], _AskThread] = {}  # (chat_id, bot_msg_id) -> thread
        self._review_items: dict[str, _ReviewItem] = {}
        self._state_dir = state_dir
        self.journal = Journal(state_dir, config.base_dir, config.telegram_token.partition(":")[0])
        self._last_capture = self.journal.latest()
        self.workers: list[asyncio.Task] = []
        self.entities = asyncio.Queue()
        self.receipts = asyncio.Queue()
        self.ready = asyncio.Event()
        self._receipt_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self.writer = asyncio.Lock()
        self.media_slots = asyncio.Semaphore(3)
        self.album_downloads: dict[Path, asyncio.Task] = {}
        self.album_notes: dict[Path, tuple[str, Enrichment, Path | None]] = {}
        self.fetch_slots = asyncio.Semaphore(3)
        embedder = OpenAIEmbedder(api_key=config.openai_api_key) if config.openai_api_key else None
        self.dirty: set[Path] = set()
        self.index_ready = asyncio.Event()
        self.wiki_ready = asyncio.Event()
        self.ignore_dirs = (*SEARCH_EXCLUDES, *config.private_folders)
        self._semantic_index = SemanticIndex(
            config.base_dir,
            embedder,
            ignore_dirs=self.ignore_dirs,
            db_path=state_dir / "embeddings.db" if state_dir else None,
        )

    def receipt_lock(self, token: str) -> asyncio.Lock:
        # A receipt and its edits must stay ordered. Other captures can proceed.
        return self._receipt_locks.setdefault(token, asyncio.Lock())

    @property
    def _pending_path(self) -> Path | None:
        return None if self._state_dir is None else self._state_dir / "pending.json"

    @property
    def _pending_files_dir(self) -> Path | None:
        return None if self._state_dir is None else self._state_dir / "pending_files"

    def stash_pending_files(self, token: str, files: list[Path]) -> list[Path]:
        """Copy temp files into a stable per-token dir so they survive restarts.

        No-op when persistence is disabled (no state_dir).
        """
        if not files or self._pending_files_dir is None:
            return list(files)
        dest_dir = self._pending_files_dir / token
        dest_dir.mkdir(parents=True, exist_ok=True)
        out: list[Path] = []
        for src in files:
            if not src.exists():
                raise FileNotFoundError
            dest = dest_dir / src.name
            if dest == src:
                out.append(src)
                continue
            try:
                src.replace(dest)
            except OSError:
                shutil.copy2(src, dest)
                src.unlink(missing_ok=True)
            out.append(dest)
        return out

    def _drop_pending_files(self, token: str) -> None:
        if self._pending_files_dir is None:
            return
        directory = self._pending_files_dir / token
        self.album_notes.pop(directory, None)
        shutil.rmtree(directory, ignore_errors=True)

    def persist_pending(self, token: str | None = None) -> None:
        if self._state_dir is None:
            return
        items = self._pending if token is None else {token: self._pending[token]}
        with self.journal.db as db:
            for key, data in pending_store.serialize(items)["items"].items():
                db.execute("INSERT OR REPLACE INTO pending VALUES (?,?)", (key, json.dumps(data)))

    def load_pending(self, bot) -> int:
        path = self._pending_path
        if path and path.exists():
            old = pending_store.load(path, bot, _PendingCapture)
            for token, pending in old.items():
                if not token.replace("_", "").replace("-", "").isalnum():
                    continue
                if pending.messages:
                    chat = pending.messages[0].chat
                    if chat.type != "private":
                        continue
                    pending.owner = pending.chat_id = chat.id
                elif len(self.config.allowed_user_ids) == 1:
                    pending.owner = pending.chat_id = next(iter(self.config.allowed_user_ids))
                else:
                    continue
                if any(
                    not f.resolve().is_relative_to((self._pending_files_dir / token).resolve())
                    for f in pending.pending_files
                ):
                    continue
                self._pending[token] = pending
                self.persist_pending(token)
            if old and len(self._pending) == len(old):
                path.replace(path.with_suffix(".migrated"))
        items = {
            key: json.loads(data) for key, data in self.journal.db.execute("SELECT * FROM pending")
        }
        self._pending.update(pending_store.restore(items, bot, _PendingCapture))
        return len(self._pending)

    def complete_pending(self, token: str) -> None:
        with self.journal.db as db:
            db.execute("DELETE FROM pending WHERE token=?", (token,))
        entry = self._pending.pop(token, None)
        if entry and not self._state_dir:
            for path in entry.pending_files:
                path.unlink(missing_ok=True)
        self._drop_pending_files(token)

    def _cleanup_ask_threads(self) -> None:
        now = time.time()
        stale = [
            k for k, th in self._ask_threads.items() if now - th.created_at > ASK_THREAD_TTL_SECONDS
        ]
        for k in stale:
            self._ask_threads.pop(k, None)

    def _cleanup_review_items(self) -> None:
        now = time.time()
        stale = [
            t for t, it in self._review_items.items() if now - it.created_at > PENDING_TTL_SECONDS
        ]
        for t in stale:
            self._review_items.pop(t, None)

    def vault_index(self) -> VaultIndex:
        if not self.workers and time.time() - self._vault_loaded_at > VAULT_REFRESH_SECONDS:
            self.refresh_vault()
        return self._vault_index

    def permitted(self, path: Path) -> bool:
        return path.resolve().is_relative_to(self.config.base_dir.resolve()) and not excluded(
            path, self.config.base_dir, self.ignore_dirs
        )

    def capture_target(self, path: Path) -> bool:
        return self.permitted(path) and not excluded(
            path, self.config.base_dir, ("Synthesis", "Answers", *ENTITY_TYPE_FOLDERS.values())
        )

    def changed(self, path: Path, *, await_entities: bool = False) -> None:
        if not self.permitted(path):
            return
        self._vault_index.update(path)
        if self._semantic_index.enabled:
            self.dirty.add(path)
            self.index_ready.set()
        if not await_entities and path.relative_to(self.config.base_dir).parts[0] != "Synthesis":
            self.wiki_ready.set()

    def reconcile_paths(self) -> None:
        root = self.config.base_dir
        links = Links(root, self.ignore_dirs)
        candidates = {path for path in links.paths if self.capture_target(path)}
        moves = self.journal.reconcile(candidates, (*inbox.IGNORE_DIRS, *self.config.private_folders))
        if moves:
            self._last_capture = self.journal.latest()
            for path in links.redirect(moves):
                self.changed(path)
            self.wiki_ready.set()
            log.info("Reconciled %d renamed captures", len(moves))

    def refresh_vault(self, *, reconcile: bool = True) -> None:
        if reconcile:
            self.reconcile_paths()
        log.info("Scanning vault: %s", self.config.base_dir)
        self._vault_index = scan_vault(self.config.base_dir, self.ignore_dirs)
        self._vault_loaded_at = time.time()
        log.info(
            "Indexed %d notes, %d tags",
            len(self._vault_index.titles),
            len(self._vault_index.tags),
        )
        if self._semantic_index.enabled:
            try:
                self._semantic_index.refresh()
            except Exception:
                log.exception("Semantic index refresh failed; continuing without it")


def _truncate(text: str, limit: int = TG_MESSAGE_CHAR_LIMIT) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def _obsidian_link(vault_name: str, path: Path, base_dir: Path) -> str | None:
    try:
        rel = path.relative_to(base_dir)
    except ValueError:
        return None
    from urllib.parse import quote

    return f"obsidian://open?vault={quote(vault_name)}&file={quote(rel.as_posix())}"


def _is_authorized(state: BotState, update: Update) -> bool:
    user = update.effective_user
    chat = update.effective_chat
    return bool(
        user and user.id in state.config.allowed_user_ids and chat and chat.type == "private"
    )


async def _download_photo(message: Message, target_dir: Path, n: int) -> Path:
    photo = message.photo[-1]
    target_dir.mkdir(parents=True, exist_ok=True)
    filename = f"download-{n}.jpg"
    file = await photo.get_file()
    full_path = target_dir / filename
    await file.download_to_drive(full_path)
    return full_path


async def _download_document(message: Message) -> tuple[Path, str]:
    doc = message.document
    file = await doc.get_file()
    suffix = Path(doc.file_name or "file").suffix or ".bin"
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        await file.download_to_drive(tmp_path)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise
    return Path(tmp_path), (doc.file_name or f"document{suffix}")


def _extract_forward_info(messages: list[Message]) -> dict | None:
    """Pull forward-origin info from PTB v22 Message.forward_origin (or older fallbacks).

    Returns a dict with keys: 'from' (display string), 'date' (datetime|None),
    'message_id' (int|None). Returns None if no message is a forward.
    """
    for m in messages:
        origin = getattr(m, "forward_origin", None)
        if origin is not None:
            display: str | None = None
            msg_id: int | None = None
            chat = getattr(origin, "chat", None)
            if chat is not None:
                username = getattr(chat, "username", None)
                title = getattr(chat, "title", None)
                display = f"@{username}" if username else (title or None)
                msg_id = getattr(origin, "message_id", None)
            else:
                user = getattr(origin, "sender_user", None)
                if user is not None:
                    username = getattr(user, "username", None)
                    full_name = getattr(user, "full_name", None) or getattr(
                        user, "first_name", None
                    )
                    display = f"@{username}" if username else full_name
                else:
                    display = getattr(origin, "sender_user_name", None)
            return {
                "from": display,
                "date": getattr(origin, "date", None),
                "message_id": msg_id,
            }
        # Fallback for older PTB or when forward_origin is absent
        fwd_chat = getattr(m, "forward_from_chat", None)
        fwd_user = getattr(m, "forward_from", None)
        if fwd_chat is None and fwd_user is None:
            continue
        if fwd_chat is not None:
            username = getattr(fwd_chat, "username", None)
            title = getattr(fwd_chat, "title", None)
            display = f"@{username}" if username else (title or None)
            return {
                "from": display,
                "date": getattr(m, "forward_date", None),
                "message_id": getattr(m, "forward_from_message_id", None),
            }
        if fwd_user is not None:
            username = getattr(fwd_user, "username", None)
            full_name = getattr(fwd_user, "full_name", None) or getattr(
                fwd_user, "first_name", None
            )
            display = f"@{username}" if username else full_name
            return {
                "from": display,
                "date": getattr(m, "forward_date", None),
                "message_id": None,
            }
    return None


async def _download_voice(message: Message) -> Path:
    voice = message.voice or message.audio
    file = await voice.get_file()
    suffix = ".ogg" if message.voice else (Path(voice.file_name or "audio.ogg").suffix or ".ogg")
    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        await file.download_to_drive(tmp_path)
    except BaseException:
        Path(tmp_path).unlink(missing_ok=True)
        raise
    return Path(tmp_path)


def _short_content(text: str) -> bool:
    return (
        len(text) <= 280
        and text.isprintable()
        and not re.search(r"www\.|://|[<>\[\]`{}#]", text, re.IGNORECASE)
        and len(re.findall(r"[.!?。！？]+(?:\s|$)", text)) <= 2
    )


async def _prefetch_album_text(state: BotState, target: Path) -> None:
    directory = target.parent
    if state.config.folder_first:
        return
    rows = state.journal.db.execute(
        "SELECT message_id,payload FROM messages WHERE token=? ORDER BY message_id",
        (directory.name,),
    ).fetchall()
    if len(rows) < 2 or any(not r[1] or json.loads(r[1]).get("caption") for r in rows):
        return
    text = await asyncio.to_thread(ocr_image, target, state.capture_client)
    if not text:
        return
    atomic_write(target.with_suffix(".txt"), text.encode(), None)
    parts = [directory / f"incoming-{row[0]}.txt" for row in rows]
    if not all(p.exists() for p in parts):
        return
    raw = "\n\n".join(p.read_text(encoding="utf-8") for p in parts)
    if (
        not _short_content(raw.replace("\n", " "))
        or directory in state.album_notes
        or len(state.album_notes) >= 10
    ):
        return
    # Recheck membership after OCR. The queue still waits for late photos and captions.
    current = state.journal.db.execute(
        "SELECT count(*) FROM messages WHERE token=?", (directory.name,)
    ).fetchone()[0]
    if current != len(rows) or state.journal.job(directory.name)["status"] != "queued":
        return
    note, match = await asyncio.gather(
        asyncio.to_thread(
            enrich_note,
            raw,
            state.vault_index().context(raw),
            state.capture_client,
            {},
            state.config.categories,
            brief=True,
        ),
        _duplicate(state, None, raw),
    )
    if not note.failed:
        state.album_notes[directory] = (raw, note, match)


def _prefetch_album_photo(state: BotState, message: Message, directory: Path) -> None:
    # The final album order isn't known yet. Stage by message ID until it settles.
    target = directory / f"incoming-{message.message_id}.jpg"

    async def download() -> None:
        try:
            async with state.media_slots:
                directory.mkdir(parents=True, exist_ok=True)
                path = await _download_photo(message, directory, -message.message_id)
                path.replace(target)
                await _prefetch_album_text(state, target)
        except Exception:  # noqa: BLE001 - speculative work must never block normal capture
            log.warning("Album prefetch failed, retrying at capture")
        finally:
            state.album_downloads.pop(target, None)

    if len(state.album_downloads) < 10:
        state.album_downloads[target] = asyncio.create_task(download())


async def _stage_photos(
    state: BotState, photos: list[tuple[int, Message]], directory: Path, ocr: bool
) -> tuple[list[Path], str]:
    directory.mkdir(parents=True, exist_ok=True)

    async def stage(index: int, message: Message) -> tuple[Path, str]:
        target = directory / f"photo-{index}.jpg"
        if getattr(message, "media_group_id", None) and not target.exists():
            incoming = directory / f"incoming-{message.message_id}.jpg"
            task = state.album_downloads.get(incoming)
            if task:
                await task
            if incoming.exists():
                incoming.replace(target)
                if ocr and incoming.with_suffix(".txt").exists():
                    incoming.with_suffix(".txt").replace(target.with_suffix(".txt"))
        async with state.media_slots:
            if not target.exists():
                downloaded = await _download_photo(message, directory, index)
                downloaded.replace(target)
            if not ocr:
                return target, ""
            transcript = target.with_suffix(".txt")
            if not transcript.exists():
                text = await asyncio.to_thread(ocr_image, target, state.capture_client)
                if text:
                    atomic_write(transcript, text.encode(), None)
                return target, text or ""
            return target, transcript.read_text(encoding="utf-8")

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(stage(i, m)) for i, m in photos]
    results = [task.result() for task in tasks]
    return [path for path, _ in results], "\n\n".join(t for _, t in results if t)


def _copy_attachments(files: list[Path], target: Path, token: str) -> list[str]:
    names = []
    for path in files:
        name = f"{token}-{path.name}" if path.name.startswith("photo-") else path.name
        dest = target / name
        if dest.exists() and read_current(dest) != path.read_bytes():
            name = f"{token}-{path.name}"
            dest = target / name
        if not dest.exists():
            atomic_write(dest, path.read_bytes(), None)
        elif read_current(dest) != path.read_bytes():
            raise Conflict
        names.append(f"attachments/{name}")
    return names


async def _fetch_sources(state: BotState, urls: list[str]) -> dict[str, str]:
    async def fetch(url: str) -> dict[str, str]:
        async with state.fetch_slots:
            return await asyncio.to_thread(fetch_urls, [url])

    batches = await asyncio.gather(*(fetch(url) for url in urls[:5]))
    return {url: body for batch in batches for url, body in batch.items()}


async def _duplicate(state: BotState, title: str | None, body: str) -> Path | None:
    if (
        title is None
        and body.strip()
        and not state.config.folder_first
        and state._semantic_index.enabled
    ):
        recent = state.journal.recent_original(body)
        if recent:
            path = state.config.base_dir / recent["path"]
            try:
                if (
                    state.permitted(path)
                    and path.resolve() == state.config.base_dir.resolve() / recent["path"]
                    and path.stat().st_size == len(recent["after"])
                    and await asyncio.to_thread(read_current, path) == recent["after"]
                ):
                    log.info("Duplicate suggestion from unchanged capture")
                    return path
            except (Conflict, OSError, ValueError, RuntimeError):
                pass
    try:
        return await asyncio.to_thread(
            find_semantic_duplicate, state._semantic_index, state.capture_client, title, body
        )
    except Exception:
        log.exception("Semantic lookup unavailable")
        return None


async def _process_messages(
    state: BotState,
    messages: list[Message],
    *,
    extra_text: str = "",
    redo: bool = False,
    replace_path: Path | None = None,
    forced_folder: str | None = None,
    pending_files: list[Path] | None = None,
    forward_info: dict | None = None,
    token: str | None = None,
    chat_id: int = 0,
    google_form: bool = False,
) -> tuple[Path, str]:
    token = token or secrets.token_urlsafe(10)
    if state.journal.operation(token):
        async with state.writer:
            path = state.journal.finish(token)
            state.changed(path)
            state._last_capture[chat_id] = path
            return path, path.parent.name
    private = bool(
        (forced_folder and not state.permitted(state.config.base_dir / forced_folder))
        or (replace_path and not state.permitted(replace_path))
    )
    if replace_path:
        state.journal.relative(replace_path)
    previous = read_current(replace_path) if replace_path else None
    if replace_path:
        latest = state.journal.db.execute(
            "SELECT after FROM operations WHERE path=? AND status='saved' ORDER BY created DESC LIMIT 1",
            (state.journal.relative(replace_path),),
        ).fetchone()
        if previous is None or (latest and latest["after"] != previous):
            raise Conflict

    photos = [(i, m) for i, m in enumerate(messages, 1) if m.photo]
    parts = [m.text or m.caption for m in messages if m.text or m.caption]
    if extra_text.strip():
        parts.append(extra_text.strip())
    raw_text = "\n\n".join(parts)
    urls = (
        list(dict.fromkeys(extract_urls(raw_text))) if messages or replace_path or google_form else []
    )
    failed = False
    staged = []
    missing_ocr = 0
    photo_metadata = None
    temporary = None
    if photos:
        if state._pending_files_dir:
            directory = state._pending_files_dir / token
        else:
            temporary = tempfile.TemporaryDirectory()
            directory = Path(temporary.name)
        if (
            len(photos) == 1
            and not (
                private or raw_text.strip() or redo or replace_path or state.config.folder_first
            )
            and state.config.capture_provider == "openai"
            and not (directory / f"photo-{photos[0][0]}.txt").exists()
        ):
            # Only combine when the entire title list fits the normal retrieval budget.
            # Larger vaults need the transcript first to select the relevant titles.
            photo_index = state.vault_index().context("")
            if len(photo_index.titles) == len(state.vault_index().titles):
                staged, _ = await _stage_photos(state, photos, directory, False)
                async with state.media_slots:
                    raw_text, photo_metadata = await asyncio.to_thread(
                        photo_note,
                        staged[0],
                        photo_index,
                        state.capture_client,
                        state.config.categories,
                    )
                if raw_text:
                    atomic_write(staged[0].with_suffix(".txt"), raw_text.encode(), None)
        if not raw_text.strip() or private:
            staged, recognized = await _stage_photos(state, photos, directory, not private)
            if not private:
                missing_ocr = sum(not image.with_suffix(".txt").exists() for image in staged)
            if recognized:
                raw_text = recognized

    folder = DEFAULT_CATEGORY
    title = None
    body_text = raw_text
    related, tags = [], []
    source_type = "image" if photos else "other"
    reasons = [] if private else ["No readable source text"]
    candidate = None
    brief = False
    fetched = {}
    if raw_text.strip() and not private:
        media = bool(photos or (extra_text and not messages))
        short_input = raw_text.replace("\n\n", " ") if media else raw_text
        if photos:
            short_input = short_input.replace("\n", " ")
        brief = (
            not (redo or replace_path or urls)
            and not state.config.folder_first
            and (
                media
                or (
                    len(messages) == 1
                    and messages[0].text == raw_text
                    and not (forward_info or _extract_forward_info(messages))
                )
            )
            and _short_content(short_input)
        )

        async def enrich() -> tuple[Enrichment, Path | None]:
            nonlocal fetched
            if brief and staged:
                early = state.album_notes.pop(directory, None)
                if early and early[0] == raw_text:
                    return early[1], early[2]
            if google_form and urls:
                from .forms import public_pages

                fetched = await asyncio.to_thread(public_pages, urls)
            else:
                fetched = await _fetch_sources(state, urls) if urls else {}
            index = state.vault_index().context(raw_text + " " + " ".join(fetched.values())[:4000])
            if brief and photo_metadata and index.titles == photo_index.titles:
                return photo_metadata, await _duplicate(state, None, raw_text)
            request = asyncio.to_thread(
                enrich_note,
                raw_text,
                index,
                state.capture_client,
                fetched,
                state.config.categories,
                redo=redo,
                brief=brief,
            )
            if brief:
                # The whole note is known before its title. Only exact URLs auto-merge.
                note, match = await asyncio.gather(request, _duplicate(state, None, raw_text))
                return note, match
            return await request, None

        if photos and not staged:
            async with asyncio.TaskGroup() as group:
                download = group.create_task(_stage_photos(state, photos, directory, False))
                enrichment, candidate = await enrich()
            staged, _ = download.result()
        else:
            enrichment, candidate = await enrich()
        failed = enrichment.failed
        if failed and replace_path:
            raise RuntimeError("Enrichment unavailable, previous note retained")
        reasons = inbox.review_reasons(
            enrichment, raw_text, urls, fetched, state.config.categories, forced_folder
        )
        if "Check the filing category" not in reasons:
            folder = enrichment.folder
        title = enrichment.title or None
        body_text = enrichment.summary or raw_text
        if google_form and not failed and urls:
            first, _, context = raw_text.partition("\n\n")
            if first not in urls:
                context = raw_text
            if context.strip() and context.strip() not in body_text:
                quoted = "\n".join(f"> {line}" for line in context.strip().splitlines())
                body_text = f"{body_text}\n\n{quoted}"
        if brief and media and raw_text not in body_text:
            original = f"- **Report** · Captured text · {raw_text}"
            points = [claims.parse(line) for line in body_text.splitlines()]
            if not failed and points and all(p and p[2] in raw_text for p in points):
                body_text = f"{body_text}\n{original}"
            else:
                body_text = original
        related, tags = list(enrichment.related), enrichment.tags
        source_type = "image" if photos and brief else enrichment.source_type

    if forced_folder is not None:
        folder = forced_folder
    if missing_ocr:
        reasons.append(f"Missing OCR for {missing_ocr} of {len(staged)} images")

    root = state.config.base_dir
    if not private and (root / "Raw/Notes").is_dir() and state.capture_target(root / folder):
        originals = [*staged, *(pending_files or [])]
        if state._pending_files_dir and extra_text and not originals:
            document = state._pending_files_dir / token / f"{token}.txt"
            if document.is_file():
                originals.append(document)
        await asyncio.to_thread(wiki.archive, root, token, raw_text, fetched, originals)

    if (
        not brief
        and not private
        and not failed
        and not redo
        and not replace_path
        and body_text.strip()
        and not any(state.vault_index().find_by_url(u) for u in urls)
    ):
        candidate = await _duplicate(state, title, body_text)

    async with state.writer:
        existing = replace_path
        if not existing and not private and not failed and not redo:
            idx = state.vault_index()
            existing = idx.find_by_url(urls[0]) if len(urls) == 1 else None
            suggestion = (idx.find_by_title(title) if title else None) or candidate
            if (
                not existing
                and suggestion
                and state.capture_target(suggestion)
                and is_available(suggestion)
            ):
                if state.config.folder_first:
                    existing = suggestion
                else:
                    reasons.append("Check a possible duplicate")
                    related.append(suggestion)
        if (
            existing
            and not replace_path
            and (not state.capture_target(existing) or not is_available(existing))
        ):
            existing = None
            reasons.append("Previous note unavailable")
        if existing and not replace_path and reasons and (not forced_folder or failed or missing_ocr):
            existing = None
        dest = existing.parent if existing else state.config.base_dir / folder
        state.journal.relative(dest / "attachments")
        images = await asyncio.to_thread(_copy_attachments, staged, dest / "attachments", token)
        files = await asyncio.to_thread(
            _copy_attachments, pending_files or [], dest / "attachments", token
        )
        info = forward_info or _extract_forward_info(messages) or {}
        capture = CapturedMessage(
            text=body_text,
            title=title,
            source_urls=urls,
            images=images,
            attachments=files,
            source_type=source_type,
            forwarded_from=info.get("from"),
            forwarded_at=info.get("date"),
            original_message_id=info.get("message_id"),
            review_pending=bool(reasons),
            review_reason=", ".join(reasons),
            source="google-form" if google_form else "telegram",
            capture_id=capture_id(previous or b"") or hashlib.sha256(token.encode()).hexdigest(),
        )
        links = Links(root, state.ignore_dirs)
        path = existing or build_filename(capture, dest)
        related = links.related(path, related)
        if not private and not failed:
            capture.text = links.validate(capture.text)
            body_text = capture.text
        operation = ""
        if existing and not replace_path:
            previous = read_current(existing)
            if previous is None:
                raise Conflict
            content, merged = await asyncio.to_thread(
                render_merge, previous.decode(), capture, state.anthropic
            )
            if merged:
                content = links.validate(content)
            operation = " (merged)" if merged else " (appended)"
        else:
            content = build_content(capture, related=related, tags=tags)
            if previous:
                for embed in EMBED_RE.findall(previous.decode()):
                    if embed not in content:
                        content += "\n" + embed + "\n"
        try:
            state.journal.save(token, chat_id, path, previous, content.encode(), raw_text, failed)
        except Conflict:
            if (google_form and replace_path) or state.journal.operation(token):
                raise
            capture.review_pending = True
            capture.review_reason = "Concurrent edit prevented a safe merge"
            capture.capture_id = hashlib.sha256(token.encode()).hexdigest()
            path = build_filename(capture, dest)
            content = build_content(capture, related=related, tags=tags)
            state.journal.save(token, chat_id, path, None, content.encode(), raw_text, failed)
            operation = " (review)"
        if not (google_form and replace_path):
            state._last_capture[chat_id] = path
        extract = bool(state.workers and not failed and body_text.strip() and state.permitted(path))
        state.changed(path, await_entities=extract)
        if temporary:
            temporary.cleanup()
        if extract:
            state.entities.put_nowait((path, token, body_text))
        if missing_ocr:
            operation += f" ({missing_ocr}/{len(staged)} without OCR text)"
        return path, dest.relative_to(state.config.base_dir).as_posix() + operation


def _folder_keyboard(token: str, categories: tuple[str, ...]) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(c, callback_data=f"f|{token}|{i}")] for i, c in enumerate(categories)
    ]
    return InlineKeyboardMarkup(rows)


def _review_keyboard(token: str, categories: tuple[str, ...]) -> InlineKeyboardMarkup:
    move_buttons = [
        InlineKeyboardButton(f"→ {c}", callback_data=f"r|{token}|mv|{i}")
        for i, c in enumerate(categories)
    ]
    move_rows: list[list[InlineKeyboardButton]] = []
    for i in range(0, len(move_buttons), 2):
        move_rows.append(move_buttons[i : i + 2])
    action_row = [
        InlineKeyboardButton("✅ Reviewed", callback_data=f"r|{token}|mark"),
        InlineKeyboardButton("⏭ Skip", callback_data=f"r|{token}|skip"),
        InlineKeyboardButton("🗑 Delete", callback_data=f"r|{token}|del"),
    ]
    return InlineKeyboardMarkup(move_rows + [action_row])


async def _ask_folder(
    state: BotState,
    send: Callable[..., Awaitable],
    messages: list[Message],
    *,
    extra_text: str = "",
    pending_files: list[Path] | None = None,
    forward_info: dict | None = None,
    owner: int | None = None,
    chat_id: int | None = None,
    token: str | None = None,
) -> str:
    token = token or secrets.token_urlsafe(8)
    if forward_info is None:
        forward_info = _extract_forward_info(messages)
    stashed = state.stash_pending_files(token, list(pending_files or []))
    state._pending[token] = _PendingCapture(
        messages=messages,
        extra_text=extra_text,
        created_at=time.time(),
        pending_files=stashed,
        forward_info=forward_info,
        owner=owner,
        chat_id=chat_id,
    )
    state.persist_pending(token)
    kb = _folder_keyboard(token, state.config.categories)
    await send("Choose a folder:", reply_markup=kb)
    return token


TEXT_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".text",
    ".log",
    ".csv",
    ".tsv",
    ".json",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".conf",
    ".env",
    ".xml",
    ".html",
    ".htm",
    ".rst",
    ".org",
    ".tex",
    ".py",
    ".js",
    ".ts",
    ".tsx",
    ".jsx",
    ".sh",
    ".bash",
    ".zsh",
    ".go",
    ".rs",
    ".java",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".rb",
    ".css",
    ".scss",
    ".sass",
    ".sql",
}

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
DOC_MIMES = ("application/msword", "application/x-msword")


def extract_docx_text(path: Path) -> str:
    from docx import (
        Document,  # imported lazily so tests can monkeypatch this module-level fn
    )

    document = Document(str(path))
    parts: list[str] = [p.text for p in document.paragraphs if p.text]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append("\t".join(cells))
    return "\n".join(parts).strip()


def extract_doc_text(path: Path) -> str:
    """Extract text from a legacy .doc via macOS textutil."""
    import subprocess

    result = subprocess.run(
        ["textutil", "-convert", "txt", "-stdout", str(path)],
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"textutil failed (rc={result.returncode}): {result.stderr.decode('utf-8', 'replace')}"
        )
    return result.stdout.decode("utf-8", "replace").strip()


def _classify_document(mime: str, name: str) -> str:
    """Return one of: 'pdf', 'docx', 'doc', 'text', 'unsupported'."""
    lower = name.lower()
    if mime == "application/pdf" or lower.endswith(".pdf"):
        return "pdf"
    if mime == DOCX_MIME or lower.endswith(".docx"):
        return "docx"
    if mime in DOC_MIMES or lower.endswith(".doc"):
        return "doc"
    if mime.startswith("text/"):
        return "text"
    ext = Path(lower).suffix
    if ext in TEXT_EXTENSIONS:
        return "text"
    return "unsupported"


def _intake(state: BotState, update: Update) -> bool:
    message = update.message
    if not message or not _is_authorized(state, update):
        return False
    if message.text and message.text.startswith("/"):
        return False
    if message.reply_to_message:
        key = message.chat_id, message.reply_to_message.message_id
        state._cleanup_ask_threads()
        if key in state._ask_threads:
            return False
    if not (
        message.text
        or message.photo
        or message.document
        or message.voice
        or message.audio
        or message.caption
    ):
        return False
    if (
        message.document
        and _classify_document(
            (message.document.mime_type or "").lower(), message.document.file_name or ""
        )
        == "unsupported"
    ):
        return False
    album = message.media_group_id if message.photo else None
    token = state.journal.enqueue(
        update.update_id,
        message.chat_id,
        update.effective_user.id,
        message.message_id,
        message.to_json(),
        album,
        MEDIA_GROUP_DEBOUNCE if album else 0,
    )
    if token:
        if album and state.workers and not state.config.folder_first and state._pending_files_dir:
            _prefetch_album_photo(state, message, state._pending_files_dir / token)
        state.ready.set()
        state.receipts.put_nowait(token)
    return True


class CaptureQueue(asyncio.Queue):
    """The poller awaits put before acknowledging its batch of updates."""

    def __init__(self, state: BotState):
        super().__init__()
        self.state = state

    async def put(self, item: object) -> None:
        if isinstance(item, Update) and _intake(self.state, item):
            return
        await super().put(item)


async def _receipt(state: BotState, tg: Bot, token: str) -> None:
    async with state.receipt_lock(token):
        job = state.journal.job(token)
        if (
            job["receipt"]
            or job["status"] in ("done", "failed", "waiting")
            or job["owner"] not in state.config.allowed_user_ids
        ):
            return
        payload = state.journal.db.execute(
            "SELECT payload FROM messages WHERE token=? LIMIT 1", (token,)
        ).fetchone()[0]
        media = any(key in json.loads(payload) for key in ("document", "voice", "audio", "photo"))
        try:
            sent = await tg.send_message(
                chat_id=job["chat"],
                text="Received · downloading" if media else "Captured · organizing",
            )
        except Exception:
            log.exception("Receipt delivery failed")
            return
        with state.journal.db as db:
            db.execute("UPDATE jobs SET receipt=? WHERE token=?", (sent.message_id, token))


async def _receipt_worker(state: BotState, tg: Bot) -> None:
    while True:
        token = await state.receipts.get()
        try:
            await _receipt(state, tg, token)
        except Exception:
            log.exception("Receipt failed")
        finally:
            state.receipts.task_done()


async def _progress(
    state: BotState, tg: Bot, token: str, text: str, keyboard: InlineKeyboardMarkup | None = None
) -> None:
    async with state.receipt_lock(token):
        job = state.journal.job(token)
        kwargs = {
            "chat_id": job["chat"],
            "text": text,
            "reply_markup": keyboard,
            "disable_web_page_preview": True,
        }
        if job["receipt"]:
            try:
                await tg.edit_message_text(message_id=job["receipt"], **kwargs)
            except BadRequest as exc:
                if "message is not modified" not in str(exc).lower():
                    raise
        else:
            sent = await tg.send_message(**kwargs)
            with state.journal.db as db:
                db.execute("UPDATE jobs SET receipt=? WHERE token=?", (sent.message_id, token))


async def _prepare(
    state: BotState, messages: list[Message], token: str, private: bool = False
) -> _PendingCapture:
    first = messages[0]
    pending = _PendingCapture(
        messages, created_at=time.time(), forward_info=_extract_forward_info(messages)
    )
    if not (first.document or first.voice or first.audio):
        return pending
    directory = state._pending_files_dir / token if state._pending_files_dir else None
    pending.messages = []
    voice = bool(first.voice or first.audio)
    if voice:
        kind = "voice"
    else:
        doc = first.document
        kind = _classify_document((doc.mime_type or "").lower(), doc.file_name or "")
    suffix = {"docx": ".docx", "doc": ".doc", "pdf": ".pdf", "text": ".txt", "voice": ".ogg"}[kind]
    if first.audio:
        suffix = Path(first.audio.file_name or "").suffix or ".mp3"
    staged = directory / (token + suffix) if directory else None
    if staged and staged.exists():
        path = staged
    else:
        path = await _download_voice(first) if voice else (await _download_document(first))[0]
        if staged:
            directory.mkdir(parents=True, exist_ok=True)
            try:
                await asyncio.to_thread(
                    atomic_write, staged, await asyncio.to_thread(path.read_bytes), None
                )
            finally:
                path.unlink(missing_ok=True)
            path = staged
    if voice and private:
        pending.pending_files = [path]
        text = ""
    elif voice:
        if not state.config.openai_api_key:
            raise RuntimeError("Voice transcription is disabled")
        duration = getattr(first.voice or first.audio, "duration", None)
        if isinstance(duration, timedelta):
            duration = duration.total_seconds()
        if state.config.capture_provider == "openai" and duration and 0 < duration <= 60:
            text = await asyncio.to_thread(
                transcribe,
                path,
                state.config.openai_api_key,
                duration=duration,
                client=state.capture_client,
            )
        else:
            text = await asyncio.to_thread(transcribe, path, state.config.openai_api_key)
        if not text:
            raise RuntimeError("Transcription failed")
        if directory:
            pending.pending_files = [path]
        else:
            path.unlink(missing_ok=True)
    elif kind == "text":
        text = await asyncio.to_thread(path.read_text, encoding="utf-8", errors="replace")
        if not directory:
            path.unlink(missing_ok=True)
    else:
        pending.pending_files = [path]
        extractor = {"pdf": extract_pdf_text, "docx": extract_docx_text, "doc": extract_doc_text}[
            kind
        ]
        try:
            text = await asyncio.to_thread(extractor, path)
        except Exception:
            log.exception("Document extraction failed")
            text = ""
    pending.extra_text = "\n\n".join(x for x in (first.caption, text) if x)
    if not pending.extra_text.strip() and not pending.pending_files:
        raise ValueError("Empty document")
    return pending


def _saved_keyboard(token: str, *, retry: bool = False, move: bool = True) -> InlineKeyboardMarkup:
    buttons = [
        InlineKeyboardButton("Open", callback_data=f"c|{token}|open"),
        InlineKeyboardButton("Undo", callback_data=f"c|{token}|undo"),
    ]
    if move:
        buttons.insert(1, InlineKeyboardButton("Move", callback_data=f"c|{token}|move"))
    if retry:
        buttons.append(InlineKeyboardButton("Retry", callback_data=f"c|{token}|retry"))
    return InlineKeyboardMarkup([buttons])


async def _run_job(state: BotState, tg: Bot, job: sqlite3.Row) -> None:
    journal = state.journal
    token = job["token"]
    if job["owner"] not in state.config.allowed_user_ids:
        journal.schedule(token, "blocked")
        return
    if job["status"] == "notify":
        result = json.loads(job["result"])
        operation = journal.operation(token)
        if operation["status"] == "saved":
            await _progress(
                state,
                tg,
                token,
                result["text"],
                _saved_keyboard(
                    token, retry=bool(operation["fallback"]), move=operation["before"] is None
                ),
            )
        journal.schedule(token, "done")
        return
    replacement = None
    if journal.operation(token):
        pending = _PendingCapture([])
    elif job["retry_of"]:
        source = journal.operation(job["retry_of"])
        if not source or source["status"] != "saved":
            raise Conflict
        replacement = state.config.base_dir / source["path"]
        if read_current(replacement) != source["after"]:
            raise Conflict
        pending = _PendingCapture([], extra_text=source["source"])
    else:
        rows = journal.db.execute(
            "SELECT payload FROM messages WHERE token=? ORDER BY message_id", (token,)
        )
        messages = [Message.de_json(json.loads(r[0]), tg) for r in rows]
        if state.config.folder_first and not job["folder"]:
            await _progress(
                state,
                tg,
                token,
                "Choose a folder:",
                _folder_keyboard(token, state.config.categories),
            )
            journal.schedule(token, "waiting")
            return
        private = bool(job["folder"] and not state.permitted(state.config.base_dir / job["folder"]))
        pending = await _prepare(state, messages, token, private)
    path, folder = await _process_messages(
        state,
        pending.messages,
        extra_text=pending.extra_text,
        pending_files=pending.pending_files,
        forward_info=pending.forward_info,
        forced_folder=job["folder"],
        token=token,
        chat_id=job["chat"],
        replace_path=replacement,
    )
    reason = inbox.reason(journal.operation(token)["after"].decode())
    status = f"Saved for review · {reason}" if reason else "Saved"
    relative = path.relative_to(state.config.base_dir)
    parent = relative.parent.as_posix()
    detail = folder.removeprefix(parent) if folder.startswith(parent) else ""
    result = json.dumps({"text": f"{status} to {relative.as_posix()}{detail}"})
    journal.schedule(token, "notify", result=result)
    state._drop_pending_files(token)
    state.ready.set()


async def _capture_worker(state: BotState, tg: Bot) -> None:
    while True:
        job = state.journal.claim()
        if not job:
            state.ready.clear()
            try:
                async with asyncio.timeout(0.25):
                    await state.ready.wait()
            except TimeoutError:
                pass
            continue
        try:
            await _run_job(state, tg, job)
        except Exception as exc:  # noqa: BLE001 - isolate each queued capture
            message = _error_message(exc)
            token = job["token"]
            if job["status"] == "notify":
                delay = 2 ** min(job["attempts"], 8)
                if isinstance(exc, RetryAfter):
                    wait = exc.retry_after
                    seconds = wait.total_seconds() if isinstance(wait, timedelta) else wait
                    delay = max(delay, seconds + 0.5)
                state.journal.schedule(token, "notify", delay=delay)
            elif job["attempts"] < 2 and not isinstance(exc, (Conflict, ValueError)):
                state.journal.schedule(token, "queued", delay=2 ** job["attempts"])
            else:
                state.journal.schedule(token, "failed")
                try:
                    keyboard = InlineKeyboardMarkup(
                        [[InlineKeyboardButton("Retry", callback_data=f"c|{token}|retry")]]
                    )
                    await _progress(state, tg, token, message + " Original retained.", keyboard)
                except Exception:
                    log.exception("Could not deliver retry button")


async def _wiki_worker(state: BotState) -> None:
    while True:
        path, token, body = await state.entities.get()
        try:
            entities = await asyncio.to_thread(extract_entities, state.capture_client, path.stem, body)
            async with state.writer:
                row = state.journal.operation(token)
                path = state.config.base_dir / row["path"]
                if row["status"] != "saved" or not state.capture_target(path) or not is_available(path):
                    continue
                links = Links(state.config.base_dir, state.ignore_dirs)
                reference = links.reference(path, full=True)
                if not reference:
                    continue
                for entity in entities:
                    target = entity_path(state.config.base_dir, entity)
                    if not state.permitted(target) or (
                        target.exists() and not is_available(target)
                    ):
                        continue
                    written = await asyncio.to_thread(
                        upsert_entity_page, state.config.base_dir, entity, reference
                    )
                    state.changed(written, await_entities=True)
        except Exception:
            log.exception("Entity update failed")
        finally:
            state.entities.task_done()
            state.wiki_ready.set()


async def _synthesis_worker(state: BotState) -> None:
    loop = asyncio.get_running_loop()

    def publish(path: Path) -> None:
        loop.call_soon_threadsafe(state.changed, path)

    # Coalesce expensive whole-folder reviews during a burst of related captures.
    deadline = None
    while True:
        wait = VAULT_REFRESH_SECONDS
        if deadline is not None:
            wait = min(wait, OVERVIEW_QUIET_SECONDS, max(0, deadline - loop.time()))
        try:
            async with asyncio.timeout(wait):
                await state.wiki_ready.wait()
        except TimeoutError:
            pass
        defer = state.wiki_ready.is_set() and (deadline is None or loop.time() < deadline)
        state.wiki_ready.clear()
        started = time.monotonic()
        if not defer:
            deadline = None
        try:
            stats = await asyncio.to_thread(
                wiki.run_maintenance,
                state.config,
                state._state_dir,
                on_publish=publish,
                defer_overviews=defer,
            )
            if stats.get("deferred") and deadline is None:
                deadline = loop.time() + OVERVIEW_MAX_WAIT_SECONDS
            log.info(
                "Wiki completed in %.3fs: %d published, %d failed, %d unavailable",
                time.monotonic() - started,
                stats["written"],
                stats["failures"],
                stats["unavailable"],
            )
        except Exception:
            log.exception("Background wiki maintenance failed")


async def _bookmark_worker(state: BotState, endpoint: Path) -> None:
    # The cloud runner holds the exclusive state lock. Remove sockets left by a crash.
    loop = asyncio.get_running_loop()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as listener:
            if endpoint.is_socket() and not endpoint.is_symlink():
                endpoint.unlink()
            listener.bind(str(endpoint))
            try:
                endpoint.chmod(0o600)
                listener.setblocking(False)
                while True:
                    key = await loop.sock_recv(listener, 21)
                    if not re.fullmatch(rb"[0-9]{1,20}", key):
                        continue
                    path = state.config.base_dir / "Reading" / f"X bookmark {key.decode()}.md"
                    async with state.writer:
                        if path.is_file() and path.resolve() == path:
                            state.changed(path)
            finally:
                endpoint.unlink(missing_ok=True)
    except OSError:
        log.exception("Bookmark notifications unavailable, using vault reconciliation")


async def _index_worker(state: BotState) -> None:
    while True:
        try:
            remaining = state._vault_loaded_at + VAULT_REFRESH_SECONDS - time.time()
            if remaining <= 0:
                async with state.writer:
                    state.reconcile_paths()
                    state._vault_index = await asyncio.to_thread(
                        scan_vault, state.config.base_dir, state.ignore_dirs
                    )
                    state._vault_loaded_at = time.time()
                if state._semantic_index.enabled:
                    await asyncio.to_thread(state._semantic_index.refresh)
                continue
            try:
                async with asyncio.timeout(remaining):
                    await state.index_ready.wait()
            except TimeoutError:
                continue
            # Drain changes already queued in this event-loop turn without a fixed delay.
            await asyncio.sleep(0)
            state.index_ready.clear()
            paths, state.dirty = state.dirty, set()
            if paths:
                started = time.monotonic()
                await asyncio.to_thread(state._semantic_index.update, paths)
                if any(path.name.startswith("X bookmark ") for path in paths):
                    log.info("Bookmark index batch completed in %.3fs", time.monotonic() - started)
            elif state._semantic_index.enabled:
                await asyncio.to_thread(state._semantic_index.refresh)
        except Exception:
            log.exception("Index update failed, scheduling reconciliation")
            state._vault_loaded_at = 0
            await asyncio.sleep(5)


async def start_workers(state: BotState, tg: Bot) -> None:
    with state.journal.db as db:
        db.execute("""UPDATE jobs SET status=CASE WHEN result IS NULL THEN 'queued' ELSE 'notify' END
                    WHERE status='running'""")
    for job in state.journal.db.execute(
        "SELECT token FROM jobs WHERE status='queued' AND receipt IS NULL"
    ):
        state.receipts.put_nowait(job["token"])
    state.workers = [asyncio.create_task(_capture_worker(state, tg)) for _ in range(3)]
    if state._state_dir and (state._state_dir / "cloud-ready.json").is_file():
        from . import bookmark_alerts

        endpoint = state._state_dir / "bookmarks.sock"
        state.workers.append(asyncio.create_task(_bookmark_worker(state, endpoint)))
        state.workers.append(
            asyncio.create_task(
                bookmark_alerts.worker(state._state_dir, state.config.allowed_user_ids, tg)
            )
        )
    if os.environ.get("ENGRAM_RESPONSE_SHEET"):
        from .forms import poll

        state.workers.append(asyncio.create_task(poll(state)))
    state.workers.extend(
        [
            asyncio.create_task(_index_worker(state)),
            asyncio.create_task(_receipt_worker(state, tg)),
            asyncio.create_task(_wiki_worker(state)),
        ]
    )
    if (
        state._state_dir is not None
        and state.config.capture_provider == "openai"
        and wiki.initialized(state.config.base_dir)
    ):
        state.wiki_ready.set()
        state.workers.append(asyncio.create_task(_synthesis_worker(state)))


async def stop_workers(state: BotState) -> None:
    workers = [*state.workers, *state.album_downloads.values()]
    for worker in workers:
        worker.cancel()
    await asyncio.gather(*workers, return_exceptions=True)
    state.album_downloads.clear()
    state.album_notes.clear()
    state.workers.clear()


async def _handle_file(state: BotState, update: Update, message: Message) -> None:
    send = update.effective_chat.send_message
    doc = message.document
    if (
        doc
        and _classify_document((doc.mime_type or "").lower(), doc.file_name or "") == "unsupported"
    ):
        await send("Unsupported document type. Send a PDF, Word or text file.")
        return
    if not doc and not state.config.openai_api_key:
        await send("Voice transcription is disabled.")
        return
    token = secrets.token_urlsafe(10)
    await send("Reading file…" if doc else "Transcribing voice…")
    pending = await _prepare(state, [message], token)
    await _ask_folder(
        state,
        send,
        pending.messages,
        extra_text=pending.extra_text,
        pending_files=pending.pending_files,
        forward_info=pending.forward_info,
        owner=update.effective_user.id,
        chat_id=update.effective_chat.id,
        token=token,
    )


async def _handle_single(state: BotState, update: Update, message: Message) -> None:
    await _ask_folder(
        state,
        update.effective_chat.send_message,
        [message],
        owner=update.effective_user.id,
        chat_id=update.effective_chat.id,
    )


async def _flush_group(state: BotState, group_id: str, chat_id: int, app: Application) -> None:
    await asyncio.sleep(MEDIA_GROUP_DEBOUNCE)
    buf = state._media_groups.pop(group_id, None)
    if not buf or not buf.messages:
        return

    async def send(text: str, **kwargs):
        await app.bot.send_message(chat_id, text, **kwargs)

    await _ask_folder(state, send, buf.messages, owner=chat_id, chat_id=chat_id)


def _move_capture(state: BotState, path: Path, dest: Path, expected: bytes) -> Path:
    state.journal.relative(dest / "attachments")
    state.journal.relative(path)
    if read_current(path) != expected:
        raise Conflict
    if path.parent != dest:
        candidate = inbox.move_target(path, dest)
        if state.journal.db.execute(
            "SELECT 1 FROM operations WHERE status='saved' AND path=?",
            (state.journal.relative(candidate),),
        ).fetchone():
            raise Conflict
    moved = move_note(path, dest) if path.parent != dest else path
    reviewed = inbox.reviewed_content(expected.decode()).encode()
    if reviewed != expected:
        inbox.atomic_write(moved, reviewed, expected)
    state.journal.relocate(path, moved, reviewed=(expected, reviewed))
    if moved != path:
        links = Links(state.config.base_dir, state.ignore_dirs)
        for updated in links.redirect({path: moved}):
            state.changed(updated)
    state._last_capture = state.journal.latest()
    state.changed(path)
    state.changed(moved)
    return moved


async def save_answer(state: BotState, update: Update) -> None:
    if not _is_authorized(state, update):
        return
    chat = update.effective_chat
    reply = update.effective_message.reply_to_message
    state._cleanup_ask_threads()
    thread = state._ask_threads.get((chat.id, reply.message_id)) if reply else None
    if not thread:
        await chat.send_message("Reply to a recent /ask answer with /save.")
        return
    question, answer = thread.turns[-1]
    citations = re.findall(r"\[\[([^\]\n]+)\]\]", answer)
    links = Links(state.config.base_dir, state.ignore_dirs)
    valid = [p.stem for p in thread.sources if links.reference(p)]
    if (
        not citations
        or any(valid.count(ref) != 1 for ref in citations)
        or re.search(r"!\[|<[^>]+>|\]\(|\x00", answer)
    ):
        await chat.send_message("Cannot save this answer. Check its citations and formatting.")
        return
    for path in thread.sources:
        if path.stem in citations:
            answer = answer.replace(f"[[{path.stem}]]", f"[[{links.reference(path)}]]")
    title = " ".join(re.sub(r"[\[\]<>]", "", question).split())
    body = f"# {title}\n\n{answer}\n".replace("\u2014", "–").encode()
    key = hashlib.sha256(body).hexdigest()[:16]
    name = re.sub(r"[^\w -]", "", title)[:55].strip()
    root = state.config.base_dir
    path = root / "Answers" / f"Answer {name} {key}.md"
    try:
        async with state.writer:
            if not state.permitted(path) or path.parent.is_symlink():
                raise Conflict
            old = read_current(path)
            if old is None:
                await asyncio.to_thread(atomic_write, path, body, None)
            elif old != body:
                raise Conflict
            state.changed(path)
    except (OSError, Conflict):
        await chat.send_message("Could not save safely. Check the Answers folder.")
        return
    await chat.send_message(f"Saved [[{path.stem}]] in Answers.")


def make_handlers(state: BotState):
    async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            await update.effective_chat.send_message("Unauthorized.")
            return
        message = update.effective_message
        if message is None:
            return

        # /ask follow-up: text reply to a prior bot /ask answer continues the thread.
        reply_target = getattr(message, "reply_to_message", None)
        body = (message.text or "").strip()
        if (
            reply_target is not None
            and body
            and not message.photo
            and not message.voice
            and not message.audio
            and not message.document
        ):
            chat_id = update.effective_chat.id if update.effective_chat else None
            target_id = getattr(reply_target, "message_id", None)
            if chat_id is not None and target_id is not None:
                state._cleanup_ask_threads()
                thread = state._ask_threads.get((chat_id, target_id))
                if thread is not None:
                    await _do_ask(update, body, prior_turns=list(thread.turns))
                    return

        if (state._state_dir or not state.config.folder_first) and _intake(state, update):
            return
        if message.voice or message.audio or message.document:
            await _handle_file(state, update, message)
            return

        group_id = message.media_group_id
        if group_id:
            buf = state._media_groups.setdefault(group_id, _GroupBuffer())
            buf.messages.append(message)
            if buf.task is None or buf.task.done():
                buf.task = asyncio.create_task(
                    _flush_group(state, group_id, update.effective_chat.id, context.application)
                )
            return

        await _handle_single(state, update, message)

    async def on_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            await update.effective_chat.send_message("Unauthorized.")
            return
        cats = ", ".join(state.config.categories)
        await update.effective_chat.send_message(
            "Send text, links, photos, voice messages, PDFs, Word docs, or any plain-text "
            "file (.md, .txt, .csv, .json, code, etc.) — I'll auto-route them.\n\n"
            f"Categories: {cats}\n\n"
            "Commands:\n"
            "• /search <query> — find notes by title/tag/body\n"
            "• /ask <question> — answer from your vault (reply to chain follow-ups)\n"
            "• /save – reply to a cited answer to save it in Answers\n"
            "• /inbox – list notes flagged for review\n"
            "• /review — walk pending notes one at a time\n"
            "• /relink [folder] — refresh related-links (last note, or a whole folder)\n"
            "• /undo – reverse the last capture if unchanged\n"
            "• /edit <new text> — replace the last capture's source\n"
            "• /redo (reply to a previous message) — regenerate with the higher-quality model\n"
            "• /refresh — reindex the vault"
        )

    async def on_refresh(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        state.reconcile_paths()
        await asyncio.to_thread(state.refresh_vault, reconcile=False)
        await update.effective_chat.send_message(
            f"Reindexed {len(state._vault_index.titles)} notes."
        )

    async def on_redo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        message = update.effective_message
        target = message.reply_to_message if message else None
        if target is None:
            await update.effective_chat.send_message(
                "Reply /redo to your original message (the one with the URL or text)."
            )
            return

        original_text = target.text or target.caption or ""
        original_urls = extract_urls(original_text)
        existing: Path | None = None
        recorded = state.journal.db.execute(
            """SELECT o.path,o.status FROM messages m JOIN operations o USING(token)
               WHERE m.chat=? AND m.message_id=?""",
            (update.effective_chat.id, getattr(target, "message_id", None)),
        ).fetchone()
        if recorded:
            if recorded["status"] != "saved":
                await update.effective_chat.send_message("That capture is no longer available.")
                return
            existing = state.config.base_dir / recorded["path"]
        elif original_urls:
            existing = state.vault_index().find_by_url(original_urls[0])
        if not original_text.strip():
            await update.effective_chat.send_message("Reply to a text message or a link.")
            return

        try:
            path, folder = await _process_messages(
                state, [target], redo=True, replace_path=existing, chat_id=update.effective_chat.id
            )
            chat_id = update.effective_chat.id if update.effective_chat else None
            if chat_id is not None:
                state._last_capture[chat_id] = path
            await update.effective_chat.send_message(f"Re-saved to {folder}/{path.name}")
        except Exception as e:
            log.exception("Redo failed")
            await update.effective_chat.send_message(_error_message(e))

    async def on_folder_choice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None:
            return
        if not _is_authorized(state, update):
            await query.answer("Unauthorized.", show_alert=True)
            return
        parts = (query.data or "").split("|")
        if len(parts) != 3 or parts[0] != "f":
            await query.answer()
            return
        _, token, idx_s = parts
        job = state.journal.job(token)
        if job:
            if (job["owner"], job["chat"]) != (update.effective_user.id, update.effective_chat.id):
                await query.answer("Unauthorized.", show_alert=True)
                return
            if not idx_s.isdecimal() or int(idx_s) >= len(state.config.categories):
                await query.answer("Invalid choice.", show_alert=True)
                return
            if state.journal.retry(token, state.config.categories[int(idx_s)]):
                state.ready.set()
                await query.answer("Organizing")
            else:
                await query.answer("Already handled")
            return
        pending = state._pending.get(token)
        if pending is None:
            await query.answer("Expired — please resend.", show_alert=True)
            return
        if (pending.owner, pending.chat_id) != (update.effective_user.id, update.effective_chat.id):
            await query.answer("Unauthorized.", show_alert=True)
            return
        try:
            if not idx_s.isdecimal():
                raise ValueError
            chosen = state.config.categories[int(idx_s)]
        except (ValueError, IndexError):
            await query.answer("Invalid choice.", show_alert=True)
            return
        await query.answer()
        try:
            path, folder = await _process_messages(
                state,
                pending.messages,
                extra_text=pending.extra_text,
                forced_folder=chosen,
                pending_files=pending.pending_files,
                forward_info=pending.forward_info,
                token=token,
                chat_id=pending.chat_id,
            )
            chat_id = update.effective_chat.id if update.effective_chat else None
            if chat_id is not None:
                state._last_capture[chat_id] = path
            state.complete_pending(token)
            await query.edit_message_text(f"Saved to {folder}/{path.name}")
        except Exception as e:
            log.exception("Folder choice processing failed")
            await query.edit_message_text(_error_message(e))

    async def on_capture_action(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None:
            return
        parts = (query.data or "").split("|")
        if not _is_authorized(state, update) or len(parts) < 3:
            await query.answer("Unauthorized.", show_alert=True)
            return
        _, token, action, *args = parts
        job = state.journal.job(token)
        chat = update.effective_chat
        if not job or (job["owner"], job["chat"]) != (update.effective_user.id, chat.id):
            await query.answer("Unauthorized.", show_alert=True)
            return
        if action == "retry":
            operation = state.journal.operation(token)
            if (job["status"] == "failed" and state.journal.retry(token)) or (
                operation
                and operation["fallback"]
                and operation["status"] == "saved"
                and state.journal.retry_enrichment(token)
            ):
                state.ready.set()
                await query.answer("Retrying")
            else:
                await query.answer("Already handled")
            return
        row = state.journal.operation(token)
        if not row or row["status"] != "saved":
            await query.answer("Capture unavailable.", show_alert=True)
            return
        path = state.config.base_dir / row["path"]
        if not path.exists():
            state.reconcile_paths()
            row = state.journal.operation(token)
            path = state.config.base_dir / row["path"]
            if not path.exists():
                await query.answer("Cannot identify the moved note safely.", show_alert=True)
                return
        await query.answer()
        try:
            state.journal.relative(path)
            if action == "open":
                link = _obsidian_link(state.config.base_dir.name, path, state.config.base_dir)
                await chat.send_message(link, disable_web_page_preview=True)
            elif action == "undo":
                if state.journal.undo(chat.id, token):
                    state.changed(path)
                    state._last_capture = state.journal.latest()
                    await query.edit_message_text("Capture undone.")
            elif row["before"] is not None:
                await chat.send_message("This updated an existing note. Move it in Obsidian.")
            elif action == "move":
                buttons = [
                    [InlineKeyboardButton(cat, callback_data=f"c|{token}|mv|{i}")]
                    for i, cat in enumerate(state.config.categories)
                ]
                await query.edit_message_reply_markup(reply_markup=InlineKeyboardMarkup(buttons))
            elif action == "mv" and len(args) == 1 and args[0].isdecimal():
                dest = state.config.base_dir / state.config.categories[int(args[0])]
                moved = _move_capture(state, path, dest, row["after"])
                await query.edit_message_text(
                    f"Saved to {moved.relative_to(state.config.base_dir)}",
                    reply_markup=_saved_keyboard(token),
                )
        except (Conflict, IndexError, OSError):
            await chat.send_message("The note changed or is unavailable. No further action taken.")

    async def on_search(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        query = " ".join(context.args or []).strip()
        if not query:
            await update.effective_chat.send_message(
                "Usage: /search <query> — searches note titles, tags, and bodies."
            )
            return
        try:
            hits = await asyncio.to_thread(
                hybrid_search,
                state.config.base_dir,
                query,
                SEARCH_RESULT_LIMIT,
                state._semantic_index,
            )
        except OpenAIError:
            log.warning("Semantic search unavailable, using local keyword matches")
            hits = await asyncio.to_thread(
                search_vault,
                state.config.base_dir,
                query,
                SEARCH_RESULT_LIMIT,
                state._semantic_index.ignore_dirs,
            )
        if not hits:
            await update.effective_chat.send_message(f"No matches for: {query}")
            return
        vault_name = state.config.base_dir.name
        lines: list[str] = [f"*{len(hits)} match(es) for `{query}`:*", ""]
        for h in hits:
            lines.append(f"• [[{h.title}]] _(in {h.category}, score {h.score})_")
            if h.snippet:
                lines.append(f"  {h.snippet}")
            link = _obsidian_link(vault_name, h.path, state.config.base_dir)
            if link:
                lines.append(f"  {link}")
            lines.append("")
        await update.effective_chat.send_message(
            _truncate("\n".join(lines)), disable_web_page_preview=True
        )

    async def _do_ask(
        update: Update,
        question: str,
        prior_turns: list[tuple[str, str]] | None = None,
    ) -> None:
        await update.effective_chat.send_message("Thinking…")
        try:
            result = await asyncio.to_thread(
                answer_from_vault,
                question,
                state.config.base_dir,
                state.capture_client,
                prior_turns=prior_turns,
                semantic_index=state._semantic_index,
            )
        except Exception as e:
            log.exception("/ask failed")
            await update.effective_chat.send_message(_error_message(e))
            return
        body = result.answer
        if result.sources:
            src_titles = " · ".join(f"[[{h.title}]]" for h in result.sources)
            body = f"{body}\n\n_Sources: {src_titles}_"
        sent = await update.effective_chat.send_message(
            _truncate(body), disable_web_page_preview=True
        )
        chat_id = update.effective_chat.id if update.effective_chat else None
        sent_id = getattr(sent, "message_id", None)
        if chat_id is None or sent_id is None:
            return
        state._cleanup_ask_threads()
        new_turns = list(prior_turns or []) + [(question, result.answer)]
        if len(new_turns) > ASK_THREAD_MAX_TURNS:
            new_turns = new_turns[-ASK_THREAD_MAX_TURNS:]
        state._ask_threads[(chat_id, sent_id)] = _AskThread(
            turns=new_turns, created_at=time.time(), sources=[hit.path for hit in result.sources]
        )

    async def on_ask(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        question = " ".join(context.args or []).strip()
        if not question:
            await update.effective_chat.send_message(
                "Usage: /ask <question> — answers from your vault notes. "
                "Reply to my answer to continue the thread."
            )
            return
        await _do_ask(update, question, prior_turns=None)

    async def on_undo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        chat_id = update.effective_chat.id if update.effective_chat else None
        async with state.writer:
            try:
                path = state.journal.undo(chat_id)
            except (Conflict, OSError):
                text = "Cannot undo safely. The note changed or is unavailable."
            else:
                if path:
                    state.changed(path)
                    state._last_capture = state.journal.latest()
                    text = f"Undone: {path.name}"
                else:
                    text = "Nothing to undo."
        await update.effective_chat.send_message(text)

    async def on_edit(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        new_text = " ".join(context.args or []).strip()
        if not new_text:
            await update.effective_chat.send_message(
                "Usage: /edit <new text> — replaces the source of the last capture and re-enriches it."
            )
            return
        chat_id = update.effective_chat.id if update.effective_chat else None
        old_path = state._last_capture.get(chat_id) if chat_id is not None else None
        if old_path is None or not old_path.exists():
            await update.effective_chat.send_message(
                "No recent capture to edit. Send a new message instead."
            )
            return
        try:
            path, folder = await _process_messages(
                state, [], extra_text=new_text, replace_path=old_path, chat_id=chat_id
            )
            if chat_id is not None:
                state._last_capture[chat_id] = path
            await update.effective_chat.send_message(f"Edited → {folder}/{path.name}")
        except Exception as e:
            log.exception("/edit failed")
            await update.effective_chat.send_message(_error_message(e))

    async def _send_review_card(send: Callable[..., Awaitable], path: Path, update: Update) -> None:
        state._cleanup_review_items()
        token = secrets.token_urlsafe(8)
        state._review_items[token] = _ReviewItem(
            path, update.effective_user.id, update.effective_chat.id, path.read_bytes(), time.time()
        )
        preview_text = preview(path, max_lines=6)
        rel = path.parent.name if path.parent != state.config.base_dir else "/"
        header = f"📥 *Review:* {path.stem}\n_(in {rel})_"
        if reason := inbox.reason(path.read_text()):
            header += f"\n{reason}"
        body = f"{header}\n\n{preview_text}" if preview_text else header
        kb = _review_keyboard(token, state.config.categories)
        await send(_truncate(body), reply_markup=kb, disable_web_page_preview=True)

    async def on_inbox(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        pending = find_pending(state.config.base_dir, state.ignore_dirs)
        if not pending:
            await update.effective_chat.send_message("Inbox is empty — no pending reviews.")
            return
        lines = [f"📥 *{len(pending)} note(s) pending review:*", ""]
        for p in pending[:10]:
            rel = p.parent.name if p.parent != state.config.base_dir else "/"
            reason = inbox.reason(p.read_text())
            lines.append(f"• [[{p.stem}]] _(in {rel})_" + (f" · {reason}" if reason else ""))
        if len(pending) > 10:
            lines.append(f"_…and {len(pending) - 10} more_")
        lines.append("")
        lines.append("Run /review to walk through them.")
        await update.effective_chat.send_message(
            _truncate("\n".join(lines)), disable_web_page_preview=True
        )

    async def on_review(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        pending = find_pending(state.config.base_dir, state.ignore_dirs)
        if not pending:
            await update.effective_chat.send_message("Nothing to review.")
            return
        await _send_review_card(update.effective_chat.send_message, pending[0], update)

    async def on_review_choice(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        if query is None:
            return
        if not _is_authorized(state, update):
            await query.answer("Unauthorized.", show_alert=True)
            return
        parts = (query.data or "").split("|")
        if len(parts) < 3 or parts[0] != "r":
            await query.answer()
            return
        token, action = parts[1], parts[2]
        state._cleanup_review_items()
        item = state._review_items.get(token)
        if item and (
            item.owner != update.effective_user.id or item.chat_id != update.effective_chat.id
        ):
            await query.answer("Unauthorized.", show_alert=True)
            return
        state._review_items.pop(token, None)
        if item is None or not is_available(item.path) or item.path.read_bytes() != item.version:
            await query.answer("Expired or note missing.", show_alert=True)
            try:
                await query.edit_message_text("Review item expired — run /review again.")
            except BadRequest:
                log.info("Review card no longer editable")
            return
        await query.answer()
        path = item.path
        try:
            if action == "mark":
                _move_capture(state, path, path.parent, item.version)
                result_msg = f"✅ Marked reviewed: {path.stem}"
            elif action == "del":
                path.unlink()
                state.changed(path)
                result_msg = f"🗑 Deleted: {path.stem}"
            elif action == "skip":
                result_msg = f"⏭ Skipped: {path.stem}"
            elif action == "mv" and len(parts) == 4:
                try:
                    cat = state.config.categories[int(parts[3])]
                except (ValueError, IndexError):
                    await query.edit_message_text("Invalid category.")
                    return
                target_dir = state.config.base_dir / cat
                moved = _move_capture(state, path, target_dir, item.version)
                result_msg = f"📂 Moved to {cat}/{moved.name}"
            else:
                await query.edit_message_text("Unknown action.")
                return
            await query.edit_message_text(result_msg)
        except Exception as e:
            log.exception("Review action failed")
            await query.edit_message_text(_error_message(e))
            return

        # Advance to the next pending item, if any.
        chat = update.effective_chat
        if chat is None:
            return
        remaining = find_pending(state.config.base_dir, state.ignore_dirs)
        # Filter the just-processed path in case of race.
        remaining = [p for p in remaining if p != path]
        if remaining:
            await _send_review_card(chat.send_message, remaining[0], update)
        else:
            await chat.send_message("✨ Inbox cleared — nothing left to review.")

    async def on_relink(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        if not state._semantic_index.enabled:
            await update.effective_chat.send_message(
                "Semantic index disabled (no OPENAI_API_KEY). Cannot relink."
            )
            return
        # Always refresh first so newly-written notes are part of the candidate set.
        await asyncio.to_thread(state._semantic_index.refresh)

        target_arg = " ".join(context.args or []).strip()
        if not target_arg:
            chat_id = update.effective_chat.id if update.effective_chat else None
            last = state._last_capture.get(chat_id) if chat_id is not None else None
            if last is None or not last.exists():
                await update.effective_chat.send_message(
                    "No recent capture in this chat. Try `/relink <folder>`."
                )
                return
            changed, titles = await asyncio.to_thread(relink_note, last, state._semantic_index)
            if changed:
                state.changed(last)
                links = " · ".join(f"[[{t}]]" for t in titles) or "(none)"
                await update.effective_chat.send_message(
                    f"Relinked {last.stem}: {links}",
                    disable_web_page_preview=True,
                )
            else:
                await update.effective_chat.send_message(f"No change for {last.stem}.")
            return

        # Folder mode.
        folder_dir = state.config.base_dir / target_arg
        if (
            ".." in Path(target_arg).parts
            or not folder_dir.is_dir()
            or not state.capture_target(folder_dir)
        ):
            await update.effective_chat.send_message(f"Folder not found: {target_arg}")
            return
        notes = [p for p in folder_dir.glob("*.md") if state.capture_target(p) and is_available(p)]
        if not notes:
            await update.effective_chat.send_message(f"No notes in {target_arg}.")
            return
        await update.effective_chat.send_message(f"Relinking {len(notes)} note(s) in {target_arg}…")
        changed_count = 0
        for p in notes:
            try:
                changed, _ = await asyncio.to_thread(relink_note, p, state._semantic_index)
                if changed:
                    state.changed(p)
                    changed_count += 1
            except Exception:
                log.exception("relink failed for %s", p)
        await update.effective_chat.send_message(
            f"Done. Updated {changed_count}/{len(notes)} note(s)."
        )

    async def on_rebuild(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not _is_authorized(state, update):
            return
        base_dir = state.config.base_dir
        await update.effective_chat.send_message(
            "Rebuilding vault: snapshotting to git, merging duplicates, "
            "rebuilding entity pages… this may take a minute."
        )
        if any(not state.permitted(base_dir / folder) for folder in ENTITY_TYPE_FOLDERS.values()):
            await update.effective_chat.send_message(
                "Rebuild stopped. An entity directory is private or unavailable."
            )
            return
        await asyncio.to_thread(gitsafe.snapshot, base_dir, "engram: pre-rebuild snapshot")

        snapshot = await asyncio.to_thread(gitsafe.verified_snapshot, base_dir)
        if not snapshot:
            await update.effective_chat.send_message(
                "Rebuild stopped. Could not verify a complete Git snapshot."
            )
            return
        merges = 0
        if state._semantic_index.enabled:
            await asyncio.to_thread(state._semantic_index.refresh)
            note_paths = [p for p in _vault_note_paths(base_dir) if state.permitted(p)]
            merges = await asyncio.to_thread(
                merge_duplicate_notes,
                base_dir,
                state._semantic_index,
                state.anthropic,
                note_paths,
                judge_client=state.capture_client,
            )

        links = Links(base_dir, state.ignore_dirs)
        notes = [
            (ref, load_note_body(p)) for p in _vault_note_paths(base_dir)
            if state.permitted(p) and (ref := links.reference(p))
        ]
        entity_pages = await asyncio.to_thread(
            rebuild_entity_pages, base_dir, state.anthropic, notes
        )
        state.reconcile_paths()
        await asyncio.to_thread(state.refresh_vault, reconcile=False)
        await asyncio.to_thread(gitsafe.snapshot, base_dir, "engram: post-rebuild")
        await update.effective_chat.send_message(
            f"Rebuild done. Merged {merges} duplicate note(s). "
            f"Wrote {entity_pages} entity page(s). Pre-rebuild snapshot {snapshot}."
        )

    def serialized(handler: Callable) -> Callable:
        async def call(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
            async with state.writer:
                await handler(update, context)

        return call

    return (
        on_message,
        on_start,
        serialized(on_refresh),
        on_redo,
        on_folder_choice,
        on_search,
        on_ask,
        on_undo,
        on_edit,
        on_inbox,
        on_review,
        serialized(on_review_choice),
        serialized(on_relink),
        serialized(on_rebuild),
        serialized(on_capture_action),
    )


def _vault_note_paths(base_dir: Path) -> list[Path]:
    """All capture notes, excluding attachments and the entity (wiki) folders."""
    skip = {*SEARCH_EXCLUDES, "Synthesis", "Answers", *ENTITY_TYPE_FOLDERS.values()}
    out: list[Path] = []
    for p in base_dir.rglob("*.md"):
        if any(part in skip for part in p.relative_to(base_dir).parts):
            continue
        if not is_available(p):
            log.warning("Skipping unavailable iCloud file: %s", p)
            continue
        out.append(p)
    # Deterministic order so rebuilds and their git diffs are reproducible.
    return sorted(out)


async def _warm_enrichment(client: Anthropic | OpenAI) -> None:
    try:
        models = client.with_options(max_retries=0).models
        model = OPENAI_CAPTURE_MODEL if isinstance(client, OpenAI) else SUMMARY_MODEL
        await asyncio.to_thread(models.retrieve, model, timeout=3)
    except (AnthropicError, OpenAIError, OSError):
        log.warning("Model warmup unavailable")


async def _warm_delivery(app: Application) -> None:
    # Wait for long polling to take the bootstrap connection before opening a
    # second one for replies. This read does not consume or acknowledge updates.
    while not app.running:
        await asyncio.sleep(0.05)
    try:
        info = await app.bot.get_webhook_info(read_timeout=3)
        log.info("Telegram ready, %d pending updates", info.pending_update_count)
    except TelegramError:
        log.warning("Telegram delivery warmup unavailable")


def main() -> None:
    config = load_config()
    log_path = Path(os.environ.get("LOG_FILE", DEFAULT_LOG_PATH)).expanduser()
    _attach_file_logging(log_path)
    log.info("Logging to file: %s", log_path)
    state_dir = Path(os.environ.get("ENGRAM_STATE_DIR", DEFAULT_STATE_DIR)).expanduser()
    limits = httpx.Limits(max_connections=256, max_keepalive_connections=16, keepalive_expiry=60)
    state = BotState(
        config,
        state_dir=state_dir,
        anthropic=Anthropic(
            api_key=config.anthropic_api_key, http_client=DefaultHttpxClient(limits=limits)
        ),
    )
    state.reconcile_paths()
    state._vault_index = scan_vault(config.base_dir, state.ignore_dirs)
    state._vault_loaded_at = time.time()

    async def start(app: Application) -> None:
        await start_workers(state, app.bot)
        state.workers.append(asyncio.create_task(_warm_enrichment(state.capture_client)))
        state.workers.append(asyncio.create_task(_warm_delivery(app)))
        if state._semantic_index.enabled:
            state.index_ready.set()

    async def stop(app: Application) -> None:
        await stop_workers(state)

    # Reuse the bootstrap connection for polling. The pool has room for other
    # requests while one connection waits for the next update.
    transport = HTTPXRequest(connect_timeout=3, httpx_kwargs={"limits": limits})
    app = (
        Application.builder()
        .token(config.telegram_token)
        .request(transport)
        .get_updates_request(transport)
        .update_queue(CaptureQueue(state))
        .post_init(start)
        .post_stop(stop)
        .post_shutdown(stop)  # Also clean up if webhook removal exhausts its retries.
        .build()
    )
    state.load_pending(app.bot)
    (
        on_message,
        on_start,
        on_refresh,
        on_redo,
        on_folder_choice,
        on_search,
        on_ask,
        on_undo,
        on_edit,
        on_inbox,
        on_review,
        on_review_choice,
        on_relink,
        on_rebuild,
        on_capture_action,
    ) = make_handlers(state)

    async def on_save(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        await save_answer(state, update)

    async def on_bookmark(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        from .bookmark_alerts import choose

        await choose(config.base_dir, state_dir, config.allowed_user_ids, update.callback_query)

    app.add_handler(CommandHandler("start", on_start))
    app.add_handler(CommandHandler("save", on_save))
    app.add_handler(CommandHandler("refresh", on_refresh))
    app.add_handler(CommandHandler("redo", on_redo))
    app.add_handler(CommandHandler("search", on_search))
    app.add_handler(CommandHandler("ask", on_ask))
    app.add_handler(CommandHandler("undo", on_undo))
    app.add_handler(CommandHandler("edit", on_edit))
    app.add_handler(CommandHandler("inbox", on_inbox))
    app.add_handler(CommandHandler("review", on_review))
    app.add_handler(CommandHandler("relink", on_relink))
    app.add_handler(CommandHandler("rebuild", on_rebuild))
    app.add_handler(CallbackQueryHandler(on_folder_choice, pattern=r"^f\|"))
    app.add_handler(CallbackQueryHandler(on_capture_action, pattern=r"^c\|"))
    app.add_handler(CallbackQueryHandler(on_review_choice, pattern=r"^r\|"))
    app.add_handler(CallbackQueryHandler(on_bookmark, pattern=r"^x\|"))
    app.add_handler(
        MessageHandler(
            (filters.TEXT & ~filters.COMMAND)
            | filters.PHOTO
            | filters.CAPTION
            | filters.VOICE
            | filters.AUDIO
            | filters.Document.ALL,
            on_message,
        )
    )

    log.info(
        "Bot starting; base dir: %s; categories: %s; whisper: %s",
        config.base_dir,
        config.categories,
        "enabled" if config.openai_api_key else "disabled",
    )
    app.run_polling(
        allowed_updates=["message", "callback_query"],
        bootstrap_retries=5,
        drop_pending_updates=False,
        timeout=45,
    )


if __name__ == "__main__":
    main()
