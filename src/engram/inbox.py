from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

from . import claims
from .config import ENTITY_TYPE_FOLDERS
from .journal import Conflict, atomic_write, read_current
from .vault import FRONTMATTER_RE, SEARCH_EXCLUDES, excluded, is_available

if TYPE_CHECKING:
    from .linker import Enrichment

log = logging.getLogger(__name__)

REVIEW_LINE_RE = re.compile(r"^review\s*:\s*pending\s*$", re.MULTILINE | re.IGNORECASE)
IGNORE_DIRS = (*SEARCH_EXCLUDES, "Answers", "Synthesis", *ENTITY_TYPE_FOLDERS.values())
REASON_RE = re.compile(r"^review-reason: (.+)$", re.MULTILINE)


def reason(text: str) -> str:
    fm = FRONTMATTER_RE.match(text)
    found = fm and REASON_RE.search(fm[1])
    return found[1] if found and is_pending(text) else ""


def review_reasons(
    note: Enrichment,
    raw: str,
    urls: list[str],
    fetched: dict[str, str],
    categories: tuple[str, ...],
    forced_folder: str | None,
) -> list[str]:
    reasons = []
    if note.failed:
        reasons.append("enrichment failed")
    if any(not fetched.get(url, "").strip() for url in urls):
        reasons.append("Source unavailable or incomplete")
    if (
        urls
        and any(
            re.search(
                r"^(?:Title: Just a moment|Warning: Target URL returned error|Sign in to continue)",
                page[:512],
                re.MULTILINE | re.IGNORECASE,
            )
            for page in fetched.values()
        )
        and "Source unavailable or incomplete" not in reasons
    ):
        reasons.append("Source unavailable or incomplete")
    if not note.title.strip() or not note.summary.strip():
        reasons.append("Missing title or content")
    sourced = bool(urls and not reasons) or bool(re.search(r"^Source · \S", raw, re.MULTILINE))
    classified = bool(note.summary.strip()) and all(
        claims.parse(line)
        for line in claims.logical_lines(note.summary)
        if line.strip()
    )
    clear = note.confidence == "high" or (
        note.confidence == "medium"
        and classified
        and (sourced or forced_folder in categories)
    )
    if note.folder not in categories or not clear:
        reasons.append("Check the filing category")
    return reasons


def _read(path: Path) -> str:
    if not is_available(path):
        log.warning("Skipping unavailable iCloud file: %s", path)
        return ""
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return ""


def is_pending(text: str) -> bool:
    fm = FRONTMATTER_RE.match(text)
    if not fm:
        return False
    return bool(REVIEW_LINE_RE.search(fm.group(1)))


def find_pending(base_dir: Path, ignore: tuple[str, ...] = ()) -> list[Path]:
    """Return paths of notes whose frontmatter contains `review: pending`,
    sorted by mtime (oldest first)."""
    pending: list[tuple[float, Path]] = []
    for path in base_dir.rglob("*.md"):
        if excluded(path, base_dir, (*IGNORE_DIRS, *ignore)):
            continue
        if not is_available(path):
            log.warning("Skipping unavailable iCloud file: %s", path)
            continue
        text = _read(path)
        if is_pending(text):
            try:
                pending.append((path.stat().st_mtime, path))
            except OSError:
                continue
    pending.sort(key=lambda x: x[0])
    return [p for _, p in pending]


def clear_pending(path: Path) -> bool:
    """Remove the `review: pending` line from a note's frontmatter. Returns True if changed."""
    text = _read(path)
    new_text = reviewed_content(text)
    if new_text == text:
        return False
    atomic_write(path, new_text.encode(), text.encode())
    return True


def reviewed_content(text: str) -> str:
    fm = FRONTMATTER_RE.match(text)
    if not fm:
        return text
    fm_body = fm.group(1)
    new_fm_body, count = REVIEW_LINE_RE.subn("", fm_body)
    if count == 0:
        return text
    # Collapse runs of blank lines created by deletion.
    new_fm_body = REASON_RE.sub("", new_fm_body)
    new_fm_body = re.sub(r"\n{3,}", "\n\n", new_fm_body).strip("\n")
    return f"---\n{new_fm_body}\n---{text[fm.end() :]}"


def move_target(path: Path, target_dir: Path) -> Path:
    dest = target_dir / path.name
    n = 2
    while dest.exists():
        dest = target_dir / f"{path.stem} ({n}){path.suffix}"
        n += 1
    return dest


def move_note(path: Path, target_dir: Path) -> Path:
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = move_target(path, target_dir)
    before = read_current(path)
    if before is None:
        raise Conflict
    body = before.decode()
    for name in set(re.findall(r"!\[\[attachments/([^/\]\r\n]+)\]\]", body)):
        src = path.parent / "attachments" / name
        if src.parent.is_symlink():
            raise Conflict
        data = read_current(src)
        if data is None:
            raise Conflict
        target = target_dir / "attachments" / name
        if target.parent.is_symlink():
            raise Conflict
        current = read_current(target)
        if current is None:
            atomic_write(target, data, None)
        elif current != data:
            raise Conflict
    atomic_write(dest, before, None)
    if read_current(path) != before:
        raise Conflict
    path.unlink()
    return dest


def preview(path: Path, max_lines: int = 6) -> str:
    text = _read(path)
    fm = FRONTMATTER_RE.match(text)
    body = text[fm.end() :] if fm else text
    body = body.strip()
    lines = [ln for ln in body.splitlines() if ln.strip()]
    return "\n".join(lines[:max_lines])
