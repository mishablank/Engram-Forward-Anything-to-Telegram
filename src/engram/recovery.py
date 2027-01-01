"""Add independently retrieved text without rewriting historical notes or capture jobs."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from . import wiki
from .journal import Conflict, read_current
from .vault import SEARCH_EXCLUDES, _extract_urls, excluded, is_available


def save(
    root: Path,
    note: Path,
    url: str,
    method: str,
    retrieved: str,
    text: str,
    *,
    provenance: dict | None = None,
    attachments: tuple[Path, ...] = (),
    private_folders: tuple[str, ...] = (),
) -> Path:
    if note.is_absolute() or ".." in note.parts or note.suffix != ".md":
        raise ValueError("Expected a vault-relative note")
    path = wiki._checked(root, root / note)
    if (
        excluded(path, root, (*SEARCH_EXCLUDES, *private_folders, "Synthesis", "Answers"))
        or not is_available(path)
        or url not in _extract_urls(path.read_text())
        or datetime.fromisoformat(retrieved).tzinfo is None
        or not text.strip()
        or text.rstrip().endswith("...[truncated]")
        or re.search(
            r"^(?:Title: Just a moment|Warning: Target URL returned error|Sign in to continue)",
            text[:512],
            re.IGNORECASE | re.MULTILINE,
        )
    ):
        raise ValueError("Unverified article or source note")
    media = []
    for item in attachments:
        if item.suffix not in {".jpg", ".png", ".mp4"} or item.is_symlink():
            raise ValueError("Invalid recovery attachment")
        target = wiki._store(root, "Media", item.read_bytes(), item.suffix)
        media.append(target.name)
    body = wiki._store(root, "Recovered", text.encode(), ".txt")
    record = {
        "note": note.as_posix(),
        "url": url,
        "method": method,
        "retrieved": retrieved,
        "sha256": body.stem,
        "media": media,
        "provenance": provenance or {},
    }
    wiki._store(root, "Recovered", wiki._json(record), ".json")
    return body


def recovered(root: Path, wanted: set[str]) -> dict[str, list[str]]:
    """Keep distinct editions searchable only while a live note cites the source."""
    folder = root / "Raw/Recovered"
    if not folder.is_dir() or folder.resolve() != root.resolve() / "Raw/Recovered":
        return {}
    latest = {}
    for file in folder.glob("*.json"):
        try:
            raw = read_current(file)
            if not raw or wiki._hash(raw) != file.stem:
                continue
            record = json.loads(raw)
            rel, url, digest = record["note"], record["url"], record["sha256"]
            if rel not in wanted or not re.fullmatch(r"[0-9a-f]{64}", digest):
                continue
            note = wiki._checked(root, root / rel)
            if not is_available(note) or url not in _extract_urls(note.read_text()):
                continue
            content = read_current(folder / f"{digest}.txt")
            if not content or wiki._hash(content) != digest:
                continue
            key = (rel, url, digest)
            stamp = datetime.fromisoformat(record["retrieved"])
            if stamp.tzinfo and (key not in latest or stamp > latest[key][0]):
                latest[key] = (stamp, content.decode())
        except (Conflict, OSError, ValueError, KeyError, TypeError):
            continue
    result = {}
    for (rel, url, _), (_, text) in sorted(latest.items()):
        result.setdefault(rel, []).append(f"{url}\n{text}")
    return result
