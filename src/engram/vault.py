from __future__ import annotations

import bisect
import heapq
import logging
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

TAG_RE = re.compile(r"(?:^|\s)#([A-Za-z][\w/-]*)")
FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---", re.DOTALL)
URL_IN_TEXT_RE = re.compile(r"https?://[^\s\)\]\"'<>]+")
NORM_PUNCT = re.compile(r"[^\w\s]")

SNIPPET_WINDOW = 80
DEFAULT_SEARCH_K = 10
MAX_BODY_CHARS_FOR_RAG = 4000
SF_DATALESS = 0x40000000
WIKI_EXCLUDES = ("Raw", "Maintenance", "index.md", "log.md", "_CLAUDE.md", "AGENTS.md", "CLAUDE.md")
SEARCH_EXCLUDES = ("attachments", *WIKI_EXCLUDES)

log = logging.getLogger("engram")


@dataclass
class SearchHit:
    path: Path
    title: str
    snippet: str
    score: int
    category: str  # vault-relative folder, e.g. "AI"
    passage: str = ""


@dataclass
class VaultIndex:
    titles: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)
    url_to_path: dict[str, Path] = field(default_factory=dict)
    norm_title_to_path: dict[str, Path] = field(default_factory=dict)

    _records: dict[Path, tuple] = field(default_factory=dict, compare=False, repr=False)
    _owners: dict[tuple[str, str], set[Path]] = field(
        default_factory=dict, compare=False, repr=False
    )
    _counts: Counter[str] = field(default_factory=Counter, compare=False, repr=False)

    def update(self, path: Path, *, batch: bool = False) -> None:
        old = self._records.get(path)
        try:
            stat = path.stat()
            if _is_dataless(stat) or path.is_symlink():
                raise OSError
            stamp = (stat.st_mtime, getattr(stat, "st_ctime_ns", 0), getattr(stat, "st_size", 0))
            if old and old[0] == stamp:
                return
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            text = None
        changed = set()
        if old:
            _, keys, tags = self._records.pop(path)
            self.titles.pop(bisect.bisect_left(self.titles, path.stem))
            self._counts.subtract(tags)
            for key in keys:
                self._owners[key].discard(path)
            changed.update(keys)
        if text is not None:
            tags = _extract_tags(text)
            keys = {("title", _normalize_title(path.stem))}
            heading = re.search(r"^#\s+(.+)$", _strip_frontmatter(text), re.MULTILINE)
            if heading:
                keys.add(("title", _normalize_title(heading[1])))
            keys.update(("url", u) for u in _extract_urls(text))
            self._records[path] = (stamp, keys, tags)
            for key in keys:
                self._owners.setdefault(key, set()).add(path)
            self._counts.update(tags)
            bisect.insort(self.titles, path.stem)
            changed.update(keys)
        for key in changed:
            target = self.url_to_path if key[0] == "url" else self.norm_title_to_path
            paths = self._owners[key]
            if paths:
                target[key[1]] = max(paths, key=lambda p: (self._records[p][0][0], p))
            else:
                del self._owners[key]
                target.pop(key[1], None)
        if not batch:
            self.update_tags()

    def update_tags(self) -> None:
        self.tags = sorted(
            (t for t, n in self._counts.items() if n > 0), key=lambda t: (-self._counts[t], t)
        )[:200]

    def context(self, query: str, limit: int = 25) -> VaultIndex:
        if len(self.titles) <= limit:
            return VaultIndex(titles=list(self.titles), tags=self.tags)
        terms = set(re.findall(r"\w{3,}", query.lower()))

        def score(title: str) -> int:
            return len(terms.intersection(re.findall(r"\w{3,}", title.lower())))

        return VaultIndex(titles=heapq.nlargest(limit, self.titles, key=score), tags=self.tags)

    def find_by_url(self, url: str) -> Path | None:
        return self.url_to_path.get(url.rstrip("/"))

    def find_by_title(self, title: str) -> Path | None:
        return self.norm_title_to_path.get(_normalize_title(title))


def _normalize_title(title: str) -> str:
    title = NORM_PUNCT.sub(" ", title.lower())
    return re.sub(r"\s+", " ", title).strip()


def _is_dataless(stat_result: object) -> bool:
    """Whether macOS has evicted this file's contents from local storage."""
    return bool(getattr(stat_result, "st_flags", 0) & SF_DATALESS)


def is_available(path: Path) -> bool:
    """Whether a note can be read without asking iCloud to download it."""
    try:
        return not _is_dataless(path.stat())
    except OSError:
        return False


def _extract_frontmatter_fields(text: str) -> tuple[set[str], set[str]]:
    """Returns (tags, urls) from frontmatter."""
    tags: set[str] = set()
    urls: set[str] = set()
    fm_match = FRONTMATTER_RE.match(text)
    if not fm_match:
        return tags, urls
    fm = fm_match.group(1)
    current_key: str | None = None
    for raw_line in fm.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            current_key = None
            continue
        if stripped.startswith("- "):
            value = stripped[2:].strip().strip("'\"")
            if not value:
                continue
            if current_key == "tags":
                tags.add(value)
            elif current_key == "urls":
                urls.add(value.rstrip("/"))
            continue
        if ":" in stripped:
            key, _, rest = stripped.partition(":")
            key = key.strip().lower()
            rest = rest.strip()
            if key == "tags":
                if rest.startswith("[") and rest.endswith("]"):
                    for t in rest[1:-1].split(","):
                        t = t.strip().strip("'\"")
                        if t:
                            tags.add(t)
                    current_key = None
                elif rest:
                    tags.add(rest.strip("'\""))
                    current_key = None
                else:
                    current_key = "tags"
            elif key == "urls":
                if rest.startswith("[") and rest.endswith("]"):
                    for u in rest[1:-1].split(","):
                        u = u.strip().strip("'\"")
                        if u:
                            urls.add(u.rstrip("/"))
                    current_key = None
                elif rest:
                    urls.add(rest.strip("'\"").rstrip("/"))
                    current_key = None
                else:
                    current_key = "urls"
            elif key == "url":
                if rest:
                    urls.add(rest.strip("'\"").rstrip("/"))
                current_key = None
            else:
                current_key = None
    return tags, urls


def _extract_tags(text: str) -> list[str]:
    tags, _ = _extract_frontmatter_fields(text)
    fm_match = FRONTMATTER_RE.match(text)
    body = text[fm_match.end() :] if fm_match else text
    for m in TAG_RE.finditer(body):
        tags.add(m.group(1))
    return sorted(tags)


def _extract_urls(text: str) -> set[str]:
    _, urls = _extract_frontmatter_fields(text)
    for link in re.findall(r"^> Source: (https?://\S+)", text, re.MULTILINE):
        urls.add(link.rstrip(".,;:!?/"))
    return urls


def excluded(path: Path, root: Path, ignore_dirs: tuple[str, ...]) -> bool:
    rel = path.relative_to(root)
    try:
        symlink = path.is_symlink()
    except OSError:
        return True
    return (
        symlink
        or any(p.startswith(".") for p in rel.parts)
        or any(folder in rel.parts or rel.is_relative_to(folder) for folder in ignore_dirs)
    )


def scan_vault(root: Path, ignore_dirs: tuple[str, ...] = SEARCH_EXCLUDES) -> VaultIndex:
    index = VaultIndex()
    for path in root.rglob("*.md"):
        if not excluded(path, root, ignore_dirs):
            index.update(path, batch=True)
    index.update_tags()
    return index


def _strip_frontmatter(text: str) -> str:
    fm_match = FRONTMATTER_RE.match(text)
    return text[fm_match.end() :] if fm_match else text


def synthesis_text(body: str) -> str:
    """Rank generated claims without counting repeated citations or the reading list."""
    return "\n".join(
        line
        for line in body.partition("## Reading list")[0].splitlines()
        if not line.startswith((">", "<!--", "# ", "Derived from "))
    )


def _make_snippet(body: str, terms: list[str]) -> str:
    body_lower = body.lower()
    pos = -1
    for t in terms:
        i = body_lower.find(t)
        if i >= 0 and (pos < 0 or i < pos):
            pos = i
    if pos < 0:
        clean = " ".join(body.split())
        return clean[: SNIPPET_WINDOW * 2]
    start = max(0, pos - SNIPPET_WINDOW)
    end = min(len(body), pos + SNIPPET_WINDOW)
    snippet = body[start:end]
    snippet = " ".join(snippet.split())
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(body) else ""
    return f"{prefix}{snippet}{suffix}"


def named_titles(query: str) -> set[str]:
    """Recognize whole titles, 'Title: question' and explicit Obsidian links."""
    text = query.strip().lower()
    titles = {text, text.partition(":")[0].strip()}
    for link in re.findall(r"\[\[([^\[\]\n]+)\]\]", text):
        titles.add(link.split("|")[0].split("#")[0].rsplit("/", 1)[-1].strip())
    return titles - {""}


def search_vault(
    root: Path,
    query: str,
    k: int = DEFAULT_SEARCH_K,
    ignore_dirs: tuple[str, ...] = SEARCH_EXCLUDES,
) -> list[SearchHit]:
    words = (word.strip('.,?!:;()"') for word in query.lower().split())
    terms = list(dict.fromkeys(word for word in words if word))
    if len(terms) > 2:
        terms = [word for word in terms if len(word) > 1] or terms
    if not terms:
        return []
    named = named_titles(query)
    hits: list[SearchHit] = []
    for path in root.rglob("*.md"):
        if excluded(path, root, ignore_dirs):
            continue
        try:
            if _is_dataless(path.stat()):
                log.warning("Skipping unavailable iCloud file: %s", path)
                continue
        except OSError:
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        title = path.stem
        title_lower = title.lower()
        body = _strip_frontmatter(text)
        if path.parent.name == "Synthesis":
            body = synthesis_text(body)
        body_lower = body.lower()
        tags_in_note = set(_extract_tags(text))
        score = 20 if title_lower in named else 0
        for t in terms:
            if t in title_lower:
                score += 10
            if t in tags_in_note:
                score += 5
            count = body_lower.count(t)
            if count:
                score += 3 + min(count, 3)
        if score == 0:
            continue
        category = path.parent.relative_to(root).as_posix() if path.parent != root else "/"
        hits.append(
            SearchHit(
                path=path,
                title=title,
                snippet=_make_snippet(body, terms),
                score=score,
                category=category,
            )
        )
    hits.sort(key=lambda h: (h.title.lower() not in named, -h.score, h.title.lower()))
    return hits[:k]


def load_note_body(path: Path, max_chars: int = MAX_BODY_CHARS_FOR_RAG) -> str:
    if not is_available(path):
        log.warning("Skipping unavailable iCloud file: %s", path)
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    body = _strip_frontmatter(text).strip()
    if len(body) > max_chars:
        return body[:max_chars] + "\n…[truncated]"
    return body
