from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import EMBEDDING_DIM, EMBEDDING_MODEL, ENTITY_TYPE_FOLDERS
from .entities import _read_observations
from .recovery import recovered
from .vault import (
    FRONTMATTER_RE,
    SEARCH_EXCLUDES,
    SNIPPET_WINDOW,
    SearchHit,
    _extract_tags,
    _extract_urls,
    _make_snippet,
    _strip_frontmatter,
    excluded,
    is_available,
    named_titles,
    search_vault,
    synthesis_text,
)
from .wiki import _link

log = logging.getLogger(__name__)

DB_RELATIVE_PATH = Path(".tg-obsidian-bot") / "embeddings.db"
EMBED_BATCH_SIZE = 64
SURFACE_MAX_CHARS = 2000
TOPIC_WINDOW = 20
MIN_CONTEXT_SCORE = 0.30
IGNORE_DIRS = SEARCH_EXCLUDES


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> list[list[float]]: ...


class OpenAIEmbedder:
    """Real embedder backed by OpenAI text-embedding-3-small."""

    def __init__(self, api_key: str, model: str = EMBEDDING_MODEL, dim: int = EMBEDDING_DIM):
        from openai import OpenAI

        from .openai_capture import openai_http

        self._client = OpenAI(api_key=api_key, http_client=openai_http())
        self._model = model
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embeddings.create(model=self._model, input=texts)
        return [d.embedding for d in resp.data]


def _surface_text(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return path.stem
    fm = FRONTMATTER_RE.match(text)
    body = text[fm.end() :] if fm else text
    fields = fm.group(1).splitlines() if fm else []
    if {"source: telegram", "source: google-form"}.intersection(fields):
        paragraphs = [
            line
            for line in body.splitlines()
            if not line.startswith(("# ", "> Source:", "![[", "*Related:", "---"))
        ]
    elif any(line.startswith("entity-type:") for line in fields):
        paragraphs = [body.partition("## Mentioned in")[0].strip()]
    elif path.parent.name == "Synthesis":
        paragraphs = [synthesis_text(body)]
    else:
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()][:2]
    tags = _extract_tags(text)
    parts: list[str] = [path.stem]
    if tags:
        parts.append("Tags: " + ", ".join(tags))
    parts.extend(paragraphs)
    joined = "\n".join(parts).strip()
    return joined[:SURFACE_MAX_CHARS] if len(joined) > SURFACE_MAX_CHARS else joined


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _vector_to_blob(vec: list[float] | np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def _blob_to_vector(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


@dataclass
class NearestHit:
    path: Path
    score: float
    passage: str = ""


def _topic_query(query: str) -> bool:
    return "[[" not in query and (query.rstrip().endswith("?") or len(query.split()) >= 4)


def _read_for_ranking(path: Path, root: Path, ignore: tuple[str, ...]) -> str:
    if excluded(path, root, ignore) or not is_available(path):
        return ""
    try:
        if path.resolve() != root.resolve() / path.relative_to(root):
            return ""
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""


def _with_topic_context(
    order: list[Path], candidates: list[NearestHit], root: Path, ignore: tuple[str, ...]
) -> list[Path]:
    """Keep the leading result and surface close overview matches alongside it."""
    if not order or not candidates:
        return order
    # A topic has to compete with the best note. Include a second only for a near tie.
    floor = max(MIN_CONTEXT_SCORE, 0.70 * candidates[0].score)
    topics = {}
    for hit in candidates[:TOPIC_WINDOW]:
        if hit.score < floor:
            break
        path = hit.path
        if path.parent != root / "Synthesis" or not path.stem.startswith("Core - "):
            continue
        text = _read_for_ranking(path, root, ignore)
        if not text:
            continue
        topics[path] = text.partition("## Reading list")[2]
        floor = max(floor, 0.90 * hit.score)
        if len(topics) == 2:
            break
    if not topics:
        return order

    # Resolve close topics with the sources cited by the strongest semantic matches.
    if len(topics) > 1:
        references = []
        for hit in candidates[:5]:
            if hit.path.parent.name in ENTITY_TYPE_FOLDERS.values():
                body = _read_for_ranking(hit.path, root, ignore)
                references.extend({ref.split("|")[-1].casefold() for _, ref in _read_observations(body) if ref})
            elif hit.path.parent.name != "Synthesis":
                references.append(hit.path.stem.casefold())

        def support(path: Path) -> int:
            reading = topics[path].casefold()
            return sum(f"|{ref}]]" in reading or f"[{ref}](" in reading for ref in references)

        winner = max(topics, key=support)
    else:
        winner = next(iter(topics))
    # Promote evidence only if it was independently retrieved from the same query.
    links = set(topics[winner].splitlines())
    context = [winner]
    for hit in candidates[:TOPIC_WINDOW]:
        if hit.score < MIN_CONTEXT_SCORE:
            break
        if (
            "- " + _link(hit.path.relative_to(root)) in links
            and not excluded(hit.path, root, ignore)
            and is_available(hit.path)
        ):
            context.append(hit.path)
            break
    if len(context) == 1:
        context.extend(topics)
    return list(dict.fromkeys([order[0], *context, *order]))


class SemanticIndex:
    """Per-note vector store backed by SQLite, with cosine nearest-neighbour search.

    Embeds titles, tags and note content, skipping boilerplate on structured pages.
    The first scan checks cached text hashes before trusting file timestamps.
    """

    def __init__(
        self,
        base_dir: Path,
        embedder: Embedder | None,
        *,
        ignore_dirs: tuple[str, ...] = IGNORE_DIRS,
        db_path: Path | None = None,
    ):
        self.base_dir = Path(base_dir)
        self.embedder = embedder
        self.ignore_dirs = ignore_dirs
        self.db_path = db_path or (self.base_dir / DB_RELATIVE_PATH)
        self._paths: list[Path] = []
        self._matrix: np.ndarray | None = None  # normalized (N, dim)
        self._mutations = threading.Lock()
        self._snapshot = threading.Lock()
        self._loaded = False
        self._passage_stamps: dict[str, tuple[int, str]] = {}
        self._ensure_db()

    @property
    def enabled(self) -> bool:
        return self.embedder is not None

    def _ensure_db(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if self.db_path.is_symlink():
            raise ValueError("Embedding cache cannot be a symlink")
        if not self.db_path.exists():
            self.db_path.touch(mode=0o600)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS embeddings (
                    path TEXT PRIMARY KEY,
                    mtime REAL NOT NULL,
                    text_hash TEXT NOT NULL,
                    dim INTEGER NOT NULL,
                    vector BLOB NOT NULL
                )
                """
            )

            conn.execute("""CREATE VIRTUAL TABLE IF NOT EXISTS passages USING fts5(
                path UNINDEXED, hash UNINDEXED, body)""")

    def _iter_vault_notes(self) -> Iterable[Path]:
        for path in self.base_dir.rglob("*.md"):
            if excluded(path, self.base_dir, self.ignore_dirs):
                continue
            if not is_available(path):
                log.warning("Skipping unavailable iCloud file: %s", path)
                continue
            yield path

    def refresh(self) -> None:
        """Reconcile external changes, pruning paths that are no longer eligible."""
        with self._mutations:
            self._sync(self._iter_vault_notes(), full=True)

    def update(self, paths: Iterable[Path]) -> None:
        """Apply a batch of writes, renames or removals without walking the vault."""
        with self._mutations:
            self._sync(set(paths), full=False)

    def _sync(self, paths: Iterable[Path], *, full: bool) -> None:
        if not self.enabled:
            self._paths, self._matrix = [], None
            return
        if not full and not self._loaded:
            self._sync(self._iter_vault_notes(), full=True)
            return
        changed = []
        touched = set()
        current = set()
        with sqlite3.connect(self.db_path) as conn:
            for path in paths:
                rel = path.relative_to(self.base_dir).as_posix()
                touched.add(rel)
                if excluded(path, self.base_dir, self.ignore_dirs) or not is_available(path):
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                current.add(rel)
                # ctime catches same-size rewrites that preserve mtime.
                stamp = float(getattr(stat, "st_ctime_ns", stat.st_mtime))
                row = conn.execute(
                    "SELECT mtime,text_hash,dim FROM embeddings WHERE path=?", (rel,)
                ).fetchone()
                if self._loaded and row and row[0] == stamp and row[2] == self.embedder.dim:
                    continue
                text = _surface_text(path)
                digest = _hash(text)
                if row and row[1] == digest and row[2] == self.embedder.dim:
                    if row[0] != stamp:
                        conn.execute("UPDATE embeddings SET mtime=? WHERE path=?", (stamp, rel))
                    continue
                changed.append((rel, stamp, digest, text))
            if full:
                touched = {row[0] for row in conn.execute("SELECT path FROM embeddings")}
            removed = touched - current
            conn.executemany("DELETE FROM embeddings WHERE path=?", [(rel,) for rel in removed])
            conn.executemany("DELETE FROM passages WHERE path=?", [(rel,) for rel in removed])
            for rel in removed:
                self._passage_stamps.pop(rel, None)
        if changed:
            # Publish local search even when the embedding provider stalls or fails.
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending = pool.submit(self._encode, changed)
                self._passages(current, full)
                vectors = pending.result()
        else:
            self._passages(current, full)
            vectors = {}
        if vectors:
            with sqlite3.connect(self.db_path) as conn:
                conn.executemany(
                    "INSERT OR REPLACE INTO embeddings VALUES (?,?,?,?,?)",
                    [
                        (rel, stamp, digest, len(vec), _vector_to_blob(vec))
                        for rel, (stamp, digest, vec) in vectors.items()
                    ],
                )
        if full:
            self._reload_matrix()
            self._loaded = True
        elif vectors or removed:
            replace = {self.base_dir / rel for rel in removed | vectors.keys()}
            keep = [i for i, path in enumerate(self._paths) if path not in replace]
            paths = [self._paths[i] for i in keep]
            chunks = [self._matrix[keep]] if keep else []
            if vectors:
                paths.extend(self.base_dir / rel for rel in vectors)
                chunks.append(
                    _normalize(np.asarray([x[2] for x in vectors.values()], dtype=np.float32))
                )
            with self._snapshot:
                self._paths = paths
                self._matrix = np.vstack(chunks) if chunks else None

    def _encode(
        self, changed: list[tuple[str, float, str, str]]
    ) -> dict[str, tuple[float, str, list[float]]]:
        vectors = {}
        for i in range(0, len(changed), EMBED_BATCH_SIZE):
            batch = changed[i : i + EMBED_BATCH_SIZE]
            encoded = self.embedder.embed([item[3] for item in batch])
            if len(encoded) != len(batch) or any(len(vec) != self.embedder.dim for vec in encoded):
                raise ValueError("Invalid embedding batch")
            for (rel, stamp, digest, _), vec in zip(batch, encoded):
                vectors[rel] = (stamp, digest, vec)
        return vectors

    def _originals(
        self, wanted: set[str], *, include_recovered: bool = True
    ) -> dict[str, list[str]]:
        journal = self.db_path.with_name("captures.sqlite3")
        folder = self.base_dir / "Raw/Captures"
        # Recovered editions require a live source URL. Avoid scanning the archive
        # on every text capture, project, synthesis and saved answer.
        if include_recovered and (self.base_dir / "Raw/Recovered").is_dir() and len(wanted) <= 8:
            include_recovered = any(
                _extract_urls(_read_for_ranking(self.base_dir / rel, self.base_dir, self.ignore_dirs))
                for rel in wanted
            )
        records = recovered(self.base_dir, wanted) if include_recovered else {}
        if not journal.is_file() or journal.is_symlink() or not folder.is_dir():
            return records
        if folder.resolve() != self.base_dir.resolve() / "Raw/Captures":
            return records
        from contextlib import closing

        with closing(sqlite3.connect(journal.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            tokens = {
                t: (p, s)
                for t, p, s in db.execute(
                    "SELECT token,path,source FROM operations WHERE status='saved'"
                )
                if p in wanted
            }
        if not tokens:
            return records
        for file in folder.glob("*.json"):
            if file.is_symlink() or not is_available(file):
                continue
            raw = file.read_bytes()
            if hashlib.sha256(raw).hexdigest() != file.stem:
                continue
            record = json.loads(raw)
            item = tokens.get(record.get("capture"))
            if not item or item[1] != record.get("text"):
                continue
            path, source = item
            texts = records.setdefault(path, [])
            if source:
                texts.append(source)
            for url, text in record.get("pages", {}).items():
                if isinstance(text, str) and text.strip():
                    texts.append(f"{url}\n{text}")
        return records

    def _outbound_passages(self, matches: dict[Path, str]) -> dict[Path, str]:
        """Only expose passages reproducible from a live note or a saved Telegram capture."""
        if not matches:
            return {}
        paths = {p: p.relative_to(self.base_dir).as_posix() for p in matches}
        originals = self._originals(set(paths.values()), include_recovered=False)
        safe = {}
        for path, rel in paths.items():
            note = _read_for_ranking(path, self.base_dir, self.ignore_dirs)
            if not note:
                continue
            body = _strip_frontmatter(note).strip()
            if path.parent.name == "Synthesis":
                body = synthesis_text(body)
            if any(
                matches[path] in text for text in [path.stem + "\n" + body, *originals.get(rel, [])]
            ):
                safe[path] = matches[path]
        return safe

    def _passages(self, paths: set[str], full: bool) -> None:
        originals = self._originals(paths)
        current = {}
        stamps = {}
        unchanged = set()
        for rel in paths:
            path = self.base_dir / rel
            if path.resolve() != self.base_dir.resolve() / rel or not is_available(path):
                continue
            stamps[rel] = (path.stat().st_ctime_ns, _hash(json.dumps(originals.get(rel, []))))
            if self._passage_stamps.get(rel) == stamps[rel]:
                unchanged.add(rel)
                continue
            body = _strip_frontmatter(path.read_text(encoding="utf-8", errors="ignore")).strip()
            if path.parent.name == "Synthesis":
                body = synthesis_text(body)
            for text in [path.stem + "\n" + body, *originals.get(rel, [])]:
                if not text or text in body:
                    continue
                for offset in range(0, len(text), 1800):
                    part = text[offset : offset + 2000].strip()
                    if part:
                        current[rel, _hash(part)] = part
                    if offset + 2000 >= len(text):
                        break
        with sqlite3.connect(self.db_path) as conn:
            if not full and paths == unchanged:
                return
            sql = "SELECT path,hash FROM passages"
            params = ()
            if not full and len(paths) <= 500:
                params = tuple(paths - unchanged)
                sql += " WHERE path IN (" + ",".join("?" for _ in params) + ")"
            old = {
                (p, h)
                for p, h in conn.execute(sql, params)
                if (full or p in paths) and p not in unchanged
            }
            conn.executemany("DELETE FROM passages WHERE path=? AND hash=?", old - current.keys())
            conn.executemany(
                "INSERT INTO passages(path,hash,body) VALUES (?,?,?)",
                [(*key, current[key]) for key in current.keys() - old],
            )
        if full:
            self._passage_stamps.clear()
        self._passage_stamps.update(stamps)

    def refresh_passages(self) -> None:
        """Build a local SQLite full-text index without contacting an AI provider."""
        with self._mutations:
            paths = {p.relative_to(self.base_dir).as_posix() for p in self._iter_vault_notes()}
            self._passages(paths, True)

    def search_passages(self, query: str, k: int = 10) -> list[NearestHit]:
        terms = list(dict.fromkeys(re.findall(r"\w+", query.casefold())))[:20]
        if not terms or k <= 0:
            return []
        match = " AND ".join(f'"{term}"' for term in terms)
        best = {}
        with sqlite3.connect(self.db_path) as conn:
            for rel, body, score in conn.execute(
                "SELECT path,body,rank FROM passages WHERE passages MATCH ? ORDER BY rank", (match,)
            ):
                path = self.base_dir / rel
                if (
                    path in best
                    or Path(rel).is_absolute()
                    or ".." in Path(rel).parts
                    or excluded(path, self.base_dir, self.ignore_dirs)
                    or path.resolve() != self.base_dir.resolve() / rel
                    or not path.is_file()
                    or not is_available(path)
                ):
                    continue
                best[path] = NearestHit(path, -score, body)
                if len(best) >= k:
                    break
        return list(best.values())

    def _reload_matrix(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT path, vector FROM embeddings ORDER BY path").fetchall()
        with self._snapshot:
            self._paths = [self.base_dir / r[0] for r in rows]
            self._matrix = (
                _normalize(np.vstack([_blob_to_vector(r[1]) for r in rows])) if rows else None
            )

    def nearest(
        self, query: str, k: int = 5, *, passages: bool = False, rerank: bool = True
    ) -> list[NearestHit]:
        with self._snapshot:
            paths, matrix = self._paths, self._matrix
        if not self.enabled or matrix is None or not paths or k <= 0:
            return []
        query_vec = self.embedder.embed([query])
        if not query_vec:
            return []
        q = np.asarray(query_vec[0], dtype=np.float32)
        if q.shape[0] != matrix.shape[1]:
            log.warning(
                "SemanticIndex: query dim %d != stored dim %d; rebuild cache",
                q.shape[0],
                matrix.shape[1],
            )
            return []
        q = q / (np.linalg.norm(q) or 1.0)
        scores = matrix @ q
        contextual = rerank and _topic_query(query)
        limit = max(k, TOPIC_WINDOW) if contextual else k
        if passages:
            matches = self.search_passages(query, limit)
            scores_by_path = dict(zip(paths, scores, strict=True))
            for rank, match in enumerate(matches):
                if match.path in scores_by_path:
                    scores_by_path[match.path] += 1 / (1 + rank)
            snippets = {m.path: m.passage for m in matches}
            merged = [
                NearestHit(path, float(score), snippets.get(path, ""))
                for path, score in scores_by_path.items()
                if path.is_file()
                and is_available(path)
                and not excluded(path, self.base_dir, self.ignore_dirs)
            ]
            hits = sorted(merged, key=lambda hit: -hit.score)[:limit]
        else:
            if limit >= len(scores):
                order = np.argsort(-scores)
            else:
                top = np.argpartition(-scores, limit)[:limit]
                order = top[np.argsort(-scores[top])]
            hits = [NearestHit(path=paths[i], score=float(scores[i])) for i in order]
        if contextual:
            lookup = {h.path: h for h in hits}
            ranked = _with_topic_context(list(lookup), hits, self.base_dir, self.ignore_dirs)
            return [lookup[p] for p in ranked[:k]]
        return hits[:k]

    def nearest_excluding(self, query: str, exclude: Path, k: int = 5) -> list[NearestHit]:
        hits = self.nearest(query, k=k + 1, rerank=False)
        return [h for h in hits if h.path != exclude][:k]

    def nearest_for_path(self, path: Path, k: int = 5) -> list[NearestHit]:
        """Use the cached vector for `path` (no re-embedding) to find neighbours."""
        with self._snapshot:
            paths, matrix = self._paths, self._matrix
        if not self.enabled or matrix is None or not paths:
            return []
        try:
            idx = paths.index(path)
        except ValueError:
            return []
        q = matrix[idx]
        scores = matrix @ q
        scores[idx] = -np.inf  # exclude self
        take = min(k, len(scores) - 1)
        if take <= 0:
            return []
        top = np.argpartition(-scores, take)[:take]
        order = top[np.argsort(-scores[top])]
        return [NearestHit(path=paths[i], score=float(scores[i])) for i in order]


RRF_K = 60


def _category_for(path: Path, base_dir: Path) -> str:
    if path.parent == base_dir:
        return "/"
    return path.parent.relative_to(base_dir).as_posix()


def _semantic_snippet(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    body = _strip_frontmatter(text).strip()
    if not body:
        return ""
    return " ".join(body.split())[: SNIPPET_WINDOW * 2]


def hybrid_search(
    base_dir: Path,
    query: str,
    k: int,
    semantic_index: SemanticIndex | None = None,
) -> list[SearchHit]:
    """Fuse note matches with local passages and optional semantic results."""
    ignore = (
        semantic_index.ignore_dirs if isinstance(semantic_index, SemanticIndex) else IGNORE_DIRS
    )
    bm25 = search_vault(base_dir, query, k=max(k, 10), ignore_dirs=ignore)
    if semantic_index is None:
        return bm25[:k]

    contextual = (
        isinstance(semantic_index, SemanticIndex) and semantic_index.enabled and _topic_query(query)
    )
    if not semantic_index.enabled:
        if not isinstance(semantic_index, SemanticIndex):
            return bm25[:k]
        semantic = semantic_index.search_passages(query, k=max(k, 10))
        if not semantic:
            return bm25[:k]
    elif isinstance(semantic_index, SemanticIndex):
        limit = max(k, TOPIC_WINDOW if contextual else 10)
        semantic = semantic_index.nearest(query, k=limit, passages=True, rerank=False)
    else:
        semantic = semantic_index.nearest(query, k=max(k, 10))
    if not semantic and not bm25:
        return []

    # RRF: aggregate reciprocal ranks from both lists.
    scores: dict[Path, float] = {}
    bm25_lookup: dict[Path, SearchHit] = {h.path: h for h in bm25}
    for rank, hit in enumerate(bm25):
        scores[hit.path] = scores.get(hit.path, 0.0) + 1.0 / (RRF_K + rank)
    term_count = len(set(re.findall(r"\w+", query.casefold())))
    for rank, hit in enumerate(semantic):
        # The full-text query requires every term. Break ties with partial note matches.
        complete_match = 3 <= term_count <= 20 and bool(getattr(hit, "passage", ""))
        scores[hit.path] = scores.get(hit.path, 0.0) + (1.5 if complete_match else 1.0) / (
            RRF_K + rank
        )

    named = named_titles(query)
    ordered = sorted(scores, key=lambda p: (p.stem.lower() not in named, -scores[p]))
    if contextual:
        ordered = _with_topic_context(ordered, semantic, base_dir, ignore)
    hits: list[SearchHit] = []
    for path in ordered[:k]:
        existing = bm25_lookup.get(path)
        if existing is not None:
            hits.append(
                SearchHit(
                    path=existing.path,
                    title=existing.title,
                    snippet=existing.snippet,
                    score=existing.score,
                    category=existing.category,
                )
            )
        else:
            hits.append(
                SearchHit(
                    path=path,
                    title=path.stem,
                    snippet=_semantic_snippet(path),
                    score=0,
                    category=_category_for(path, base_dir),
                )
            )
    selected = {hit.path for hit in hits}
    by_path = {
        hit.path: hit.passage
        for hit in semantic
        if getattr(hit, "passage", "") and hit.path in selected
    }
    if isinstance(semantic_index, SemanticIndex):
        by_path = semantic_index._outbound_passages(by_path)
    for hit in hits:
        hit.passage = by_path.get(hit.path, "")
        if hit.passage:
            hit.snippet = _make_snippet(hit.passage, [query.lower()])
    return hits
