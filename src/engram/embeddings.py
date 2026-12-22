from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import EMBEDDING_DIM, EMBEDDING_MODEL
from .vault import (
    FRONTMATTER_RE,
    SEARCH_EXCLUDES,
    SNIPPET_WINDOW,
    SearchHit,
    _extract_tags,
    _strip_frontmatter,
    excluded,
    is_available,
    named_titles,
    search_vault,
    synthesis_text,
)

log = logging.getLogger(__name__)

DB_RELATIVE_PATH = Path(".tg-obsidian-bot") / "embeddings.db"
EMBED_BATCH_SIZE = 64
SURFACE_MAX_CHARS = 2000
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
    if "source: telegram" in fields:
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
        vectors = {}
        for i in range(0, len(changed), EMBED_BATCH_SIZE):
            batch = changed[i : i + EMBED_BATCH_SIZE]
            encoded = self.embedder.embed([item[3] for item in batch])
            if len(encoded) != len(batch) or any(len(vec) != self.embedder.dim for vec in encoded):
                raise ValueError("Invalid embedding batch")
            for (rel, stamp, digest, _), vec in zip(batch, encoded):
                vectors[rel] = (stamp, digest, vec)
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

    def _reload_matrix(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT path, vector FROM embeddings ORDER BY path").fetchall()
        with self._snapshot:
            self._paths = [self.base_dir / r[0] for r in rows]
            self._matrix = (
                _normalize(np.vstack([_blob_to_vector(r[1]) for r in rows])) if rows else None
            )

    def nearest(self, query: str, k: int = 5) -> list[NearestHit]:
        with self._snapshot:
            paths, matrix = self._paths, self._matrix
        if not self.enabled or matrix is None or not paths:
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
        if k >= len(scores):
            order = np.argsort(-scores)
        else:
            top = np.argpartition(-scores, k)[:k]
            order = top[np.argsort(-scores[top])]
        return [NearestHit(path=paths[i], score=float(scores[i])) for i in order]

    def nearest_excluding(self, query: str, exclude: Path, k: int = 5) -> list[NearestHit]:
        hits = self.nearest(query, k=k + 1)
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
    """BM25-only when semantic_index is None or disabled; otherwise RRF fusion of both."""
    ignore = (
        semantic_index.ignore_dirs if isinstance(semantic_index, SemanticIndex) else IGNORE_DIRS
    )
    bm25 = search_vault(base_dir, query, k=max(k, 10), ignore_dirs=ignore)
    if semantic_index is None or not semantic_index.enabled:
        return bm25[:k]

    semantic = semantic_index.nearest(query, k=max(k, 10))
    if not semantic and not bm25:
        return []

    # RRF: aggregate reciprocal ranks from both lists.
    scores: dict[Path, float] = {}
    bm25_lookup: dict[Path, SearchHit] = {h.path: h for h in bm25}
    for rank, hit in enumerate(bm25):
        scores[hit.path] = scores.get(hit.path, 0.0) + 1.0 / (RRF_K + rank)
    for rank, hit in enumerate(semantic):
        scores[hit.path] = scores.get(hit.path, 0.0) + 1.0 / (RRF_K + rank)

    named = named_titles(query)
    ordered = sorted(scores.items(), key=lambda x: (x[0].stem.lower() not in named, -x[1]))[:k]
    hits: list[SearchHit] = []
    for path, fused in ordered:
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
    return hits
