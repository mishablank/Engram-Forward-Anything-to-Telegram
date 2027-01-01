import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from engram import fetcher, wiki
from engram.embeddings import SemanticIndex, hybrid_search
from engram.linker import _build_notes_block, _build_user_message, answer_from_vault


class Words:
    dim = 2

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[1, 0] if "sundial" in s else [0, 1] for s in texts]


def test_offline_fts_is_independent_of_embedding_provider(tmp_path: Path) -> None:
    (tmp_path / "Book.md").write_text("opening\n\n" + "unknown " * 1100 + "blue sundial")
    (tmp_path / "Raw").mkdir()
    (tmp_path / "Raw/test.md").write_text("blue sundial")
    idx = SemanticIndex(tmp_path, None, db_path=tmp_path / "reading.db")
    idx.refresh_passages()
    hits = idx.search_passages("blue sundial")
    assert len(hits) == 1 and hits[0].path.name == "Book.md"
    assert "blue sundial" in hits[0].passage
    assert "blue sundial" in _build_notes_block(hybrid_search(tmp_path, "blue sundial", 3, idx))
    assert not idx.search_passages('"" ***')
    (tmp_path / "Book.md").write_text("new")
    idx.refresh_passages()
    assert not idx.search_passages("sundial")


def test_deep_passages_survive_restart_and_edits(tmp_path: Path) -> None:
    page = tmp_path / "Book.md"
    page.write_text("preface\n\none\n\n" + "history " * 1400 + "sundial")
    idx = SemanticIndex(tmp_path, Words())
    idx.refresh()
    idx = SemanticIndex(tmp_path, Words())
    idx.refresh()
    hits = hybrid_search(tmp_path, "sundial", 5, idx)
    assert len(hits) == 1 and "sundial" in _build_notes_block(hits)
    page.write_text("preface\n\none\n\n" + "history " * 1400 + "pendulum")
    idx.update([page])
    assert "sundial" not in _build_notes_block(hybrid_search(tmp_path, "sundial", 5, idx))
    page.unlink()
    idx.refresh()
    assert not hybrid_search(tmp_path, "sundial", 5, idx)


def test_raw_search_requires_live_capture(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    root.mkdir()
    db = tmp_path / "embeddings.db"
    with sqlite3.connect(tmp_path / "captures.sqlite3") as c:
        c.execute("create table operations(token,path,status,source)")
        c.execute("insert into operations values ('ok','Article.md','saved','https://example.org')")
    (root / "Article.md").write_text("summary")
    wiki.archive(root, "ok", "https://example.org", {"https://example.org": "sundial in Turin"}, [])
    wiki.archive(root, "no", "test", {"url": "private text"}, [])
    idx = SemanticIndex(root, Words(), db_path=db)
    idx.refresh()
    hits = hybrid_search(root, "sundial", 3, idx)
    assert hits[0].path.name == "Article.md"
    assert "sundial in Turin" in _build_notes_block(hits)
    assert "private text" not in _build_notes_block(hits)
    with sqlite3.connect(tmp_path / "captures.sqlite3") as c:
        c.execute("update operations set status='undone'")
    idx.refresh()
    assert "sundial" not in _build_notes_block(hybrid_search(root, "sundial", 3, idx))


def test_archive_preserves_more_than_enrichment_window(monkeypatch: pytest.MonkeyPatch) -> None:
    long = "x" * 31000 + "final sentence"
    monkeypatch.setattr(
        httpx.HTTPTransport, "handle_request", lambda *_: httpx.Response(200, text=long)
    )
    url = "https://example.org/post"
    assert fetcher.fetch_url(url) == long
    assert "final sentence" not in _build_user_message(url, {url: long})


def test_recovered_sources_require_matching_live_note_and_hash(tmp_path: Path) -> None:
    from engram.recovery import save

    root = tmp_path / "vault"
    root.mkdir()
    note = root / "Old.md"
    url = "https://example.org/post"
    note.write_text(f"Summary\n> Source: {url}")
    params = (
        root,
        Path("Old.md"),
        url,
        "reader",
        "2027-01-01T00:00:00+00:00",
        "Text unique to a recovered article. " * 95 + "violet sundial",
    )
    file = save(*params)
    assert save(*params) == file
    idx = SemanticIndex(root, None, db_path=tmp_path / "offline.db")
    idx.refresh_passages()
    assert idx.search_passages("violet sundial")[0].path == note
    assert "violet sundial" in idx.search_passages("violet sundial")[0].passage
    for provider in (None, Words()):
        search = SemanticIndex(root, provider, db_path=tmp_path / "offline.db")
        if provider:
            search.refresh()
        hits = hybrid_search(root, "violet sundial", 3, search)
        assert hits[0].path == note
        assert "violet sundial" not in _build_notes_block(hits)
        assert "violet sundial" not in hits[0].snippet
        assert not hits[0].passage
        client = MagicMock()
        answer_from_vault("sundial", root, client, semantic_index=search)
        prompt = client.messages.create.call_args.kwargs["messages"][0]["content"]
        assert "Summary" in prompt
        assert "violet sundial" not in prompt
    assert set(root.rglob("*.md")) == {note}
    (root / "Partial.md").write_text("Recovered violet " * 5)
    idx.refresh_passages()
    assert hybrid_search(root, "recovered violet sundial", 1, idx)[0].path == note
    note.write_text("Summary\n> Source: https://example.org/different")
    idx.refresh_passages()
    assert not idx.search_passages("violet sundial")
    with pytest.raises(ValueError):
        save(*params)
    note.write_text(f"> Source: {url}")
    file.write_text("a fabricated violet sundial")
    idx.refresh_passages()
    assert not idx.search_passages("violet sundial")


def test_recovery_rejects_login_error_and_partial_pages(tmp_path: Path) -> None:
    from engram.recovery import save

    url = "https://example.org/post"
    (tmp_path / "Old.md").write_text(f"> Source: {url}")
    for text in (
        "",
        "Title: Just a moment...\nChecking your browser",
        "Warning: Target URL returned error 404: Not Found",
        "content\n...[truncated]",
    ):
        with pytest.raises(ValueError):
            save(tmp_path, Path("Old.md"), url, "reader", "2027-01-01T10:00:00+00:00", text)
