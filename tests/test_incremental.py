from pathlib import Path

from engram.embeddings import SemanticIndex, hybrid_search
from engram.vault import scan_vault
from tests.test_embeddings import StubEmbedder


def test_update_matches_full_scan_through_move_and_delete(tmp_path: Path) -> None:
    older = tmp_path / "a.md"
    newer = tmp_path / "2026-12-19 10-10 A.md"
    url = "https://example.org/x"
    older.write_text(f"# Same title\n> Source: {url}\n#old")
    index = scan_vault(tmp_path)
    newer.write_text(f"# Same title\n> Source: {url}\n#new https://example.org/citation")
    index.update(newer)
    assert index == scan_vault(tmp_path)
    assert index.find_by_url("https://example.org/citation") is None
    assert index.find_by_title("same title") == newer
    newer.write_text("# Changed\n#later")
    index.update(newer)
    assert index.find_by_title("same title") == older
    assert index.tags == ["later", "old"]
    dest = newer.rename(tmp_path / "moved.md")
    index.update(newer)
    index.update(dest)
    assert index == scan_vault(tmp_path)
    dest.unlink()
    index.update(dest)
    assert index == scan_vault(tmp_path)


def test_vectors_batch_updates_and_no_unchanged_reads(tmp_path: Path, monkeypatch) -> None:
    a, b = tmp_path / "a.md", tmp_path / "b.md"
    for p in (a, b):
        p.write_text(p.stem)
    embed = StubEmbedder()
    idx = SemanticIndex(tmp_path, embed)
    idx.refresh()
    embed.calls.clear()
    orig = Path.read_text

    def read(p: Path, **kw) -> str:
        assert p != a
        return orig(p, **kw)

    monkeypatch.setattr(Path, "read_text", read)
    b.write_text("changed")
    idx.update([b])
    assert embed.calls == [["b\nchanged"]]
    assert idx.nearest("changed", 1)[0].path == b
    idx.refresh()
    b.unlink()
    idx.update([b])
    assert idx._paths == [a]


def test_private_paths_excluded_from_context_and_remote_search(tmp_path: Path) -> None:
    folder = tmp_path / "Personal" / "Hidden"
    folder.mkdir(parents=True)
    (folder / "private.md").write_text("Very private text #hidden")
    (tmp_path / "public.md").write_text("other")
    skip = ("attachments", "Personal/Hidden")
    meta = scan_vault(tmp_path, skip)
    assert meta.titles == ["public"]
    emb = StubEmbedder()
    idx = SemanticIndex(tmp_path, emb, ignore_dirs=skip)
    idx.refresh()
    assert "private" not in repr(emb.calls)
    assert all(hit.title != "private" for hit in hybrid_search(tmp_path, "private", 10, idx))


def test_candidate_titles_limit_and_relevance(tmp_path: Path) -> None:
    for i in range(50):
        (tmp_path / f"Unrelated example {i}.md").write_text("unrelated")
    (tmp_path / "Zircon propulsion.md").write_text("# Aerospace")
    idx = scan_vault(tmp_path)
    context = idx.context("Advances in zircon propulsion systems")
    assert len(context.titles) == 25
    assert context.titles[0] == "Zircon propulsion"
    assert len(idx.titles) == 51
