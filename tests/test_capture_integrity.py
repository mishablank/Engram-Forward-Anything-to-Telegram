from pathlib import Path

import pytest

from engram import bot, inbox, wiki
from engram.linker import Enrichment
from tests.test_capture_queue import client, make_state, update


def put(path: Path, text: str) -> Path:
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text)
    return path


async def capture(
    state, monkeypatch, raw: str = "A sufficiently clear observation."
) -> Path:
    monkeypatch.setattr(bot, "find_semantic_duplicate", lambda *_: None)
    path, _ = await bot._process_messages(
        state, [update(client(), 1, raw).message], chat_id=42
    )
    return path


async def test_validate_at_publish(tmp_path, monkeypatch):
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    for target in (
        "Concepts/conductor",
        "Projects/Conductor",
        "Concepts/DESIGN.md",
        "AI/Gone",
    ):
        put(root / f"{target}.md", "data")
    state.refresh_vault()
    (root / "AI/Gone.md").unlink()
    note = Enrichment(
        "Test",
        "- **Report** · A · See [[Missing|plain]].",
        ["Conductor", "Projects/Conductor", "Gone", "DESIGN.md", "DESIGN.md", "Bad]]"],
        [],
        "AI",
        confidence="high",
    )
    monkeypatch.setattr(bot, "enrich_note", lambda *a, **kw: note)
    text = (await capture(state, monkeypatch)).read_text()
    assert "[[Conductor]]" not in text and "Gone" not in text
    assert "[[Projects/Conductor|Conductor]]" in text
    assert text.count("[[Concepts/DESIGN.md.md|DESIGN.md]]") == 1
    assert "See plain." in text and "Bad]]" not in text
    assert "review: pending" not in text


async def test_edited_external_rename_rebinds_journal_and_backlinks(
    tmp_path, monkeypatch
):
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    note = Enrichment(
        "First", "- **Report** · A · Original.", [], [], "AI", confidence="high"
    )
    monkeypatch.setattr(bot, "enrich_note", lambda *a, **kw: note)
    p = await capture(state, monkeypatch)
    original = p.read_bytes()
    state.journal.save("second", 42, p, original, original + b"More\n", "second")
    link = put(
        root / "Projects/App.md",
        f"## Observations\n- A ([[{p.stem}]])\n\n## Mentioned in\n- [[{p.stem}]]\n",
    )
    alias = put(
        root / "AI/Related.md", f"[[AI/{p.stem}#Here|Example]]\n`[[{p.stem}]]`\n"
    )
    q = root / "Other/New name.md"
    q.parent.mkdir(exist_ok=True)
    p.rename(q)
    q.write_text(q.read_text().replace("# First", "# Edited"))
    state.refresh_vault()
    assert state.journal.latest()[42] == state._last_capture[42] == q
    assert {x[0] for x in state.journal.db.execute("select path from operations")} == {
        "Other/New name.md"
    }
    assert state.journal.operation("second")["after"] == original + b"More\n"
    assert "[[Other/New name#Here|Example]]" in alias.read_text()
    assert f"`[[{p.stem}]]`" in alias.read_text()
    assert p.stem not in link.read_text() and "New name" in link.read_text()
    with pytest.raises(bot.Conflict):
        state.journal.undo(42)


def test_legacy_rename_rejects_copy_and_archive(tmp_path, monkeypatch):
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    p = root / "AI/Old.md"
    state.journal.save("a", 1, p, None, b"# Original\n", "raw")
    put(root / "Maintenance/Old.md", "# Original\n")
    put(root / "Raw/Old.md", "# Original\n")
    q = p.rename(root / "AI/New.md")
    duplicate = put(root / "AI/Copy.md", q.read_text())
    state.refresh_vault()
    assert state.journal.latest()[1] == p
    duplicate.unlink()
    state.refresh_vault()
    assert state.journal.latest()[1] == q


def test_move_keeps_all_versions(tmp_path, monkeypatch):
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    p = root / "AI/Old.md"
    state.journal.save("a", 1, p, None, b"alpha", "raw")
    state.journal.save("b", 1, p, b"alpha", b"beta", "more")
    put(root / "Other/Old.md", "unrelated")
    new = bot._move_capture(state, p, root / "Other", b"beta")
    assert state.journal.operation("a")["path"] == "Other/Old (2).md"
    assert state.journal.undo(1) == new
    assert state.journal.undo(1) == new


@pytest.mark.parametrize("readable", [True, False])
async def test_review_evidence_separate_from_routing(tmp_path, monkeypatch, readable):
    state = make_state(tmp_path, monkeypatch)
    url = "https://example.org/paper"
    note = Enrichment(
        "Study",
        "- **Hypothesis** · Author · A filter may help.",
        [],
        [],
        "Reading",
        confidence="medium" if readable else "high",
    )
    monkeypatch.setattr(bot, "enrich_note", lambda *a, **kw: note)
    monkeypatch.setattr(
        bot, "fetch_urls", lambda _: {url: "A filter may help."} if readable else {}
    )
    path = await capture(state, monkeypatch, url)
    assert inbox.is_pending(path.read_text()) == (not readable)
    if readable:
        assert path.parent.name == "Reading"
    else:
        assert "review-reason:" in path.read_text()
        assert inbox.clear_pending(path)
        assert "review-reason:" not in path.read_text()


def test_inbox_skips_non_sources(tmp_path):
    for folder in [
        "Maintenance/Benchmarks",
        "Raw",
        "Synthesis",
        "Answers",
        "Projects",
        "Other",
    ]:
        put(tmp_path / folder / "test.md", "---\nreview: pending\n---\n")
    assert inbox.find_pending(tmp_path) == [tmp_path / "Other/test.md"]


def test_previous_snapshot_identifies_legacy_rename(tmp_path, monkeypatch):
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    original = root / "AI/Capture.md"
    state.journal.save("first", 1, original, None, b"# First", "message")
    edited = "# Reviewed\nMore context."
    original.write_text(edited)
    wiki._store(
        root,
        "Notes",
        wiki._json({"note": "AI/Capture.md", "markdown": edited}),
        ".json",
    )
    moved = original.rename(original.with_name("New title.md"))
    state.refresh_vault()
    assert state.journal.latest()[1] == moved
    with pytest.raises(bot.Conflict):
        state.journal.undo(1)


def test_relink_uses_real_target_and_skips_ambiguous_stems(tmp_path):
    from types import SimpleNamespace

    from engram.relinker import relink_note
    from engram.vault import SEARCH_EXCLUDES

    p = put(tmp_path / "AI/Mine.md", "# Mine")
    put(tmp_path / "Concepts/conductor.md", "# component")
    app = put(tmp_path / "Projects/Conductor.md", "# app")
    hits = [
        SimpleNamespace(path=x, score=1) for x in (p, app, app, tmp_path / "Gone.md")
    ]
    index = SimpleNamespace(
        enabled=True,
        base_dir=tmp_path,
        ignore_dirs=SEARCH_EXCLUDES,
        nearest_for_path=lambda *a, **kw: hits,
    )
    assert relink_note(p, index)[0]
    assert p.read_text().count("[[Projects/Conductor|Conductor]]") == 1
    assert "Gone" not in p.read_text() and "[[Mine]]" not in p.read_text()
    assert not relink_note(p, index)[0]


def test_medium_confidence_attributed_discussion():
    note = Enrichment(
        "Question",
        "- **Hypothesis** · Author · A test could help.",
        [],
        [],
        "Other",
        confidence="medium",
    )
    body = "A discussion about one idea.\nSource · AGENCY · 29 Dec"
    assert not inbox.review_reasons(note, body, [], {}, ("Other",), None)
    assert inbox.review_reasons(note, "unclear", [], {}, ("Other",), None)
    assert inbox.review_reasons(note, body, ["a", "b"], {"a": "text"}, ("Other",), None)
    note.failed = True
    assert inbox.review_reasons(note, body, [], {}, ("Other",), "Other")


def test_duplicate_identity_stays_unbound(tmp_path, monkeypatch):
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    p = root / "AI/Before.md"
    body = "---\nengram-id: " + "a" * 64 + "\n---\n# Original"
    state.journal.save("id", 1, p, None, body.encode(), "raw")
    p.rename(root / "AI/First.md")
    other = put(root / "AI/Second.md", body + " manual")
    state.refresh_vault()
    assert state.journal.latest()[1] == p
    other.unlink()
    state.refresh_vault()
    assert state.journal.latest()[1] == root / "AI/First.md"


def test_undo_never_accepts_a_concurrent_review_edit(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    path = state.config.base_dir / "AI/Test.md"
    original = b"---\nreview: pending\n---\n# Test\n"
    state.journal.save("review", 1, path, None, original, "raw")
    write = inbox.atomic_write

    def edit_after_write(path: Path, data: bytes, expected: bytes) -> None:
        write(path, data, expected)
        path.write_bytes(data + b"Manual edit\n")

    monkeypatch.setattr(inbox, "atomic_write", edit_after_write)
    bot._move_capture(state, path, path.parent, original)
    with pytest.raises(bot.Conflict):
        state.journal.undo(1)
    assert path.read_bytes().endswith(b"Manual edit\n")


def test_merge_preserves_capture_identity() -> None:
    from engram.note_writer import is_safe_merge

    original = "---\nengram-id: " + "a" * 64 + "\n---\n# Original"
    assert is_safe_merge(original, original + "\nUpdate")
    assert not is_safe_merge(original, "---\ntags: []\n---\n# Updated")
    assert not is_safe_merge(original, original.replace("a" * 64, "b" * 64))


def test_redirect_respects_literal_md_title(tmp_path: Path) -> None:
    from engram.links import Links

    put(tmp_path / "AI/Old.md.md", "Literal title")
    moved = put(tmp_path / "AI/New.md", "Renamed")
    note = put(tmp_path / "Other.md", "[[Old.md]] and [[AI/Old]]")
    Links(tmp_path).redirect({tmp_path / "AI/Old.md": moved})
    assert note.read_text() == "[[Old.md]] and [[AI/New|New]]"
