import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from zipfile import ZipFile

import pytest
from openai import OpenAI

from engram import bot, wiki
from engram.journal import Conflict
from engram.linker import answer_from_vault
from engram.vault import scan_vault
from tests.test_bot import _fake_message, _fake_update
from tests.test_capture_queue import make_state
from tests.test_openai_capture import reply


def put(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def example(root: Path) -> tuple[Path, Path, Path]:
    a = put(root / "AI/First.md", "# First\nPilot begins in March.\n[[Missing]]")
    b = put(root / "AI/Next.md", "# Next\nPilot now starts in May.")
    page = put(
        root / "Projects/Orchid.md",
        "---\nentity-type: project\n---\n# Orchid\n## Observations\n"
        "- March launch ([[First]])\n- Date revised ([[Next]])\n## Mentioned in\n",
    )
    return a, b, page


def response() -> dict:
    return {
        "claims": [
            {
                "text": "The pilot moved from March to May.",
                "evidence": [
                    {"id": 1, "passage": 1},
                    {"id": 2, "passage": 1},
                ],
                "conflict": True,
            }
        ],
        "question": "Has the new date been confirmed?",
    }


def test_maintenance_idempotent_cited_and_nondestructive(tmp_path: Path, monkeypatch) -> None:
    a, b, page = example(tmp_path)
    before = [p.read_bytes() for p in (a, b, page)]
    generate = MagicMock(side_effect=[json.dumps(response()), '{"supported":[1]}'] * 2)
    monkeypatch.setattr(wiki, "complete", generate)
    wiki.maintain(tmp_path, MagicMock())
    dest = next((tmp_path / "Synthesis").glob("*.md"))
    body = dest.read_text()
    assert "[[AI/First|First]]" in body and "[[AI/Next|Next]]" in body
    assert "March to May" in body and "Conflicting" in body and "confirmed?" in body
    assert "Pilot begins in March." in body and "Pilot now starts in May." in body
    assert "First" in (tmp_path / "index.md").read_text()
    assert "Missing" in (tmp_path / "Maintenance/Health.md").read_text()
    assert [p.read_bytes() for p in (a, b, page)] == before
    files = {p: p.stat().st_mtime_ns for p in tmp_path.rglob("*") if p.is_file()}
    wiki.maintain(tmp_path, MagicMock())
    assert files == {p: p.stat().st_mtime_ns for p in files}
    assert generate.call_count == 2
    a.write_text(a.read_text() + "\nDetails follow.")
    wiki.maintain(tmp_path, MagicMock())
    assert generate.call_count == 4
    dest.write_text(body + "My own edits.")
    b.write_text(b.read_text() + "\nOther details.")
    wiki.maintain(tmp_path, MagicMock())
    assert dest.read_text().endswith("My own edits.")
    assert "edited" in (tmp_path / "Maintenance/Health.md").read_text().lower()


@pytest.mark.parametrize(
    "bad", ["wrong id", "fake quote", "no support", "malicious", "error", "rejected"]
)
def test_reject_bad_synthesis_and_retry(tmp_path: Path, monkeypatch, bad: str) -> None:
    example(tmp_path)
    obj = response()
    claim = obj["claims"][0]
    if bad == "wrong id":
        claim["evidence"][0]["id"] = 99
    elif bad == "fake quote":
        claim["evidence"][0]["passage"] = 42
    elif bad == "no support":
        claim["evidence"] = []
    elif bad == "malicious":
        claim["text"] = "![[Personal/Secret]]"
    monkeypatch.setattr(
        wiki,
        "complete",
        MagicMock(
            side_effect=[OSError() if bad == "error" else json.dumps(obj)]
            + (['{"supported":[]}'] if bad == "rejected" else [])
            + [json.dumps(response()), '{"supported":[1]}']
        ),
    )
    first = wiki.maintain(tmp_path, MagicMock())
    assert first["failures"] == 1
    assert not list((tmp_path / "Synthesis").glob("*.md"))
    assert wiki.maintain(tmp_path, MagicMock(), retry_delay=3600)["failures"] == 1
    assert wiki.maintain(tmp_path, MagicMock())["written"] == 1


def test_exclusions_deleted_and_cloud_only_sources(tmp_path: Path, monkeypatch) -> None:
    a, b, _page = example(tmp_path)
    put(tmp_path / "Personal/Hidden.md", "secret note [[Orchid]]")
    put(tmp_path / "Raw/Archive.md", "secret archive [[Orchid]]")
    put(tmp_path / "AGENTS.md", "secret rules [[Orchid]]")
    (tmp_path / "Alias.md").symlink_to(tmp_path / "Personal/Hidden.md")
    gen = MagicMock(side_effect=[json.dumps(response()), '{"supported":[1]}'] * 2)
    monkeypatch.setattr(wiki, "complete", gen)
    run = lambda: wiki.maintain(tmp_path, MagicMock(), ("Personal",))
    run()
    assert (
        "secret" not in str(gen.call_args_list)
        and "Hidden" not in (tmp_path / "index.md").read_text()
    )
    dest = next((tmp_path / "Synthesis").glob("*.md"))
    old = dest.read_bytes()
    monkeypatch.setattr(wiki, "is_available", lambda p: p != a)
    assert run()["unavailable"] == 1 and dest.read_bytes() == old
    monkeypatch.setattr(wiki, "is_available", lambda p: True)
    b.unlink()
    run()
    assert "March to May" not in dest.read_text() and "insufficient" in dest.read_text().lower()
    assert gen.call_count == 2


def test_preserve_unmanaged_index_and_no_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "vault"
    put(root / "index.md", "manual list")
    (root / "Raw").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(Conflict):
        wiki.archive(root, "token", "text", {}, [])
    assert not (tmp_path / "Captures").exists()
    with pytest.raises(Conflict):
        wiki.maintain(root, MagicMock())
    assert (root / "index.md").read_text() == "manual list"


def test_immutable_raw_archive(tmp_path: Path) -> None:
    blob = put(tmp_path / "scan.pdf", "document")
    root = tmp_path / "vault"
    (root / "Raw").mkdir(parents=True)
    url = "https://example.org/"
    for _ in range(2):
        wiki.archive(root, "op", url, {url: "full original text"}, [blob])
    record = next((root / "Raw").rglob("*.json"))
    assert json.loads(record.read_text())["pages"][url] == "full original text"
    assert any(p.read_bytes() == blob.read_bytes() for p in (root / "Raw").rglob("*.pdf"))
    assert not scan_vault(root).titles


def test_openai_answer_citations(tmp_path: Path) -> None:
    put(tmp_path / "AI/First.md", "The pilot begins in March.")
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply("March [[First]]")
    result = answer_from_vault("pilot", tmp_path, ai)
    assert "March [[First]]" in result.answer and len(result.sources) == 1
    assert ai.chat.completions.create.call_args.kwargs["store"] is False


async def test_save_only_selected_cited_answer(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    p = put(root / "AI/First.md", "Pilot begins in March.")
    msg = _fake_message("/save")
    msg.reply_to_message = SimpleNamespace(message_id=33)
    state._ask_threads[(999, 33)] = bot._AskThread(
        [("When?", "March [[First]]")], created_at=bot.time.time(), sources=[p]
    )
    await bot.save_answer(state, _fake_update(msg, user_id=1))
    assert not (root / "Answers").exists()
    for _ in range(2):
        await bot.save_answer(state, _fake_update(msg))
    (answer,) = list((root / "Answers").glob("*.md"))
    assert "March [[First]]" in answer.read_text() and "When?" in answer.read_text()


def test_overview_covers_unlinked_sources_without_feedback(tmp_path: Path, monkeypatch) -> None:
    a, b, entity = example(tmp_path)
    entity.write_text(entity.read_text().replace("- Date revised ([[Next]])", ""))
    put(tmp_path / "Answers/Private reply.md", "do not synthesize [[Orchid]]")
    gen = MagicMock(side_effect=[json.dumps(response()), '{"supported":[1]}'])
    monkeypatch.setattr(wiki, "complete", gen)
    for _ in range(2):
        wiki.maintain(tmp_path, MagicMock())
    overview = (tmp_path / "Synthesis/AI overview.md").read_text()
    assert "Orchid" in overview and a.stem in overview and b.stem in overview
    assert "March launch" in str(gen.call_args_list)
    assert "do not synthesize" not in str(gen.call_args_list)
    assert gen.call_count == 2


async def test_archive_actual_capture_and_exclude_controls(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    put(root / "Raw/Notes/seed.json", "{}")
    put(root / "index.md", "operations")
    put(root / "Maintenance/Health.md", "operations")
    put(root / "Synthesis/Topic synthesis.md", "derived")
    put(root / "Answers/Prior.md", "derived")
    state.refresh_vault()
    assert set(state.vault_index().titles) == {"Topic synthesis", "Prior"}
    monkeypatch.setattr(bot, "fetch_urls", lambda *_: {"https://example.org": "article text"})
    state.anthropic.messages.create.side_effect = OSError()
    await bot._process_messages(state, [_fake_message("https://example.org")])
    (record,) = (root / "Raw/Captures").glob("*.json")
    assert json.loads(record.read_text())["pages"] == {"https://example.org": "article text"}
    assert len(bot._vault_note_paths(root)) == 1


def test_backup_includes_journal_and_archive_once_daily(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    put(root / "Personal/Note.md", "original text")
    put(root / ".git/secret", "omit")
    put(root / "Raw/Notes/1.json", "archive")
    dest = wiki.backup(root, tmp_path / "state")
    with ZipFile(dest) as z:
        assert z.read("vault/Personal/Note.md") == b"original text"
        assert z.read("vault/Raw/Notes/1.json") == b"archive"
        assert all(".git" not in name for name in z.namelist())
        db = tmp_path / "copy.sqlite3"
        db.write_bytes(z.read("captures.sqlite3"))
        with sqlite3.connect(db) as conn:
            assert conn.execute("pragma integrity_check").fetchone() == ("ok",)
            assert conn.execute("select vault from identity").fetchone() == (str(root.resolve()),)
    before = dest.stat().st_mtime_ns
    assert wiki.backup(root, tmp_path / "state").stat().st_mtime_ns == before
    with pytest.raises(Conflict):
        wiki.backup(root, root / "nested")


async def test_save_rejects_unsupported_or_expired_answers(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    p = put(root / "AI/First.md", "Pilot begins in March.")
    msg = _fake_message("/save")
    msg.reply_to_message = SimpleNamespace(message_id=33)
    for text, age in [("[[Other]]", 0), ("![[First]]", 0), ("[[First]]", 4000), ("No support", 0)]:
        state._ask_threads[(999, 33)] = bot._AskThread(
            [("When?", text)], created_at=bot.time.time() - age, sources=[p]
        )
        await bot.save_answer(state, _fake_update(msg))
    assert not (root / "Answers").exists()
