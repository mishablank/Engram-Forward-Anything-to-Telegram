import logging
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from telegram import Bot
from telegram.request import HTTPXRequest

from engram import bot, linker
from tests.test_bot import (
    _fake_callback_update,
    _fake_message,
    _fake_update,
    _patch_enrich,
)
from tests.test_pending_store import _make_state, _real_message


async def test_httpx_and_exception_logging(tmp_path: Path, monkeypatch, caplog) -> None:
    marker = "123456:synthetic_token"
    path = tmp_path / "test.log"
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])
    stream = logging.StreamHandler()
    root.addHandler(stream)
    with caplog.at_level(logging.INFO):
        bot._attach_file_logging(path)
        req = HTTPXRequest(
            httpx_kwargs={
                "transport": httpx.MockTransport(
                    lambda r: httpx.Response(
                        200,
                        json={
                            "ok": True,
                            "result": {
                                "id": 123456,
                                "first_name": "Mock",
                                "is_bot": True,
                                "username": "mockbot",
                            },
                        },
                    )
                )
            }
        )
        await Bot(marker, request=req).get_me()
        await req.shutdown()
        try:
            raise ValueError(marker)
        except ValueError:
            bot.log.exception("Test failure for %s", "https://example.org/?sensitive")
        model = MagicMock()
        model.messages.create.return_value.content = [
            SimpleNamespace(type="text", text="secret-model-output")
        ]
        linker.enrich_note("test", bot.VaultIndex(), model)
        for h in root.handlers:
            h.close()
    log = path.read_text()
    assert marker not in log
    assert "sensitive" not in log
    assert "secret-model-output" not in log
    assert path.stat().st_mode & 0o077 == 0


async def test_private_chat_and_callback_owner(tmp_path: Path, monkeypatch) -> None:
    state = _make_state(tmp_path, monkeypatch)
    state.config.allowed_user_ids.add(77)
    (
        on_message,
        *_,
    ) = bot.make_handlers(state)
    update = _fake_update(_fake_message(text="test"))
    update.effective_chat.type = "group"
    await on_message(update, None)
    assert not state._pending
    update.effective_chat.type = "private"
    await on_message(update, None)
    token = next(iter(state._pending))
    _patch_enrich(monkeypatch)
    for user, chat in [(77, 999), (42, 998)]:
        cb = _fake_callback_update(f"f|{token}|0", user, chat)
        await bot.make_handlers(state)[4](cb, None)
        assert token in state._pending
    assert not list(tmp_path.rglob("*.md"))


@pytest.mark.parametrize("merged", [True, False])
async def test_undo_existing_note_after_restart(tmp_path: Path, monkeypatch, merged: bool) -> None:
    base, data = tmp_path / "vault", tmp_path / "state"
    state = _make_state(base, monkeypatch, state_dir=data)
    base.mkdir(exist_ok=True)
    path = base / "original.md"
    before = b"---\nurls:\n  - https://example.org/test\n---\n# My original\r\nold\n"
    path.write_bytes(before)
    state.refresh_vault()
    _patch_enrich(monkeypatch)
    monkeypatch.setattr(
        "engram.note_writer.merge_note", lambda *a, **k: before.decode() + "new" if merged else ""
    )
    token = await bot._ask_folder(
        state, AsyncMock(), [_real_message("https://example.org/test")], owner=42, chat_id=999
    )
    await bot.make_handlers(state)[4](_fake_callback_update(f"f|{token}|0"), None)
    assert path.read_bytes() != before
    fresh = _make_state(base, monkeypatch, state_dir=data)
    await bot.make_handlers(fresh)[7](_fake_update(_fake_message("/undo")), None)
    assert path.read_bytes() == before


async def test_failed_save_keeps_pending_and_file(tmp_path: Path, monkeypatch) -> None:
    state = _make_state(tmp_path / "vault", monkeypatch, state_dir=tmp_path / "state")
    pdf = tmp_path / "fake.pdf"
    pdf.write_bytes(b"abc")
    token = await bot._ask_folder(
        state, AsyncMock(), [], extra_text="document", pending_files=[pdf], owner=42, chat_id=999
    )
    _patch_enrich(monkeypatch)
    monkeypatch.setattr(bot, "build_content", MagicMock(side_effect=OSError("secret-data")))
    cb = _fake_callback_update(f"f|{token}|0")
    await bot.make_handlers(state)[4](cb, None)
    assert token in state._pending
    assert state._pending[token].pending_files[0].read_bytes() == b"abc"
    assert "secret-data" not in str(cb.callback_query.edit_message_text.call_args)
    fresh = _make_state(tmp_path / "vault", monkeypatch, state_dir=tmp_path / "state")
    fresh.load_pending(MagicMock())
    assert fresh._pending[token].pending_files[0].read_bytes() == b"abc"


async def test_undo_preserves_later_manual_changes(tmp_path: Path, monkeypatch) -> None:
    state = _make_state(tmp_path, monkeypatch)
    _patch_enrich(monkeypatch)
    handlers = bot.make_handlers(state)
    await handlers[0](_fake_update(_fake_message("original")), None)
    token = next(iter(state._pending))
    await handlers[4](_fake_callback_update(f"f|{token}|0"), None)
    path = state._last_capture[999]
    path.write_text("later manual changes")
    await handlers[7](_fake_update(_fake_message("/undo")), None)
    assert path.read_text() == "later manual changes"


@pytest.mark.parametrize("after_replace", [False, True])
async def test_resume_interrupted_publication(
    tmp_path: Path, monkeypatch, after_replace: bool
) -> None:
    from engram import journal

    base = tmp_path / "vault"
    data = tmp_path / "state"
    state = _make_state(base, monkeypatch, state_dir=data)
    _patch_enrich(monkeypatch)
    path = base / "AI" / "old.md"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"original")
    original_write = journal.atomic_write

    def interrupt(*args) -> None:
        if after_replace:
            original_write(*args)
        raise OSError("interrupted")

    with monkeypatch.context() as mp:
        mp.setattr(journal, "atomic_write", interrupt)
        with pytest.raises(OSError):
            await bot._process_messages(
                state, [], extra_text="revision", replace_path=path, token="test", chat_id=999
            )
    if not after_replace:
        assert path.read_bytes() == b"original"
    fresh = _make_state(base, monkeypatch, state_dir=data)
    monkeypatch.setattr(
        bot, "enrich_note", MagicMock(side_effect=AssertionError("Repeated enrichment"))
    )
    await bot._process_messages(fresh, [], token="test", chat_id=999)
    assert b"auto summary" in path.read_bytes()
    assert len(list(base.rglob("*.md"))) == 1
    assert fresh.journal.undo(999) == path
    assert path.read_bytes() == b"original"


async def test_concurrent_edit_during_merge_goes_to_review(tmp_path: Path, monkeypatch) -> None:
    state = _make_state(tmp_path, monkeypatch)
    _patch_enrich(monkeypatch)
    path = tmp_path / "original.md"
    path.write_text("> Source: https://example.org/a\n")
    state.refresh_vault()

    def edit(*args, **kwargs) -> str:
        path.write_text("manual changes")
        return "rewrite"

    monkeypatch.setattr("engram.note_writer.merge_note", edit)
    saved, _ = await bot._process_messages(
        state, [_fake_message("https://example.org/a")], forced_folder="AI"
    )
    assert path.read_text() == "manual changes"
    assert saved != path
    assert "review: pending" in saved.read_text()


async def test_failed_replacement_and_manual_edits_are_preserved(
    tmp_path: Path, monkeypatch
) -> None:
    state = _make_state(tmp_path, monkeypatch)
    path = tmp_path / "manual.md"
    path.write_text("manual changes")
    monkeypatch.setattr(bot, "enrich_note", lambda *a, **kw: linker._fallback("bad"))
    with pytest.raises(RuntimeError):
        await bot._process_messages(state, [], extra_text="bad", replace_path=path)
    assert path.read_text() == "manual changes"


async def test_private_folder_never_calls_providers(tmp_path: Path, monkeypatch) -> None:
    state = _make_state(tmp_path, monkeypatch)
    state.config.private_folders = ("Personal",)
    state.ignore_dirs = ("attachments", "Personal")
    calls = MagicMock(side_effect=AssertionError)
    for name in ["fetch_urls", "find_semantic_duplicate", "enrich_note", "ocr_image"]:
        monkeypatch.setattr(bot, name, calls)
    path, _ = await bot._process_messages(
        state, [_fake_message("https://example.org/secret")], forced_folder="Personal"
    )
    assert "example.org/secret" in path.read_text()
    assert not state.vault_index().titles
    calls.assert_not_called()


def test_journal_rejects_shared_vault_and_restricted_file_paths(tmp_path: Path) -> None:
    from engram.journal import Conflict, Journal

    base = tmp_path / "vault"
    with pytest.raises(ValueError):
        Journal(base / "state", base, "123")
    journal = Journal(tmp_path / "state", base, "123")
    with pytest.raises(Conflict):
        journal.save("key", 1, tmp_path / "other.md", None, b"", "")
    assert (tmp_path / "state/captures.sqlite3").stat().st_mode & 0o077 == 0
    assert (tmp_path / "state").stat().st_mode & 0o077 == 0


def test_move_keeps_shared_attachment(tmp_path: Path) -> None:
    from engram.inbox import move_note

    src = tmp_path / "AI"
    (src / "attachments").mkdir(parents=True)
    image = src / "attachments" / "pic.jpg"
    image.write_bytes(b"original")
    note = src / "doc.md"
    note.write_text("![[attachments/pic.jpg]]")
    moved = move_note(note, tmp_path / "Other")
    assert (moved.parent / "attachments" / image.name).read_bytes() == image.read_bytes()


async def test_rebuild_aborts_without_verified_snapshot(tmp_path: Path, monkeypatch) -> None:
    state = _make_state(tmp_path, monkeypatch)
    state.config.base_dir.mkdir(exist_ok=True)
    monkeypatch.setattr(bot.gitsafe, "snapshot", lambda *a: False)
    rebuild = MagicMock()
    monkeypatch.setattr(bot, "rebuild_entity_pages", rebuild)
    await bot.make_handlers(state)[13](_fake_update(_fake_message("/rebuild")), None)
    rebuild.assert_not_called()


def test_malformed_route_never_becomes_high_confidence() -> None:
    for raw in [
        '{"title":"t","summary":"- **Fact** · Source · s","folder":"AI"}',
        '{"title":"t","summary":"- **Fact** · Source · s","folder":"Unknown","confidence":"high"}',
    ]:
        result = linker._parse_response(raw, set(), ("AI",))
        assert result.confidence == "low"
    assert linker._fallback("input").confidence == "low"
