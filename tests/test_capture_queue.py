import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Update

from engram import bot
from engram.config import Config
from engram.linker import Enrichment
from tests.test_pending_store import _stub_bot


def make_state(root: Path, monkeypatch) -> bot.BotState:
    monkeypatch.setattr(bot, "Anthropic", lambda **kw: MagicMock())
    cfg = Config("123:fake", "key", None, {42}, root / "vault")
    state = bot.BotState(cfg, state_dir=root / "state")
    state.refresh_vault()
    return state


def client() -> MagicMock:
    tg = _stub_bot()
    tg.send_message = AsyncMock(return_value=SimpleNamespace(message_id=100))
    tg.edit_message_text = AsyncMock()
    return tg


def update(tg: MagicMock, i: int, text: str = "hello") -> Update:
    return Update.de_json(
        {
            "update_id": i,
            "message": {
                "message_id": i,
                "text": text,
                "date": 1800000000,
                "chat": {"id": 42, "type": "private"},
                "from": {"id": 42, "first_name": "test", "is_bot": False},
            },
        },
        tg,
    )


async def drain(state: bot.BotState) -> None:
    async with asyncio.timeout(10):
        while state.journal.db.execute(
            "SELECT count(*) FROM jobs WHERE status IN ('queued','running','notify')"
        ).fetchone()[0]:
            await asyncio.sleep(0.01)


async def test_intake_replay_receipt_and_restart(tmp_path: Path, monkeypatch) -> None:
    first = make_state(tmp_path, monkeypatch)
    tg = client()
    event = update(tg, 1)
    q = bot.CaptureQueue(first)
    await q.put(event)
    await q.put(event)
    assert first.journal.db.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
    assert not list(tmp_path.rglob("*.md"))
    fresh = make_state(tmp_path, monkeypatch)
    ai = MagicMock(return_value=Enrichment("Title", "body", [], [], "AI", confidence="high"))
    monkeypatch.setattr(bot, "enrich_note", ai)
    await bot.start_workers(fresh, tg)
    try:
        await drain(fresh)
        await bot.CaptureQueue(fresh).put(event)
        await drain(fresh)
    finally:
        await bot.stop_workers(fresh)
    ai.assert_called_once()
    assert len(list((tmp_path / "vault/AI").glob("*.md"))) == 1
    tg.send_message.assert_awaited_once()
    assert "Saved" in tg.edit_message_text.call_args.kwargs["text"]
    assert fresh.journal.db.execute("SELECT source FROM operations").fetchone()[0] == "hello"


@pytest.mark.parametrize("confidence", ["low", "medium", "invalid"])
async def test_ambiguous_notes_go_to_review(tmp_path: Path, monkeypatch, confidence: str) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    monkeypatch.setattr(
        bot,
        "enrich_note",
        lambda *a, **k: Enrichment("Title", "body", [], [], "AI", confidence=confidence),
    )
    await bot.start_workers(state, tg)
    try:
        await bot.CaptureQueue(state).put(update(tg, 1))
        await drain(state)
    finally:
        await bot.stop_workers(state)
    note = next((tmp_path / "vault/Other").glob("*.md"))
    assert "review: pending" in note.read_text()


async def test_failed_notification_does_not_rewrite(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    tg.edit_message_text.side_effect = [OSError("network"), None]
    ai = MagicMock(return_value=Enrichment("Title", "body", [], [], "AI", confidence="high"))
    monkeypatch.setattr(bot, "enrich_note", ai)
    await bot.start_workers(state, tg)
    try:
        await bot.CaptureQueue(state).put(update(tg, 1))
        await drain(state)
    finally:
        await bot.stop_workers(state)
    assert ai.call_count == 1
    assert tg.edit_message_text.await_count == 2
    assert len(list(tmp_path.rglob("*.md"))) == 1


async def test_album_concurrency_order_and_reuse(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    active = peak = 0
    downloads = []

    async def download(m, folder: Path, n: int) -> Path:
        nonlocal active, peak
        downloads.append(n)
        active += 1
        peak = max(peak, active)
        await asyncio.sleep(0.002 * (7 - n))
        active -= 1
        path = folder / f"{n}.jpg"
        path.write_text(str(n))
        return path

    monkeypatch.setattr(bot, "_download_photo", download)
    monkeypatch.setattr(bot, "ocr_image", lambda p, c: p.read_text())
    photos = [(i, MagicMock()) for i in range(1, 7)]
    for _ in range(2):
        paths, text = await bot._stage_photos(state, photos, tmp_path / "stage", True)
        assert text == "\n\n".join(map(str, range(1, 7)))
        assert [int(p.read_text()) for p in paths] == list(range(1, 7))
    assert peak == 3
    assert sorted(downloads) == list(range(1, 7))


async def test_saved_controls_respect_owner_and_note_version(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    monkeypatch.setattr(
        bot,
        "enrich_note",
        lambda *a, **k: Enrichment("Title", "body", [], [], "AI", confidence="high"),
    )
    await bot.start_workers(state, tg)
    try:
        await bot.CaptureQueue(state).put(update(tg, 1))
        await drain(state)
        token = state.journal.db.execute("SELECT token FROM jobs").fetchone()[0]
        query = SimpleNamespace(
            answer=AsyncMock(), edit_message_text=AsyncMock(), edit_message_reply_markup=AsyncMock()
        )
        cb = SimpleNamespace(
            effective_chat=SimpleNamespace(id=42, type="private", send_message=AsyncMock()),
            effective_user=SimpleNamespace(id=42),
            callback_query=query,
        )
        handler = bot.make_handlers(state)[14]
        query.data = f"c|{token}|move"
        await handler(cb, None)
        query.edit_message_reply_markup.assert_awaited_once()
        query.data = f"c|{token}|mv|1"
        await handler(cb, None)
        path = state._last_capture[42]
        assert path.parent.name == "Crypto"
        assert len(list(tmp_path.rglob("*.md"))) == 1
        query.data = f"c|{token}|undo"
        state.config.allowed_user_ids.add(88)
        cb.effective_user.id = 88
        await handler(cb, None)
        assert path.exists()
        cb.effective_user.id = 42
        await handler(cb, None)
        assert not path.exists()
    finally:
        await bot.stop_workers(state)


async def test_album_recovered_before_debounce(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    monkeypatch.setattr(bot, "MEDIA_GROUP_DEBOUNCE", 0.01)
    q = bot.CaptureQueue(state)
    for i in [3, 1, 2]:
        raw = update(tg, i).to_dict()
        del raw["message"]["text"]
        raw["message"]["media_group_id"] = "abc"
        raw["message"]["photo"] = [
            {"file_id": str(i), "file_unique_id": str(i), "width": 20, "height": 20}
        ]
        await q.put(Update.de_json(raw, tg))
    fresh = make_state(tmp_path, monkeypatch)

    async def download(msg, folder: Path, n: int) -> Path:
        p = folder / f"t{n}.jpg"
        p.write_text(msg.photo[-1].file_id)
        return p

    monkeypatch.setattr(bot, "_download_photo", download)
    monkeypatch.setattr(bot, "ocr_image", lambda p, c: p.read_text())
    monkeypatch.setattr(
        bot,
        "enrich_note",
        lambda t, *a, **k: Enrichment("Album", t, [], [], "AI", confidence="high"),
    )
    await bot.start_workers(fresh, tg)
    try:
        await drain(fresh)
    finally:
        await bot.stop_workers(fresh)
    assert len(list(tmp_path.rglob("*.md"))) == 1
    assert "1\n\n2\n\n3" in next(tmp_path.rglob("*.md")).read_text()
    assert len(list(tmp_path.rglob("*.jpg"))) == 3


async def test_failed_enrichment_then_retry_in_place(tmp_path: Path, monkeypatch) -> None:
    from engram.linker import _fallback

    state = make_state(tmp_path, monkeypatch)
    tg = client()
    ai = MagicMock(
        side_effect=[
            _fallback("original"),
            Enrichment("Better", "recovered", [], [], "AI", confidence="high"),
        ]
    )
    monkeypatch.setattr(bot, "enrich_note", ai)
    await bot.start_workers(state, tg)
    try:
        await bot.CaptureQueue(state).put(update(tg, 7, "original"))
        await drain(state)
        note = next(tmp_path.rglob("*.md"))
        assert "review: pending" in note.read_text()
        keyboard = tg.edit_message_text.call_args.kwargs["reply_markup"]
        retry = next(
            btn.callback_data for btn in keyboard.inline_keyboard[0] if btn.text == "Retry"
        )
        cb = SimpleNamespace(
            effective_user=SimpleNamespace(id=42),
            effective_chat=SimpleNamespace(type="private", id=42),
            callback_query=SimpleNamespace(data=retry, answer=AsyncMock()),
        )
        await bot.make_handlers(state)[14](cb, None)
        await bot.make_handlers(state)[14](cb, None)
        await drain(state)
        assert "recovered" in note.read_text()
        assert "review: pending" not in note.read_text()
        assert list(tmp_path.rglob("*.md")) == [note]
        assert ai.call_count == 2
    finally:
        await bot.stop_workers(state)


async def test_durable_folder_picker_and_legacy_migration(tmp_path: Path, monkeypatch) -> None:
    from engram import pending_store

    state = make_state(tmp_path, monkeypatch)
    state.config.folder_first = True
    tg = client()
    monkeypatch.setattr(
        bot,
        "enrich_note",
        lambda *a, **k: Enrichment("Title", "body", [], [], "AI", confidence="high"),
    )
    pending_store.write(state._pending_path, {"old": bot._PendingCapture([update(tg, 10).message])})
    assert state.load_pending(tg) == 1
    assert state._pending["old"].owner == 42
    await bot.start_workers(state, tg)
    try:
        await bot.CaptureQueue(state).put(update(tg, 1))
        await drain(state)
        assert not list(tmp_path.rglob("*.md"))
    finally:
        await bot.stop_workers(state)
    second = make_state(tmp_path, monkeypatch)
    second.config.folder_first = True
    assert second.load_pending(tg) == 1
    await bot.start_workers(second, tg)
    try:
        token = second.journal.db.execute("SELECT token FROM jobs").fetchone()[0]
        cb = SimpleNamespace(
            effective_user=SimpleNamespace(id=42),
            effective_chat=SimpleNamespace(type="private", id=42),
            callback_query=SimpleNamespace(data=f"f|{token}|1", answer=AsyncMock()),
        )
        await bot.make_handlers(second)[4](cb, None)
        await drain(second)
        assert next(tmp_path.rglob("*.md")).parent.name == "Crypto"
    finally:
        await bot.stop_workers(second)


async def test_only_captures_enter_journal(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    queue = bot.CaptureQueue(state)
    app = bot.Application.builder().token("123:mock").update_queue(queue).build()
    assert app.updater.update_queue is queue
    for i, kind in enumerate(["command", "group", "forbidden"], 1):
        raw = update(tg, i).to_dict()
        if kind == "command":
            raw["message"]["text"] = "/refresh"
        elif kind == "group":
            raw["message"]["chat"]["type"] = "group"
        else:
            raw["message"]["from"]["id"] = 89
        event = Update.de_json(raw, tg)
        await queue.put(event)
        assert queue.get_nowait() is event
    assert state.journal.db.execute("SELECT count(*) FROM messages").fetchone()[0] == 0


async def test_durable_staged_media_after_write_fails(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    raw = update(tg, 1).to_dict()
    del raw["message"]["text"]
    raw["message"]["document"] = {
        "file_id": "pdf",
        "file_unique_id": "id",
        "mime_type": "application/pdf",
        "file_name": "test.pdf",
    }
    doc = tmp_path / "test.pdf"
    doc.write_bytes(b"%PDF-1.4")
    download = AsyncMock(return_value=(doc, "test.pdf"))
    monkeypatch.setattr(bot, "_download_document", download)
    monkeypatch.setattr(bot, "extract_pdf_text", lambda p: "text")
    monkeypatch.setattr(
        bot,
        "enrich_note",
        lambda *a, **kw: Enrichment("Paper", "body", [], [], "AI", confidence="high"),
    )
    await bot.CaptureQueue(state).put(Update.de_json(raw, tg))
    job = state.journal.claim()
    with monkeypatch.context() as mp:
        mp.setattr(bot, "build_content", MagicMock(side_effect=OSError("disk full")))
        with pytest.raises(OSError):
            await bot._run_job(state, tg, job)
    second = make_state(tmp_path, monkeypatch)
    await bot.start_workers(second, tg)
    try:
        await drain(second)
        assert download.await_count == 1
        assert len(list(tmp_path.rglob("*.md"))) == 1
        assert next((tmp_path / "vault").rglob("*.pdf")).read_bytes() == b"%PDF-1.4"
    finally:
        await bot.stop_workers(second)


async def test_redo_uses_message_identity_and_keeps_later_changes(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    event = update(tg, 7, "source text")
    ai = MagicMock(
        side_effect=[
            Enrichment("Original", "initial", [], [], "AI", confidence="high"),
            Enrichment("Revised", "better", [], [], "AI", confidence="high"),
        ]
    )
    monkeypatch.setattr(bot, "enrich_note", ai)
    await bot.start_workers(state, tg)
    try:
        await bot.CaptureQueue(state).put(event)
        await drain(state)
        original = next(tmp_path.rglob("*.md"))
        command = SimpleNamespace(
            effective_chat=SimpleNamespace(type="private", id=42, send_message=AsyncMock()),
            effective_user=event.effective_user,
            effective_message=SimpleNamespace(reply_to_message=event.message),
        )
        redo = bot.make_handlers(state)[3]
        await redo(command, None)
        assert list(tmp_path.rglob("*.md")) == [original]
        assert "better" in original.read_text()
        original.write_text("manual revision")
        await redo(command, None)
        assert original.read_text() == "manual revision"
        assert ai.call_count == 2
    finally:
        await bot.stop_workers(state)
