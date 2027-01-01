from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from engram import bookmark_alerts as alerts
from engram import bookmark_job as job
from engram import bookmarks, recovery
from engram.embeddings import SemanticIndex
from tests.test_bookmark_job import KEY, ROW, feed, setup  # noqa: F401
from tests.test_embeddings import StubEmbedder


@pytest.fixture
async def card(setup, monkeypatch):  # noqa: F811
    vault, store, review = setup
    state = store.parent / "state"
    post = ROW | {"text": "A winter garden of orchids…"}
    with feed(post) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    monkeypatch.setattr(job, "notify_index", Mock())
    assert job.drain(vault, store, Mock())["held"] == 1
    tg = Mock(
        send_message=AsyncMock(return_value=Mock(message_id=17)),
        edit_message_text=AsyncMock(),
    )
    await alerts.deliver(state, {42}, tg)
    fields = tg.send_message.await_args.kwargs
    buttons = fields["reply_markup"].inline_keyboard[0]
    assert [b.text for b in buttons] == ["Approve", "Keep private", "Dismiss"]
    assert all(
        KEY not in b.callback_data and len(b.callback_data) <= 64 for b in buttons
    )
    assert "orchids" not in fields["text"] and "OpenAI" in fields["text"]
    query = SimpleNamespace(
        message=SimpleNamespace(
            message_id=17, chat_id=42, chat=SimpleNamespace(type="private")
        ),
        from_user=SimpleNamespace(id=42),
        answer=AsyncMock(),
        data=None,
    )
    return vault, store, review, state, tg, query, buttons


@pytest.mark.parametrize(
    "action,folder", [(0, "Approved"), (1, "Kept"), (2, "Dismissed")]
)
async def test_decision_survives_restart_and_is_final(card, action, folder):
    vault, store, review, state, tg, query, buttons = card
    query.data = buttons[action].callback_data
    await alerts.choose(vault, state, {42}, query)
    query.data = buttons[(action + 1) % 3].callback_data
    await alerts.choose(vault, state, {42}, query)
    assert "already" in query.answer.await_args.args[0].lower()
    job.drain(vault, store, Mock())
    job.drain(vault, store, Mock())
    await alerts.deliver(state, {42}, tg)
    count = tg.edit_message_text.await_count
    await alerts.deliver(state, {42}, tg)
    assert count and tg.edit_message_text.await_count == count
    assert "orchids" not in tg.edit_message_text.await_args.kwargs["text"]
    note = vault / alerts.FOLDER / alerts.filename(KEY)
    assert not note.exists() and (note.parent / folder / note.name).is_file()
    idx = SemanticIndex(vault, StubEmbedder(), db_path=state / "verify.db")
    idx.refresh()
    path = vault / "Reading" / f"X bookmark {KEY}.md"
    if action == 0:
        assert "coverage: preview" in path.read_text()
        assert idx.search_passages("orchids")[0].path == path
        assert idx.nearest("retrieval errors")[0].path == path
        job.notify_index.assert_called_once_with(KEY)
        review.assert_called_once()
    else:
        assert not path.exists() and not idx.search_passages("orchids")
        review.assert_not_called()
        job.notify_index.assert_not_called()


async def test_owner_message_and_token_bound(card):
    vault, store, review, state, _, query, buttons = card
    query.data = buttons[0].callback_data
    for target, field, bad in (
        (query.from_user, "id", 77),
        (query.message, "chat_id", 77),
        (query.message.chat, "type", "group"),
        (query.message, "message_id", 18),
        (query, "data", "x|../../abc|approve"),
    ):
        good = getattr(target, field)
        setattr(target, field, bad)
        await alerts.choose(vault, state, {42}, query)
        setattr(target, field, good)
    await alerts.choose(vault, state, {42, 77}, query)
    assert not job.drain(vault, store, Mock())["new"]
    assert not list(state.rglob("*.choice"))
    review.assert_not_called()


async def test_approve_retry_preserves_note_and_skips_repeated_ai(card, monkeypatch):
    vault, store, review, state, _, query, buttons = card
    query.data = buttons[0].callback_data
    await alerts.choose(vault, state, {42}, query)
    with monkeypatch.context() as ctx:
        ctx.setattr(recovery, "save", Mock(side_effect=OSError()))
        assert job.drain(vault, store, Mock())["failed"] == 1
    assert (vault / alerts.FOLDER / alerts.filename(KEY)).exists()
    assert not job.drain(vault, store, Mock())["failed"]
    assert len(list((vault / "Reading").glob("*.md"))) == 1
    assert len(list((vault / "Raw/Recovered").glob("*.json"))) == 1
    review.assert_called_once()


async def test_old_message_gets_buttons_once(tmp_path: Path):
    out = tmp_path / alerts.OUTBOX
    out.mkdir()
    (out / Path(alerts.filename(KEY)).with_suffix(".sent")).write_bytes(b"17")
    tg = Mock(edit_message_text=AsyncMock())
    await alerts.deliver(tmp_path, {42}, tg)
    await alerts.deliver(tmp_path, {42}, tg)
    tg.edit_message_text.assert_awaited_once()
    assert tg.edit_message_text.await_args.kwargs["message_id"] == 17


async def test_changed_review_fails_closed(card):
    vault, store, review, state, _, query, buttons = card
    query.data = buttons[0].callback_data
    await alerts.choose(vault, state, {42}, query)
    path = vault / alerts.FOLDER / alerts.filename(KEY)
    path.write_text("Edited after approval")
    assert job.drain(vault, store, Mock())["failed"] == 1
    assert not list((vault / "Reading").iterdir())
    review.assert_not_called()


async def test_reissue_missing_card_without_reusing_message_id(tmp_path: Path):
    from telegram.error import BadRequest

    out = tmp_path / alerts.OUTBOX
    out.mkdir()
    sent = out / Path(alerts.filename(KEY)).with_suffix(".sent")
    sent.write_bytes(b"17")
    tg = Mock(
        edit_message_text=AsyncMock(
            side_effect=BadRequest("Message to edit not found")
        ),
        send_message=AsyncMock(return_value=Mock(message_id=23)),
    )
    await alerts.deliver(tmp_path, {42}, tg)
    assert sent.read_bytes() == b"23"
    assert tg.send_message.await_args.kwargs["protect_content"]
