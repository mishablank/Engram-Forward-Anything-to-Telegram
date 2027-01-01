import asyncio
import json
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Update
from telegram.error import RetryAfter, TimedOut

from engram import bot
from engram.config import Config
from engram.linker import Enrichment
from tests.test_pending_store import _stub_bot


def model_reply(text: str) -> SimpleNamespace:
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


async def test_short_text_keeps_facts_and_overlaps_search(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    state.config.base_dir.mkdir(exist_ok=True)
    (state.config.base_dir / "Distance Log.md").write_text("Run log")
    state.refresh_vault()
    source = "В субботу планирую пробежать 5 км по набережной."
    rendezvous = threading.Barrier(2, timeout=2)
    state._semantic_index.embedder = MagicMock()

    def metadata(**kwargs) -> SimpleNamespace:
        rendezvous.wait()
        return model_reply(
            '{"folder":"Health","confidence":"high","title":"План пробежки на 5 км в субботу",'
            '"kind":"Proposal","tags":"бег план","related":[1]}'
        )

    def search(index, model, title, body) -> None:
        rendezvous.wait()
        assert body == source

    lookup = MagicMock(side_effect=search)
    monkeypatch.setattr(bot, "find_semantic_duplicate", lookup)
    state.anthropic.messages.create.side_effect = metadata
    path, _ = await bot._process_messages(state, [update(client(), 1, source).message])
    saved = path.read_text()
    assert path.parent.name == "Health"
    assert f"- **Proposal** · Captured text · {source}" in saved and "[[Distance Log]]" in saved
    assert "#бег #план" in saved and "review: pending" not in saved
    lookup.assert_called_once()
    assert lookup.call_args.args[-1] == source
    state.anthropic.messages.create.assert_called_once()
    request = state.anthropic.messages.create.call_args.kwargs
    assert request["model"] == "claude-sonnet-4-6"
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert request["max_tokens"] <= 256 and "Distance Log" in str(request)


async def test_brief_prompt_filters_irrelevant_tags_and_capture_times(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    title = "2026-12-20 10-30 Field notebook"
    state.config.base_dir.mkdir(exist_ok=True)
    (state.config.base_dir / f"{title}.md").write_text("Notebook")
    state.refresh_vault()
    state._vault_index.tags = ["notebook", "gear-count", "library", "field-notebook"]
    state.anthropic.messages.create.return_value = model_reply(
        '{"folder":"Other","confidence":"low","title":"Field notebook has 96 blank pages",'
        '"kind":"Fact","tags":"field-notebook stationery","related":[1]}'
    )
    msg = update(client(), 1, "The field notebook has 96 pages.").message
    path, _ = await bot._process_messages(state, [msg])
    prompt = state.anthropic.messages.create.call_args.kwargs["system"]
    assert "field-notebook" in prompt and "Field notebook" in prompt
    assert "gear-count" not in prompt and "library" not in prompt
    assert "2026-12-20" not in prompt and f"[[{title}]]" in path.read_text()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"related": [999]},
        {"related": [True]},
        {"tags": "tag\n#injected"},
        {"tags": ""},
        {"folder": "No folder"},
        {"title": ""},
        {"tags": []},
        {"confidence": "certain"},
    ],
)
async def test_invalid_metadata_uses_full_enrichment(
    tmp_path: Path, monkeypatch, bad: dict | None
) -> None:
    state = make_state(tmp_path, monkeypatch)
    fields = {
        "folder": "AI",
        "confidence": "high",
        "kind": "Fact",
        "title": "Valid title",
        "tags": "tag",
        "related": [],
    }
    state.anthropic.messages.create.side_effect = [
        model_reply("invalid" if bad is None else json.dumps(fields | bad)),
        model_reply(
            '{"title":"Safe result","folder":"AI","confidence":"high",'
            '"summary":"- **Fact** · Source · Full summary","tags":["test"]}'
        ),
    ]
    msg = update(client(), 2, "The model scored 94 percent.").message
    path, _ = await bot._process_messages(state, [msg])
    assert "Full summary" in path.read_text()
    assert path.parent.name == "AI"
    assert state.anthropic.messages.create.call_count == 2


async def test_brief_review_on_ambiguous_input_and_lookup_outage(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    monkeypatch.setattr(bot, "find_semantic_duplicate", MagicMock(side_effect=OSError))
    state.anthropic.messages.create.return_value = model_reply(
        '{"folder":"Reading","confidence":"low","title":"An evening note on chapter four",'
        '"kind":"Proposal","tags":"books reading","related":[]}'
    )
    msg = update(client(), 3, "Maybe chapter 4 tonight.").message
    path, _ = await bot._process_messages(state, [msg])
    assert "review: pending" in path.read_text() and path.parent.name == "Other"
    assert "Maybe chapter 4 tonight." in path.read_text()
    assert "#books #reading" in path.read_text()
    assert not state.journal.db.execute("SELECT fallback FROM operations").fetchone()[0]


@pytest.mark.parametrize(
    "source",
    [
        "https://example.org/a",
        "www.example.org",
        "long " * 80,
        "First line\nSecond line",
        "![[embed]]",
        "A. B. C. D. E.",
    ],
)
async def test_rich_sources_keep_full_enrichment(
    tmp_path: Path, monkeypatch, source: str
) -> None:
    state = make_state(tmp_path, monkeypatch)
    monkeypatch.setattr(bot, "fetch_urls", lambda urls: {})
    state.anthropic.messages.create.return_value = model_reply(
        '{"title":"Full result","summary":"- **Fact** · Source · Full summary","folder":"AI","confidence":"high"}'
    )
    await bot._process_messages(state, [update(client(), 1, source).message])
    state.anthropic.messages.create.assert_called_once()
    assert state.anthropic.messages.create.call_args.kwargs["max_tokens"] == 4000


async def test_multiple_urls_overlap_with_order_and_limit(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    urls = [f"https://example.org/{i}" for i in range(6)]
    rendezvous = threading.Barrier(3, timeout=2)

    def fetch(batch: list[str]) -> dict[str, str]:
        assert len(batch) == 1
        if batch[0] in urls[:3]:
            rendezvous.wait()
        return {batch[0]: "page"}

    monkeypatch.setattr(bot, "fetch_urls", fetch)
    ai = MagicMock(return_value=Enrichment("Article", "summary", [], []))
    monkeypatch.setattr(bot, "enrich_note", ai)
    await bot._process_messages(state, [update(client(), 1, " ".join(urls)).message])
    assert list(ai.call_args.args[3]) == urls[:5]


async def test_private_short_note_never_starts_lookup(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    state.ignore_dirs = ("Personal",)
    lookup = MagicMock()
    monkeypatch.setattr(bot, "find_semantic_duplicate", lookup)
    msg = update(client(), 1, "Dinner at 7 tonight.").message
    path, _ = await bot._process_messages(state, [msg], forced_folder="Personal")
    assert msg.text in path.read_text()
    lookup.assert_not_called()
    state.anthropic.messages.create.assert_not_called()


async def test_brief_match_suggests_without_overwriting(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    previous = state.config.base_dir / "AI" / "Earlier.md"
    previous.parent.mkdir(parents=True)
    previous.write_text("Original")
    monkeypatch.setattr(bot, "find_semantic_duplicate", lambda *args: previous)
    state.anthropic.messages.create.return_value = model_reply(
        '{"folder":"AI","confidence":"high","title":"The new score for the model",'
        '"kind":"Fact","tags":"model","related":[]}'
    )
    msg = update(client(), 1, "The benchmark score was 79.").message
    path, _ = await bot._process_messages(state, [msg])
    assert previous.read_text() == "Original"
    assert "review: pending" in path.read_text() and "[[Earlier]]" in path.read_text()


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


@pytest.mark.parametrize("exhaust_retries", [False, True])
async def test_polling_retries_startup_without_dropping_updates(
    tmp_path: Path, monkeypatch, exhaust_retries: bool
) -> None:
    state = make_state(tmp_path, monkeypatch)
    monkeypatch.setattr(bot, "load_config", lambda: state.config)
    monkeypatch.setattr(bot, "_attach_file_logging", lambda path: None)
    monkeypatch.setenv("ENGRAM_STATE_DIR", str(tmp_path / "service"))
    requests = []
    transports = set()
    polling = {}
    run = bot.Application.run_polling
    stop = None

    def poll(app, **kwargs) -> None:
        nonlocal stop
        stop = app.stop_running
        polling.update(kwargs)
        loop = asyncio.get_event_loop()
        loop.call_later(3, app.stop_running)
        run(app, stop_signals=None, **kwargs)

    async def respond(
        self, url, method, request_data=None, **kwargs
    ) -> tuple[int, bytes]:
        endpoint = url.rsplit("/", 1)[-1]
        transports.add(self)
        requests.append(endpoint)
        if exhaust_retries and endpoint == "deleteWebhook":
            raise TimedOut
        if endpoint in ("getMe", "deleteWebhook") and requests.count(endpoint) == 1:
            raise TimedOut
        if endpoint == "getMe":
            result = {
                "id": 123,
                "first_name": "Test",
                "is_bot": True,
                "username": "testbot",
            }
        elif endpoint == "deleteWebhook":
            result = True
        elif endpoint == "getWebhookInfo":
            assert "getUpdates" in requests
            asyncio.get_running_loop().call_soon(stop)
            raise TimedOut
        else:
            assert endpoint == "getUpdates"
            if request_data.parameters.get("timeout"):
                await asyncio.sleep(1)
            result = []
        return 200, json.dumps({"ok": True, "result": result}).encode()

    def start() -> None:
        asyncio.set_event_loop(asyncio.new_event_loop())
        try:
            bot.main()
        finally:
            asyncio.set_event_loop(None)

    monkeypatch.setattr(bot.Application, "run_polling", poll)
    monkeypatch.setattr(bot.HTTPXRequest, "do_request", respond)
    shutdown = AsyncMock(wraps=bot.stop_workers)
    monkeypatch.setattr(bot, "stop_workers", shutdown)
    if exhaust_retries:
        with pytest.raises(TimedOut):
            await asyncio.to_thread(start)
        assert requests.count("deleteWebhook") == 1 + polling["bootstrap_retries"]
        assert "getUpdates" not in requests and "getWebhookInfo" not in requests
        shutdown.assert_awaited_once()
        assert not shutdown.call_args.args[0].workers
        return
    await asyncio.to_thread(start)
    assert requests[:5] == [
        "getMe",
        "getMe",
        "deleteWebhook",
        "deleteWebhook",
        "getUpdates",
    ]
    assert 0 < polling["bootstrap_retries"] <= 5
    assert polling["drop_pending_updates"] is False
    assert polling["timeout"] > 10
    assert len(transports) == 1
    assert requests.count("getWebhookInfo") == 1


async def test_warm_delivery_reads_backlog_without_consuming_it() -> None:
    tg = client()
    tg.get_webhook_info = AsyncMock(return_value=SimpleNamespace(pending_update_count=2))
    tg.get_updates = AsyncMock()
    await bot._warm_delivery(SimpleNamespace(bot=tg, running=True))
    tg.get_webhook_info.assert_awaited_once_with(read_timeout=3)
    tg.get_updates.assert_not_called()
    tg.send_message.assert_not_called()


async def test_startup_warmup_only_reads_model_metadata_and_tolerates_failure() -> None:
    client = MagicMock()
    metadata = client.with_options.return_value.models.retrieve
    metadata.side_effect = TimeoutError()
    await bot._warm_enrichment(client)
    client.with_options.assert_called_once_with(max_retries=0)
    metadata.assert_called_once_with(bot.SUMMARY_MODEL, timeout=3)
    client.messages.create.assert_not_called()


async def test_receipt_blocks_only_its_own_edit(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    for i in (1, 2):
        await bot.CaptureQueue(state).put(update(tg, i))
    first, other = [
        r[0]
        for r in state.journal.db.execute(
            "SELECT token FROM messages ORDER BY message_id"
        )
    ]
    with state.journal.db as db:
        db.execute("UPDATE jobs SET receipt=222 WHERE token=?", (other,))
    entered = asyncio.Event()
    release = asyncio.Event()

    async def delayed_receipt(**kwargs) -> SimpleNamespace:
        entered.set()
        await release.wait()
        return SimpleNamespace(message_id=111)

    tg.send_message.side_effect = delayed_receipt
    receipt = asyncio.create_task(bot._receipt(state, tg, first))
    await asyncio.wait_for(entered.wait(), 1)
    edit = asyncio.create_task(bot._progress(state, tg, first, "saved one"))
    try:
        await asyncio.wait_for(bot._progress(state, tg, other, "saved two"), 0.5)
        assert not edit.done()
        assert tg.edit_message_text.call_args.kwargs["message_id"] == 222
    finally:
        release.set()
        await asyncio.gather(receipt, edit)
    assert tg.edit_message_text.call_args.kwargs["message_id"] == 111
    tg.send_message.assert_awaited_once()


async def test_rate_limited_final_edit_respects_retry_after(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("PTB_TIMEDELTA", "1")
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    tg.edit_message_text.side_effect = RetryAfter(7)
    monkeypatch.setattr(
        bot, "enrich_note", lambda *a, **kw: Enrichment("Note", "body", [], [])
    )
    await bot.CaptureQueue(state).put(update(tg, 1))
    start = bot.time.time()
    await bot.start_workers(state, tg)
    try:
        async with asyncio.timeout(2):
            while not (
                job := state.journal.db.execute(
                    "SELECT * FROM jobs WHERE attempts>0"
                ).fetchone()
            ):
                await asyncio.sleep(0.01)
        assert job["status"] == "notify"
        assert job["due"] >= start + 7
        assert len(list(tmp_path.rglob("*.md"))) == 1
    finally:
        await bot.stop_workers(state)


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


@pytest.mark.parametrize("suffix", [".pdf", ".docx", ".mp3", ".ogg", ".txt", ".jpg"])
async def test_short_media_keeps_transcript_and_runs_search_in_parallel(
    tmp_path: Path, monkeypatch, suffix: str
) -> None:
    state = make_state(tmp_path, monkeypatch)
    text = "The train leaves platform 12 at 18:40."
    fence = threading.Barrier(2, timeout=2)
    original = tmp_path / f"input{suffix}"
    original.write_bytes(b"original source")
    photos = suffix == ".jpg"

    def lookup(index, model, title, body):
        assert body == text
        fence.wait()

    def metadata(**kwargs):
        assert kwargs["model"] == "claude-sonnet-4-6"
        assert kwargs["max_tokens"] == 256
        fence.wait()
        return model_reply(
            '{"folder":"Personal","confidence":"high","title":"Train departure at 18:40",'
            '"kind":"Fact","tags":"train travel","related":[]}'
        )

    state.anthropic.messages.create.side_effect = metadata
    monkeypatch.setattr(bot, "find_semantic_duplicate", lookup)
    monkeypatch.setattr(bot, "_download_photo", AsyncMock(return_value=original))
    monkeypatch.setattr(bot, "ocr_image", lambda *_: text)
    messages = [SimpleNamespace(photo=True, text=None, caption=None)] if photos else []
    path, _ = await bot._process_messages(
        state,
        messages,
        token="short",
        extra_text="" if photos else text,
        pending_files=[] if photos or suffix == ".txt" else [original],
        forward_info={"from": "test"},
    )
    saved = path.read_text()
    assert f"- **Fact** · Captured text · {text}" in saved and "#train #travel" in saved
    assert state.journal.operation("short")["source"] == text
    if photos:
        assert "source-type: image" in saved
    if suffix != ".txt":
        assert next((path.parent / "attachments").iterdir()).read_bytes() == b"original source"


@pytest.mark.parametrize("raw", ["Visit https://example.org", "# Heading", "Long " * 90, "a\tb"])
async def test_complex_media_still_uses_full_prompt(tmp_path: Path, monkeypatch, raw: str) -> None:
    state = make_state(tmp_path, monkeypatch)
    state.anthropic.messages.create.return_value = model_reply(
        '{"title":"Report","summary":"- **Fact** · Source · details","folder":"AI","confidence":"high"}'
    )
    await bot._process_messages(state, [], extra_text=raw)
    state.anthropic.messages.create.assert_called_once()
    assert state.anthropic.messages.create.call_args.kwargs["max_tokens"] == 4000


async def test_captioned_photo_overlaps_download_with_url_enrichment(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    url = "https://example.org/read"
    ready = threading.Event()
    photo = tmp_path / "photo.jpg"
    photo.write_bytes(b"photo")
    message = SimpleNamespace(photo=True, caption=url, text=None)

    async def download(*args) -> Path:
        assert await asyncio.to_thread(ready.wait, 2)
        return photo

    def enrich(raw, index, model, fetched, *args, **kwargs):
        assert fetched == {url: "page text"}
        ready.set()
        return Enrichment("Article", "summary", [], ["article"])

    monkeypatch.setattr(bot, "_download_photo", download)
    monkeypatch.setattr(bot, "fetch_urls", lambda urls: {url: "page text"})
    monkeypatch.setattr(bot, "enrich_note", enrich)
    path, _ = await bot._process_messages(state, [message], forward_info={"from": "test"})
    assert "![[attachments/" in path.read_text() and url in path.read_text()


@pytest.mark.parametrize("folder_first", [True, False])
async def test_album_wait_skips_ocr_when_private_or_captioned(
    tmp_path: Path, monkeypatch, folder_first: bool
) -> None:
    state = make_state(tmp_path, monkeypatch)
    state.config.folder_first = folder_first
    ocr = MagicMock()
    monkeypatch.setattr(bot, "ocr_image", ocr)
    for i in (1, 2):
        caption = "Caption" if i == 2 and not folder_first else ""
        token = state.journal.enqueue(i, 42, 42, i, json.dumps({"caption": caption}), "album", 2)
    await bot._prefetch_album_text(state, tmp_path / token / "incoming-1.jpg")
    ocr.assert_not_called()


@pytest.mark.parametrize("late", ["", "photo", "caption"])
async def test_prefetch_during_album_wait_keeps_order_and_avoids_redownload(
    tmp_path: Path, monkeypatch, late: str
) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    calls = []
    ready = asyncio.Event()
    reads = []
    summaries = []

    async def download(message, directory: Path, n: int) -> Path:
        calls.append(message.message_id)
        file = directory / f"{n}.jpg"
        file.write_text(str(message.message_id))
        return file

    def ocr(path: Path, client) -> str:
        reads.append(path.read_text())
        return path.read_text()

    loop = asyncio.get_running_loop()

    def enrich(text: str, *args, **kwargs) -> Enrichment:
        summaries.append(text)
        loop.call_soon_threadsafe(ready.set)
        return Enrichment("Album", text, [], [])

    monkeypatch.setattr(bot, "_download_photo", download)
    monkeypatch.setattr(bot, "ocr_image", ocr)
    monkeypatch.setattr(bot, "enrich_note", enrich)
    monkeypatch.setattr(bot, "MEDIA_GROUP_DEBOUNCE", 15)
    await bot.start_workers(state, tg)
    try:
        for i in ((2, 1, 3) if late else (2, 1)):
            if i == 3:
                await asyncio.wait_for(ready.wait(), 2)
            raw = update(tg, i).to_dict()
            del raw["message"]["text"]
            raw["message"]["media_group_id"] = "album"
            if i == 3 and late == "caption":
                raw["message"]["caption"] = "Late caption"
            raw["message"]["photo"] = [
                {"file_id": str(i), "file_unique_id": str(i), "width": 20, "height": 20}
            ]
            await bot.CaptureQueue(state).put(Update.de_json(raw, tg))
        await asyncio.wait_for(ready.wait(), 2)
        assert summaries[0] == "1\n\n2"
        assert not list(tmp_path.rglob("*.md"))
        with state.journal.db as db:
            db.execute("UPDATE jobs SET due=0 WHERE album='album'")
        state.ready.set()
        await drain(state)
        assert sorted(calls) == ([1, 2, 3] if late else [1, 2])
        expected = {"": "1\n\n2", "photo": "1\n\n2\n\n3", "caption": "Late caption"}[late]
        assert sorted(reads) == (["1", "2", "3"] if late == "photo" else ["1", "2"])
        assert summaries[-1] == expected
        assert len(summaries) == (2 if late else 1)
        content = next(tmp_path.rglob("*.md")).read_text()
        assert expected in content and content.count("![[attachments/") == len(calls)
        assert not state.album_notes
    finally:
        await bot.stop_workers(state)


@pytest.mark.parametrize("problem", ["", "repeat", "incomplete", "error"])
def test_long_article_parallel_enrichment_is_grounded_or_reverts(problem: str) -> None:
    from engram.linker import enrich_note
    from engram.vault import VaultIndex

    url = "https://example.org/report"
    page = "Evidence supporting the published findings. " * 200
    client = MagicMock()
    fence = threading.Barrier(3, timeout=2)
    full = model_reply('{"title":"Full","summary":"- **Fact** · Source · Original summary","folder":"AI"}')
    sections = [
        ["Headline finding", "Research scope"],
        ["Trial design", "Sampling method", "Intervention", "Measured effect"],
        ["Sample limitations", "Funding", "Follow up", "Open questions"],
    ]

    def respond(**kwargs):
        assert kwargs["model"] == "claude-sonnet-4-6"
        content = kwargs["messages"][0]["content"]
        if isinstance(content, str):
            return full
        assert page in content[0]["text"] and url in content[0]["text"]
        fence.wait()
        role = content[-1]["text"]
        i = next(j for j in range(3) if f"Part {j + 1}/3" in role)
        bullets = [f"- **Fact** · Paper · {line}." for line in sections[i]]
        if i == 0:
            return model_reply(
                json.dumps(
                    {
                        "title": "Trial",
                        "summary": "\n".join(bullets),
                        "source_type": "paper",
                        "tags": ["study"],
                        "folder": "AI",
                        "confidence": "high",
                        "related": ["1", "999"],
                    }
                )
            )
        if i == 2 and problem:
            if problem == "error":
                raise TimeoutError()
            if problem == "repeat":
                bullets[1] = "- **Fact** · Paper · HEADLINE finding!"
            else:
                bullets.pop()
        return model_reply("\n".join(bullets))

    client.messages.create.side_effect = respond
    result = enrich_note(url, VaultIndex(titles=["Real"]), client, {url: page})
    if problem:
        assert result.title == "Full"
        assert client.messages.create.call_count == 4
    else:
        assert result.summary.splitlines() == [f"- **Fact** · Paper · {line}." for part in sections for line in part]
        assert result.related == ["Real"] and result.tags == ["study"]
        assert result.source_type == "paper" and result.confidence == "high"
        assert client.messages.create.call_count == 3


async def test_album_prefetch_failure_retries_at_capture(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    message = SimpleNamespace(message_id=7, media_group_id="group")
    staging = tmp_path / "photos"
    photo = tmp_path / "original.jpg"
    photo.write_bytes(b"complete")
    download = AsyncMock(side_effect=[TimedOut(), photo])
    monkeypatch.setattr(bot, "_download_photo", download)
    bot._prefetch_album_photo(state, message, staging)
    paths, _ = await bot._stage_photos(state, [(1, message)], staging, False)
    assert len(paths) == 1 and paths[0].read_bytes() == b"complete"
    assert download.await_count == 2 and not state.album_downloads


async def test_album_prefetch_shutdown_does_not_publish_partial_files(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    started = asyncio.Event()

    async def block(message, directory: Path, n: int) -> Path:
        (directory / f"download-{n}.jpg").write_bytes(b"partial")
        started.set()
        await asyncio.Event().wait()
        raise AssertionError

    monkeypatch.setattr(bot, "_download_photo", block)
    staging = tmp_path / "photos"
    msg = SimpleNamespace(message_id=1, media_group_id="group")
    bot._prefetch_album_photo(state, msg, staging)
    await asyncio.wait_for(started.wait(), 1)
    await bot.stop_workers(state)
    assert not state.album_downloads
    assert not list(staging.glob("incoming-*"))
    assert not list(staging.glob("photo-*"))


@pytest.mark.parametrize("case", ["short", "redo", "mixed", "multiple"])
def test_article_fanout_only_for_single_long_url(case: str) -> None:
    from engram.linker import enrich_note
    from engram.vault import VaultIndex

    url = "https://example.org/report"
    fetched = {url: "facts " * (20 if case == "short" else 1200)}
    if case == "multiple":
        fetched["https://example.org/more"] = "other page"
    client = MagicMock()
    client.messages.create.return_value = model_reply(
        '{"title":"Report","summary":"- **Fact** · Source · details","folder":"AI","confidence":"high"}'
    )
    raw = f"My notes on {url}" if case == "mixed" else url
    enrich_note(raw, VaultIndex(), client, fetched, redo=case == "redo")
    client.messages.create.assert_called_once()
    req = client.messages.create.call_args.kwargs
    assert req["max_tokens"] == 4000 and "Up to 10 distinct points" in req["system"][0]["text"]
    assert raw in req["messages"][0]["content"]


@pytest.mark.parametrize(
    ("raw", "title", "ok"),
    [
        (
            "I walked four miles before breakfast.",
            "Walked Four Miles Before Breakfast Today",
            False,
        ),
        ("I walked four miles today.", "Walked Four Miles Today", True),
        ("Пробежал пять километров.", "Пробежал пять километров сегодня", False),
    ],
)
async def test_short_media_titles_only_use_grounded_relative_dates(
    tmp_path: Path, monkeypatch, raw: str, title: str, ok: bool
) -> None:
    state = make_state(tmp_path, monkeypatch)
    state.anthropic.messages.create.return_value = model_reply(
        json.dumps(
            {
                "folder": "Health",
                "title": title,
                "confidence": "high",
                "related": [],
                "kind": "Fact",
                "tags": "walking",
            }
        )
    )
    path, _ = await bot._process_messages(state, [], extra_text=raw)
    assert (title in path.stem) is ok
    assert raw in path.read_text() and "#walking" in path.read_text()
    state.anthropic.messages.create.assert_called_once()


async def test_short_media_keeps_original_when_metadata_validation_fails(
    tmp_path: Path, monkeypatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    raw = "The ferry leaves the north pier at noon on Friday."
    state.anthropic.messages.create.side_effect = [
        model_reply("invalid"),
        model_reply(
            '{"title":"Friday ferry","folder":"Personal","tags":["ferry"],'
            '"confidence":"high","summary":"- **Fact** · Source · A ferry trip.\\n- **Fact** · Source · No other context was given."}'
        ),
    ]
    path, _ = await bot._process_messages(state, [], extra_text=raw)
    saved = path.read_text()
    assert raw in saved and "No other context" not in saved
    assert "#ferry" in saved and "Friday ferry" in saved


@pytest.mark.parametrize("readable", [0, 1, 2])
async def test_report_photos_without_ocr_text_and_keep_all_files(
    tmp_path: Path, monkeypatch, readable: int
) -> None:
    state = make_state(tmp_path, monkeypatch)
    tg = client()
    monkeypatch.setattr(bot, "MEDIA_GROUP_DEBOUNCE", 0)

    async def download(message, directory: Path, n: int) -> Path:
        path = directory / f"test-{n}.jpg"
        path.write_text(str(n))
        return path

    monkeypatch.setattr(bot, "_download_photo", download)
    monkeypatch.setattr(
        bot, "ocr_image", lambda p, c: "text" if int(p.read_text()) <= readable else None
    )
    monkeypatch.setattr(
        bot,
        "enrich_note",
        lambda t, *a, **k: Enrichment("Title", t, [], [], "AI", confidence="high"),
    )
    for i in (1, 2):
        raw = update(tg, i).to_dict()
        del raw["message"]["text"]
        raw["message"]["media_group_id"] = "screenshots"
        raw["message"]["photo"] = [
            {"file_id": str(i), "file_unique_id": str(i), "width": 20, "height": 20}
        ]
        await bot.CaptureQueue(state).put(Update.de_json(raw, tg))
    await bot._run_job(state, tg, state.journal.claim())
    await bot._run_job(state, tg, state.journal.claim())
    result = tg.send_message.call_args.kwargs["text"]
    assert ("without OCR text" in result) is (readable < 2)
    note = next((tmp_path / "vault").rglob("*.md"))
    assert note.relative_to(tmp_path / "vault").as_posix() in result
    content = note.read_text()
    assert ("review: pending" in content) is (readable < 2)
    assert content.count("![[attachments/") == 2
    assert len(list((tmp_path / "vault").rglob("*.jpg"))) == 2


def test_reader_reuses_connections_without_reusing_content_or_cookies(monkeypatch) -> None:
    import httpx

    from engram import fetcher

    requests = []

    def respond(transport, request: httpx.Request) -> httpx.Response:
        requests.append((transport, request))
        return httpx.Response(
            200,
            text=f"Revision {len(requests)}",
            headers={"Set-Cookie": "sid=untrusted; Path=/"},
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    url = "https://example.org/updates"
    assert fetcher.fetch_url(url) == "Revision 1"
    assert fetcher.fetch_url(url) == "Revision 2"
    assert requests[0][0] is requests[1][0]
    assert all("cookie" not in req.headers for _, req in requests)
    assert all(req.headers["accept"] == "text/markdown" for _, req in requests)


@pytest.mark.parametrize(
    ("responses", "expected"),
    [([None, 200], "Fresh page"), ([None, None], None), ([429], None)],
)
def test_reader_retries_a_disconnected_get_only_once(
    responses: list[int | None], expected: str | None, monkeypatch
) -> None:
    import httpx

    from engram import fetcher

    attempts = []

    def respond(transport, request: httpx.Request) -> httpx.Response:
        attempts.append(request.method)
        status = responses[len(attempts) - 1]
        if status is None:
            raise httpx.RemoteProtocolError("Server disconnected", request=request)
        return httpx.Response(status, text="Fresh page")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    assert fetcher.fetch_url("https://example.org/page") == expected
    assert attempts == ["GET"] * len(responses)


def test_whisper_reuses_connections_and_isolates_credentials(
    tmp_path: Path, monkeypatch
) -> None:
    import httpx

    from engram.whisper import transcribe

    requests = []

    def respond(transport, request: httpx.Request) -> httpx.Response:
        requests.append((transport, request.headers, request.read()))
        return httpx.Response(
            200,
            json={"text": f"Audio {len(requests)}"},
            headers={"Set-Cookie": "sid=untrusted; Path=/"},
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", respond)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    for n, key in enumerate(("test-a", "test-a", "test-b"), 1):
        audio = tmp_path / f"clip-{n}.ogg"
        audio.write_bytes(f"recording {n}".encode())
        assert transcribe(audio, key) == f"Audio {n}"
        _, headers, body = requests[-1]
        assert headers["authorization"] == f"Bearer {key}"
        assert "cookie" not in headers
        assert audio.read_bytes() in body and b"whisper-1" in body
    assert requests[0][0] is requests[1][0]


def test_linked_pages_fetch_in_parallel_once_in_source_order(monkeypatch) -> None:
    from engram import fetcher

    source = "https://example.org/article"
    linked = [f"https://example.org/{i}" for i in range(3)]
    calls = []
    barrier = threading.Barrier(3, timeout=2)

    def fetch(url: str) -> str:
        calls.append(url)
        if url == source:
            return "https://t.co/a https://t.co/b https://t.co/c https://t.co/d https://t.co/e"
        barrier.wait()
        return f"page {url}"

    redirect = dict(zip("abcde", [linked[0], *linked, "https://example.org/skipped"]))
    monkeypatch.setattr(fetcher, "fetch_url", fetch)
    monkeypatch.setattr(fetcher, "_resolve_redirect", lambda url: redirect[url[-1]])
    data = fetcher.fetch_urls([source])
    assert list(data) == [source, *linked]
    assert sorted(calls) == sorted(data)
    assert all(data[url] == f"page {url}" for url in linked)
