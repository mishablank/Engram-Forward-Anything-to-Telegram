import asyncio
import json
import socket
import tempfile
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from engram import bookmark_alerts as alerts
from engram import bookmark_job as job
from engram import bookmarks, bot, openai_capture, recovery, x_auth
from engram.config import Config
from engram.embeddings import SemanticIndex
from tests.test_bookmarks import ITEM, URL
from tests.test_embeddings import StubEmbedder

KEY = URL.rsplit("/", 1)[-1]
ROW = {
    "id": KEY,
    "text": "First.",
    "author_id": "7",
    "created_at": "2026-12-31T12:00:00Z",
}


@pytest.fixture
def setup(tmp_path: Path, monkeypatch):
    vault = tmp_path / "vault"
    (vault / "Reading").mkdir(parents=True)
    (vault / "Raw/Notes").mkdir(parents=True)
    (vault / "index.md").touch()
    store = tmp_path / "queue"
    store.mkdir()
    monkeypatch.setenv("ENGRAM_STATE_DIR", str(tmp_path / "state"))
    review = Mock(
        return_value=json.dumps(
            {
                "title": ITEM["title"],
                "summary": ITEM["summary"],
                "application": ITEM["application"],
                "safe": True,
            }
        )
    )
    monkeypatch.setattr(openai_capture, "complete", review)
    return vault, store, review


def feed(*rows: dict, protected: bool = False, calls=None) -> httpx.Client:
    def respond(req: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(int(req.url.params["max_results"]))
        if req.url.params["max_results"] == "1":
            assert "expansions" not in req.url.params
            return httpx.Response(
                200,
                json={
                    "data": list(rows[:1]),
                    "meta": {"result_count": int(bool(rows))},
                },
            )
        assert req.url.params["expansions"] == "author_id"
        assert "note_tweet" in req.url.params["tweet.fields"]
        assert "protected" in req.url.params["user.fields"]
        return httpx.Response(
            200,
            json={
                "data": list(rows),
                "includes": {"users": [{"id": "7", "protected": protected}]},
                "meta": {"result_count": len(rows)},
            },
        )

    return httpx.Client(transport=httpx.MockTransport(respond))


def test_cloud_replay_preserves_text_and_never_overwrites(setup):
    vault, store, review = setup
    article = ROW | {
        "article": {"title": "An article", "plain_text": "Orchids in winter."}
    }
    with feed(article, article) as client:
        assert (
            bookmarks.collect(client, "42", set(), store, public_only=True)["queued"]
            == 1
        )
        result = job.drain(vault, store, Mock())
        assert result["new"] == 1
        assert "Orchids in winter." in review.call_args.args[1]
        p = vault / "Reading" / f"X bookmark {KEY}.md"
        assert "coverage: post" in p.read_text()
        assert ITEM["application"] in p.read_text()
        index = SemanticIndex(vault, None, db_path=store / "local.db")
        index.refresh_passages()
        assert index.search_passages("Orchids winter")[0].path == p
        p.write_text(p.read_text() + "Manual edit")
        assert not bookmarks.collect(
            client, "42", bookmarks.known(vault), store, public_only=True
        )["queued"]
        assert not job.drain(vault, store, Mock())["new"]
        assert p.read_text().endswith("Manual edit")
        assert len(list(vault.rglob("X bookmark*.md"))) == 1
        review.assert_called_once()


def test_do_not_publish_private_or_unverified_authors(setup):
    vault, store, review = setup
    with feed(ROW, protected=True) as client:
        result = bookmarks.collect(client, "42", set(), store, public_only=True)
        assert result["protected"] == 1 and result["queued"] == 1
    with feed(ROW | {"id": "123", "author_id": "8"}) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    assert job.drain(vault, store, Mock())["held"] == 2
    assert len(list((vault / alerts.FOLDER).glob("*.md"))) == 2
    assert not list((vault / "Reading").iterdir())
    review.assert_not_called()


def test_retry_and_isolate_incomplete_reviews(setup):
    vault, store, review = setup
    with feed(ROW, ROW | {"id": "123"}) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    good = review.return_value
    review.side_effect = [RuntimeError("down"), good]
    first = job.drain(vault, store, Mock())
    assert first["new"] == first["failed"] == 1
    review.side_effect = None
    assert job.drain(vault, store, Mock())["new"] == 1
    assert len(list(vault.rglob("X bookmark*.md"))) == 2


def test_resume_after_note_write_before_archive(setup, monkeypatch):
    vault, store, review = setup
    with feed(ROW) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    notify = Mock()
    monkeypatch.setattr(job, "notify_index", notify)
    with monkeypatch.context() as ctx:
        ctx.setattr(recovery, "save", Mock(side_effect=OSError()))
        assert job.drain(vault, store, Mock())["failed"] == 1
    notify.assert_not_called()
    assert not job.drain(vault, store, Mock())["failed"]
    notify.assert_called_once_with(KEY)
    assert len(list((vault / "Raw/Recovered").glob("*.json"))) == 1
    assert len(list(vault.rglob("X bookmark*.md"))) == 1
    review.assert_called_once()


async def test_live_bookmark_index_without_rescan(setup, monkeypatch):
    vault, store, review = setup
    # Keep the Unix socket path short even on macOS.
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        state_dir = Path(folder).resolve()
        (state_dir / "cloud-ready.json").touch()
        monkeypatch.setenv("ENGRAM_STATE_DIR", str(state_dir))
        embedder = StubEmbedder()
        monkeypatch.setattr(bot, "OpenAIEmbedder", lambda **kwargs: embedder)
        config = Config("123:test", "test", "test", {42}, vault)
        state = bot.BotState(config, state_dir=state_dir, anthropic=Mock())
        index = state._semantic_index
        state.refresh_vault()
        monkeypatch.setattr(index, "refresh", Mock(side_effect=AssertionError))
        endpoint = state_dir / "bookmarks.sock"
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as stale:
            stale.bind(str(endpoint))
        try:
            await bot.start_workers(state, Mock())
            await asyncio.sleep(0)
            assert endpoint.stat().st_mode & 0o777 == 0o600
            link = vault / "Reading/X bookmark 123.md"
            link.symlink_to(vault / "index.md")
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
                for invalid in (b"../escape", b"9" * 21, b"123"):
                    sender.sendto(invalid, str(endpoint))
            await asyncio.sleep(0.02)
            assert not state.wiki_ready.is_set()
            link.unlink()
            with feed(ROW | {"text": "Orchids in winter."}) as client:
                bookmarks.collect(client, "42", set(), store, public_only=True)
            assert job.drain(vault, store, Mock())["new"] == 1
            path = vault / "Reading" / f"X bookmark {KEY}.md"
            async with asyncio.timeout(3):
                while not index.search_passages("Orchids winter"):
                    await asyncio.sleep(0.01)
            assert index.nearest(ITEM["summary"], 1)[0].path == path
            source = f"https://x.com/i/web/status/{KEY}"
            assert state._vault_index.find_by_url(source) == path
            assert state.wiki_ready.is_set()
            assert not job.drain(vault, store, Mock())["new"]
            index.refresh.assert_not_called()
            review.assert_called_once()
        finally:
            await bot.stop_workers(state)
            state.journal.db.close()
        assert not endpoint.exists()


def test_offline_bot_does_not_block_import(setup, monkeypatch):
    vault, store, _ = setup
    monkeypatch.setenv("ENGRAM_STATE_DIR", str(store))
    with feed(ROW) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    assert job.drain(vault, store, Mock()) == {"new": 1, "held": 0, "failed": 0}
    assert (store / f"{KEY}.done").read_text() == "saved"


def test_unsafe_content_never_published(setup):
    vault, store, review = setup
    with feed(ROW) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    review.return_value = json.dumps({"safe": False})
    assert job.drain(vault, store, Mock())["held"] == 1
    assert not list(vault.rglob("X bookmark*.md"))
    assert (vault / alerts.FOLDER / alerts.filename(KEY)).is_file()
    assert not job.drain(vault, store, Mock())["new"]
    review.assert_called_once()


@pytest.mark.parametrize(
    "extra",
    [
        {"text": "Missing half…"},
        {"text": "https://t.co/placeholder"},
        {"article": {"title": "Excerpt", "preview_text": "Only part."}},
        {"possibly_sensitive": True},
        {"text": ""},
        {"text": "word " * 55 + "the"},
    ],
)
def test_incomplete_and_flagged_posts_stay_private(setup, extra, monkeypatch):
    vault, store, review = setup
    notify = Mock()
    monkeypatch.setattr(job, "notify_index", notify)
    with feed(ROW | extra) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    assert job.drain(vault, store, Mock())["held"] == 1
    path = vault / alerts.FOLDER / alerts.filename(KEY)
    assert path.is_file() and path.stat().st_mode & 0o077 == 0
    assert KEY in path.read_text() and "private" in path.read_text().lower()
    assert KEY not in bookmarks.known(vault)
    assert not list((vault / "Reading").iterdir())
    index = SemanticIndex(vault, StubEmbedder(), db_path=store / "test.db")
    index.refresh()
    assert path not in index._paths and not index.search_passages(KEY)
    review.assert_not_called()
    notify.assert_not_called()


async def test_recover_held_once_and_retry_generic_alert(setup):
    vault, store, review = setup
    state = store.parent / "state"
    secret = "Sensitive words\n```\n![[private]]"
    with feed(ROW | {"note_tweet": {"text": secret}}) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    receipt = store / f"{KEY}.done"
    receipt.write_bytes(b"held")
    assert job.drain(vault, store, Mock())["held"] == 1
    note = vault / alerts.FOLDER / alerts.filename(KEY)
    assert secret in note.read_text()
    assert receipt.read_bytes() == b"review"
    note.write_text(note.read_text() + "Manual edit")
    assert not job.drain(vault, store, Mock())["held"]
    assert note.read_text().endswith("Manual edit")
    review.assert_not_called()
    tg = Mock(send_message=AsyncMock(side_effect=RuntimeError("offline")))
    with pytest.raises(ValueError):
        await alerts.deliver(state, {42, 43}, tg)
    tg.send_message.assert_not_called()
    with pytest.raises(RuntimeError):
        await alerts.deliver(state, {42}, tg)
    tg.send_message.side_effect = None
    tg.send_message.return_value = Mock(message_id=99)
    await alerts.deliver(state, {42}, tg)
    await alerts.deliver(state, {42}, tg)
    assert tg.send_message.await_count == 2
    args = tg.send_message.await_args.kwargs
    assert args["chat_id"] == 42 and args["protect_content"]
    assert alerts.filename(KEY) in args["text"]
    for part in ("Sensitive", "x.com", KEY):
        assert part not in args["text"]


def test_interrupted_private_write_preserves_hold(setup, monkeypatch):
    vault, store, review = setup
    with feed(ROW) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    review.return_value = json.dumps({"safe": False})
    with monkeypatch.context() as ctx:
        ctx.setattr(alerts, "enqueue", Mock(side_effect=OSError()))
        assert job.drain(vault, store, Mock())["failed"] == 1
    assert (store / f"{KEY}.done").read_bytes() == b"held"
    assert job.drain(vault, store, Mock())["held"] == 1
    assert len(list((vault / alerts.FOLDER).glob("*.md"))) == 1
    review.assert_called_once()


def test_partial_response_keeps_returned_posts_and_retry_cursor(setup):
    vault, store, review = setup
    data = {
        "data": [ROW],
        "errors": [{"title": "Missing author"}],
        "meta": {"result_count": 1, "next_token": "skip"},
    }
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json=data))
    with httpx.Client(transport=transport) as client, pytest.raises(ValueError):
        bookmarks.collect(client, "42", set(), store, public_only=True)
    assert not (store / "cursor.json").exists()
    assert job.drain(vault, store, Mock())["held"] == 1
    review.assert_not_called()


def test_review_does_not_overwrite_or_follow_links(setup):
    vault, store, _ = setup
    folder = vault / alerts.FOLDER
    folder.mkdir(parents=True)
    note = folder / alerts.filename(KEY)
    note.write_text("Manual note")
    with feed(ROW, protected=True) as client:
        bookmarks.collect(client, "42", set(), store, public_only=True)
    assert job.drain(vault, store, Mock())["failed"] == 1
    assert note.read_text() == "Manual note"
    note.unlink()
    note.symlink_to(vault / "index.md")
    with pytest.raises(alerts.Conflict):
        alerts.save(vault, store, KEY, "Review", "Private", "today")
    assert not (store / f"{KEY}.done").exists()


def test_cloud_credentials_are_scoped(tmp_path: Path, monkeypatch):
    file = tmp_path / "x-client.json"
    file.write_text(json.dumps({"client_id": "app", "client_secret": "mock"}))
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("ENGRAM_X_STORE", str(tmp_path))
    assert x_auth.credentials() == ("app", "mock")


@pytest.fixture
def polling(setup, monkeypatch):
    vault, store, review = setup
    store.chmod(0o700)
    grant = store / "oauth.json"
    grant.write_text("{}")
    monkeypatch.setattr(x_auth, "GRANT", grant)
    monkeypatch.setenv("ENGRAM_X_USER", "personal")
    monkeypatch.setattr(x_auth, "identify", Mock(return_value="42"))
    return vault, store, review


def test_idle_probe_and_burst(polling, monkeypatch):
    vault, store, review = polling
    calls = []
    rows = [ROW]
    monkeypatch.setattr(x_auth, "session", lambda: feed(*rows, calls=calls))
    assert job.run(vault, store, Mock())["new"] == 1
    with monkeypatch.context() as ctx:
        ctx.setattr(bookmarks, "known", Mock(side_effect=AssertionError))
        assert job.run(vault, store, Mock())["unchanged"]
    assert calls == [1, 6, 1]
    x_auth.identify.assert_called_once()
    rows[:0] = [ROW | {"id": "124"}, ROW | {"id": "123"}]
    assert job.run(vault, store, Mock())["new"] == 2
    assert job.run(vault, store, Mock())["unchanged"]
    assert review.call_count == 3
    assert len(list(vault.rglob("X bookmark*.md"))) == 3
    monkeypatch.setenv("ENGRAM_X_USER", "different")
    x_auth.identify.side_effect = ValueError("Wrong account")
    assert job.run(vault, store, Mock())["fetch_failed"]
    assert job.run(vault, store, Mock())["backoff"]
    assert x_auth.identify.call_count == 2


def test_unchanged_head_reconciles_and_resumes(polling, monkeypatch):
    vault, store, _ = polling
    calls = []
    rows = [ROW]
    monkeypatch.setattr(x_auth, "session", lambda: feed(*rows, calls=calls))
    assert job.run(vault, store, Mock())["new"] == 1
    rows.append(ROW | {"id": "123"})
    assert job.run(vault, store, Mock())["unchanged"]
    now = job.time.time()
    monkeypatch.setattr(job.time, "time", lambda: now + 21601)
    assert job.run(vault, store, Mock())["new"] == 1
    (store / "cursor.json").write_text(json.dumps({"next": "more"}))
    assert job.run(vault, store, Mock())["queued"] == 0
    assert calls[-1] == 6
    assert job.run(vault, store, Mock())["queued"] == 0
    assert calls[-2:] == [1, 6]


def test_service_replay_and_fetch_failure(polling, monkeypatch):
    vault, store, review = polling
    monkeypatch.setattr(x_auth, "session", lambda: feed(ROW))
    review.side_effect = RuntimeError("unavailable")
    assert job.run(vault, store, Mock())["failed"] == 1
    review.side_effect = None
    assert not job.run(vault, store, Mock())["new"]
    now = job.time.time()
    monkeypatch.setattr(job.time, "time", lambda: now + 901)
    with monkeypatch.context() as ctx:
        ctx.setattr(x_auth, "session", Mock(side_effect=RuntimeError("denied")))
        result = job.run(vault, store, Mock())
        assert result["fetch_failed"] and result["new"] == 1
    monkeypatch.setattr(job.time, "time", lambda: now + 1802)
    result = job.run(vault, store, Mock())
    assert result["read"] == 2 and not result["new"] and not result["queued"]
    assert review.call_count == 2


def test_rotate_grant_and_handle_empty_feed(polling, monkeypatch):
    vault, store, review = polling
    calls = []
    monkeypatch.setattr(x_auth, "session", lambda: feed(calls=calls))
    assert not job.run(vault, store, Mock())["new"]
    assert job.run(vault, store, Mock())["unchanged"]
    new_grant = store / "replacement"
    new_grant.write_text("{}")
    new_grant.replace(x_auth.GRANT)
    x_auth.identify.side_effect = ValueError("Wrong owner")
    assert job.run(vault, store, Mock())["fetch_failed"]
    assert calls == [1, 6, 1]
    review.assert_not_called()


def test_failed_review_backs_off_without_delaying_new_posts(polling, monkeypatch):
    vault, store, review = polling
    rows = [ROW]
    monkeypatch.setattr(x_auth, "session", lambda: feed(*rows))
    review.side_effect = RuntimeError("down")
    assert job.run(vault, store, Mock())["failed"] == 1
    retry = store / f"{KEY}.retry"
    assert retry.read_text() == "900"
    now = job.time.time()
    monkeypatch.setattr(job.time, "time", lambda: now + 901)
    assert job.run(vault, store, Mock())["failed"] == 1
    assert retry.read_text() == "1800"
    rows.insert(0, ROW | {"id": "123"})
    review.side_effect = None
    assert job.run(vault, store, Mock())["new"] == 1
    assert (store / "123.done").exists() and not (store / f"{KEY}.done").exists()
    outbox = store.parent / "state" / alerts.OUTBOX
    assert len(list(outbox.glob("delay-*.pending"))) == 1


def test_no_second_runner_or_insecure_queue(setup):
    import fcntl

    vault, store, _ = setup
    store.chmod(0o755)
    with pytest.raises(ValueError, match="private"):
        job.run(vault, store, Mock())
    store.chmod(0o700)
    with (store / "import.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            job.run(vault, store, Mock())


def test_no_work_poll_does_not_load_ai_or_telegram(tmp_path: Path):
    import subprocess
    import sys

    check = """
import os, sys
from pathlib import Path
from engram import bookmark_job as job
root = Path(sys.argv[1])
os.environ["BASE_DIR"] = str(root / "vault")
os.environ["ENGRAM_X_STORE"] = str(root / "queue")
job.x_auth.STORE = root / "queue"
job.poll = lambda *args: {"unchanged": True}
job.main()
assert not {"openai", "telegram", "anthropic"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", check, str(tmp_path)], check=True)
