import asyncio
import json
import socket
import tempfile
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest

from engram import bookmark_job as job
from engram import bookmarks, bot, recovery, x_auth
from engram.config import Config
from engram.embeddings import SemanticIndex
from tests.test_bookmarks import ITEM, URL
from tests.test_embeddings import StubEmbedder

KEY = URL.rsplit("/", 1)[-1]
ROW = {
    "id": KEY,
    "text": "First…",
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
    monkeypatch.setattr(job, "complete", review)
    return vault, store, review


def feed(*rows: dict, protected: bool = False) -> httpx.Client:
    def respond(req: httpx.Request) -> httpx.Response:
        assert req.url.params["expansions"] == "author_id"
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
        assert "coverage: preview" in p.read_text()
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
        assert result["protected"] == 1 and not result["queued"]
    with feed(ROW | {"author_id": "8"}) as client, pytest.raises(ValueError):
        bookmarks.collect(client, "42", set(), store, public_only=True)
    assert not job.drain(vault, store, Mock())["new"]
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
    assert not job.drain(vault, store, Mock())["new"]
    review.assert_called_once()


def test_cloud_credentials_are_scoped(tmp_path: Path, monkeypatch):
    file = tmp_path / "x-client.json"
    file.write_text(json.dumps({"client_id": "app", "client_secret": "mock"}))
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(tmp_path))
    monkeypatch.setenv("ENGRAM_X_STORE", str(tmp_path))
    assert x_auth.credentials() == ("app", "mock")


def test_service_replay_and_fetch_failure(setup, monkeypatch):
    vault, store, review = setup
    store.chmod(0o700)
    monkeypatch.setattr(x_auth, "identify", lambda _: "42")
    monkeypatch.setattr(x_auth, "session", lambda: feed(ROW))
    review.side_effect = RuntimeError("unavailable")
    assert job.run(vault, store, Mock())["failed"] == 1
    review.side_effect = None
    with monkeypatch.context() as ctx:
        ctx.setattr(x_auth, "session", Mock(side_effect=RuntimeError("denied")))
        result = job.run(vault, store, Mock())
        assert result["fetch_failed"] and result["new"] == 1
    result = job.run(vault, store, Mock())
    assert result["read"] == 1 and not result["new"] and not result["queued"]
    assert review.call_count == 2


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
