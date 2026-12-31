import asyncio
import json
import shutil
import sqlite3
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from engram import bot, cloud, wiki
from engram.config import Config
from engram.embeddings import SemanticIndex
from engram.journal import Journal
from tests.test_capture_queue import client, drain, update
from tests.test_embeddings import StubEmbedder


@pytest.fixture
def setup(tmp_path: Path) -> Iterator[tuple[Config, Path, Journal, Path, Config]]:
    root = tmp_path / "mac" / "2brain"
    (root / "Raw/Notes").mkdir(parents=True)
    (root / "Raw/Notes/note.json").write_text('{"original":true}')
    (root / ".obsidian").mkdir()
    wiki._write(root / "index.md", None, "# Test wiki")
    config = Config(
        "123:private-token", "abc", "xyz", {42}, root, capture_provider="openai"
    )
    state = tmp_path / "mac/state"
    journal = Journal(state, root, "123")
    token = journal.enqueue(17, 42, 42, 25, "{}", None, 0)
    assert token
    journal.save(token, 42, root / "article.md", None, b"Free social API\n", "example")
    journal.schedule(token, "done")
    index = SemanticIndex(root, StubEmbedder(), db_path=state / "embeddings.db")
    index.refresh()
    (state / "secrets.env").write_text("do not copy")
    other = tmp_path / "server/2brain"
    shutil.copytree(root, other)
    (other / ".obsidian/workspace.json").write_text("{}")
    yield config, state, journal, tmp_path / "bundle", replace(config, base_dir=other)
    journal.db.close()


@pytest.mark.parametrize("changed", ["journal", "vault"])
def test_export_detects_concurrent_changes(setup, monkeypatch, changed: str) -> None:
    source, state, journal, bundle, _ = setup
    scan = cloud._vault

    def changing(root: Path) -> dict[str, str]:
        files = scan(root)
        if changed == "journal":
            journal.enqueue(18, 42, 42, 26, "{}", None, 0)
        else:
            (root / "article.md").write_text("edited")
        return files

    monkeypatch.setattr(cloud, "_vault", changing)
    with pytest.raises(ValueError, match="changed"):
        cloud.export_state(source, state, bundle)
    assert not bundle.exists()


async def test_link_capture_after_handoff_survives_restart(setup, monkeypatch) -> None:
    source, state, _, bundle, dest = setup
    target = dest.base_dir.parent / "state"
    cloud.export_state(source, state, bundle)
    cloud.restore_state(dest, target, bundle)
    monkeypatch.setattr(bot, "OpenAI", Mock())
    monkeypatch.setattr(bot, "OpenAIEmbedder", Mock(return_value=StubEmbedder()))
    monkeypatch.setattr(bot, "find_semantic_duplicate", lambda *args: None)
    monkeypatch.setattr(bot, "extract_entities", lambda *args: [])
    monkeypatch.setattr(bot, "fetch_urls", lambda urls: {urls[0]: "Example article"})
    monkeypatch.setattr(
        bot,
        "enrich_note",
        Mock(
            return_value=bot.Enrichment(
                "Example API", "Summary", [], [], "AI", confidence="high"
            )
        ),
    )
    maintain = Mock(return_value={"written": 0, "failures": 0, "unavailable": 0})
    monkeypatch.setattr(wiki, "run_maintenance", maintain)
    tg = client()
    event = update(tg, 26, "https://example.com/article")
    first = bot.BotState(dest, state_dir=target, anthropic=Mock())
    await bot.CaptureQueue(first).put(event)
    first.journal.db.close()
    worker = bot.BotState(dest, state_dir=target, anthropic=Mock())
    worker.refresh_vault()
    try:
        await bot.start_workers(worker, tg)
        await drain(worker)
        await bot.CaptureQueue(worker).put(event)
        await drain(worker)
        (path,) = (dest.base_dir / "AI").glob("*.md")
        async with asyncio.timeout(5):
            while path not in worker._semantic_index._paths or maintain.call_count < 2:
                await asyncio.sleep(0.01)
        assert "https://example.com/article" in path.read_text()
        assert not (source.base_dir / "AI").exists()
        tg.send_message.assert_awaited_once()
        assert "Saved" in tg.edit_message_text.call_args.kwargs["text"]
    finally:
        await bot.stop_workers(worker)
        worker.journal.db.close()


def test_handoff_preserves_journal_replay_protection_and_vectors(setup) -> None:
    source, state, journal, bundle, destination = setup
    target = destination.base_dir.parent / "state"
    assert cloud.check(source, state) == 3
    assert not bundle.exists()
    cloud.export_state(source, state, bundle)
    assert {p.name for p in bundle.iterdir()} == {
        "manifest.json",
        "captures.sqlite3",
        "embeddings.db",
    }
    assert source.telegram_token not in (bundle / "manifest.json").read_text()
    assert bundle.stat().st_mode & 0o077 == 0
    cloud.restore_state(destination, target, bundle)
    assert target.stat().st_mode & 0o077 == 0
    assert cloud.check(destination, target) == 3
    assert journal.db.execute("SELECT vault FROM identity").fetchone()[0] == str(
        source.base_dir
    )
    copy = Journal(target, destination.base_dir, "123")
    try:
        assert copy.enqueue(17, 42, 42, 25, "{}", None, 0) is None
        assert copy.latest()[42] == destination.base_dir / "article.md"
        assert (
            copy.job(journal.db.execute("SELECT token FROM jobs").fetchone()[0])[
                "status"
            ]
            == "done"
        )
    finally:
        copy.db.close()
    embedder = StubEmbedder()
    idx = SemanticIndex(
        destination.base_dir, embedder, db_path=target / "embeddings.db"
    )
    idx.refresh()
    assert not embedder.calls
    assert idx.nearest("social", k=1)[0].path == destination.base_dir / "article.md"
    with pytest.raises(FileExistsError):
        cloud.restore_state(destination, target, bundle)


@pytest.mark.parametrize(
    "problem", ["missing", "changed", "symlink", "config", "bot", "corrupt"]
)
def test_restore_refuses_mismatch_without_installing_anything(
    setup, problem: str
) -> None:
    source, state, _, bundle, dest = setup
    target = dest.base_dir.parent / "state"
    cloud.export_state(source, state, bundle)
    if problem == "changed":
        (dest.base_dir / "article.md").write_text("different content")
    elif problem == "missing":
        (dest.base_dir / "Raw/Notes/note.json").unlink()
    elif problem == "symlink":
        (dest.base_dir / "other").symlink_to(source.base_dir)
    elif problem == "config":
        dest = replace(dest, private_folders=("Private",))
    elif problem == "bot":
        dest = replace(dest, telegram_token="999:unrelated")
    elif problem == "corrupt":
        (bundle / "captures.sqlite3").write_bytes(b"truncated")
    with pytest.raises(ValueError):
        cloud.restore_state(dest, target, bundle)
    assert not target.exists()


@pytest.mark.parametrize(
    "case", ["waiting", "writing", "failed", "pending", "legacy", "staged"]
)
def test_export_blocks_unfinished_work(setup, case: str) -> None:
    source, state, journal, bundle, _ = setup
    with journal.db as db:
        if case == "writing":
            db.execute("UPDATE operations SET status='writing'")
        elif case == "pending":
            db.execute("INSERT INTO pending VALUES ('q','{}')")
        elif case == "legacy":
            (state / "pending.json").write_text(json.dumps({"items": {"q": {}}}))
        elif case == "staged":
            (state / "pending_files").mkdir()
            (state / "pending_files/file.pdf").write_bytes(b"staging")
        else:
            db.execute("UPDATE jobs SET status=?", (case,))
    with pytest.raises(ValueError, match="unfinished"):
        cloud.export_state(source, state, bundle)
    assert not bundle.exists()


def test_no_bundle_inside_vault_or_over_existing_files(setup) -> None:
    source, state, _, bundle, _ = setup
    with pytest.raises(ValueError):
        cloud.export_state(source, state, source.base_dir / "backup")
    bundle.mkdir()
    (bundle / "existing").write_text("keep")
    with pytest.raises(FileExistsError):
        cloud.export_state(source, state, bundle)
    assert (bundle / "existing").read_text() == "keep"


def test_only_restored_worker_can_poll_and_restart_with_queued_job(
    setup, monkeypatch
) -> None:
    source, state, _, bundle, dest = setup
    target = dest.base_dir.parent / "state"
    poll = Mock()
    monkeypatch.setattr(bot, "main", poll)
    with pytest.raises(ValueError):
        cloud.run(source, state)
    with pytest.raises(ValueError):
        cloud.run(dest, target)
    assert not target.exists()
    cloud.export_state(source, state, bundle)
    cloud.restore_state(dest, target, bundle)
    with sqlite3.connect(target / "captures.sqlite3") as db:
        db.execute("UPDATE jobs SET status='queued'")

    def while_running() -> None:
        with pytest.raises(BlockingIOError):
            cloud.run(dest, target)

    poll.side_effect = while_running
    cloud.run(dest, target)
    poll.assert_called_once()
    (dest.base_dir / "index.md").unlink()
    with pytest.raises(ValueError):
        cloud.run(dest, target)
    poll.assert_called_once()
