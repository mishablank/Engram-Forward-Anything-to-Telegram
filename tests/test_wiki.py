import asyncio
import json
import sqlite3
import threading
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
from tests.test_embeddings import StubEmbedder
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
    assert all(call.kwargs["reasoning_effort"] == "medium" for call in generate.call_args_list)
    dest.write_text(body + "My own edits.")
    b.write_text(b.read_text() + "\nOther details.")
    wiki.maintain(tmp_path, MagicMock())
    assert dest.read_text().endswith("My own edits.")
    assert "edited" in (tmp_path / "Maintenance/Health.md").read_text().lower()


@pytest.mark.parametrize("recovers", [True, False])
def test_repeated_intro_alone_cannot_replace_a_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recovers: bool
) -> None:
    a, b, _ = example(tmp_path)
    for path in (a, b):
        path.write_text("Orchid is a pilot.\n" + path.read_text())
    weak = response()
    weak["claims"][0].update(text="Both describe Orchid as a pilot.", conflict=False)
    comparison = response()
    for item in comparison["claims"][0]["evidence"]:
        item["passage"] = 2
    generate = MagicMock(
        side_effect=[
            json.dumps(weak), '{"supported":[1]}',
            json.dumps(comparison if recovers else weak), '{"supported":[1]}',
        ]
    )
    monkeypatch.setattr(wiki, "complete", generate)
    published = []
    stats = wiki.maintain(tmp_path, MagicMock(), on_publish=published.append)
    assert generate.call_count == 4
    assert stats["failures"] == int(not recovers)
    if recovers:
        page, = published
        assert "March to May" in page.read_text()
    else:
        assert not published
        assert "Retry pending" in (tmp_path / "Maintenance/Health.md").read_text()


def test_publish_topic_before_overview_and_only_after_safe_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    example(tmp_path)
    put(tmp_path / "AI/Third.md", "Not about Orchid.")
    published = []

    def publish(path: Path) -> None:
        assert path.exists() and wiki._managed(path)[1]
        published.append(path.name)

    gen = MagicMock(side_effect=[json.dumps(response()), '{"supported":[1]}'] * 2)
    monkeypatch.setattr(wiki, "complete", gen)
    for _ in range(2):
        wiki.maintain(tmp_path, MagicMock(), on_publish=publish)
    assert published == ["Orchid synthesis.md", "AI overview.md"]
    assert gen.call_count == 4


async def until(predicate) -> None:
    async with asyncio.timeout(5):
        while not predicate():
            await asyncio.sleep(0.01)


async def test_live_wiki_indexes_before_run_finishes_and_coalesces_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    state._semantic_index.embedder = StubEmbedder()
    state.capture_client = MagicMock(spec=OpenAI)
    state.config.capture_provider = "openai"
    put(root / "AI/Origin.md", "Initial text.")
    wiki.maintain(root, MagicMock())
    page = root / "Synthesis/Example synthesis.md"
    held = threading.Event()
    runs = []

    def scan(*args, on_publish, **kwargs):
        runs.append(1)
        if len(runs) == 1:
            put(page, "Generated claim.")
            on_publish(page)
            held.wait(5)
        return {"unavailable": 0, "written": 1, "failures": 0}

    monkeypatch.setattr(wiki, "run_maintenance", scan)
    monkeypatch.setattr(bot, "extract_entities", lambda *_: [])
    monkeypatch.setattr(bot, "find_semantic_duplicate", lambda *_: None)
    monkeypatch.setattr(
        bot,
        "enrich_note",
        lambda *a, **kw: bot.Enrichment(
            "New observation", "", [], [], folder="AI", confidence="high"
        ),
    )
    try:
        await bot.start_workers(state, MagicMock())
        await until(lambda: page in state._semantic_index._paths)
        assert page.stem in state.vault_index().titles
        assert not held.is_set()
        async with asyncio.timeout(1):
            capture, _ = await bot._process_messages(state, [_fake_message("New fact.")])
            await state.entities.join()
            await until(lambda: capture in state._semantic_index._paths)
        assert "New fact." in capture.read_text()
        assert state.wiki_ready.is_set()
        async with asyncio.timeout(1), state.writer:
            for i in range(4):
                state.changed(put(root / f"AI/Change {i}.md", "changed"))
        held.set()
        await until(lambda: len(runs) == 2)
        await asyncio.sleep(0.4)
        assert len(runs) == 2
        assert not state.wiki_ready.is_set()
    finally:
        held.set()
        await bot.stop_workers(state)


async def test_wiki_event_on_entity_completion_including_empty_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    path = put(state.config.base_dir / "AI/Fact.md", "Fact.")
    monkeypatch.setattr(bot, "extract_entities", lambda *_: [])
    monkeypatch.setattr(state.journal, "operation", lambda token: {"status": "saved"})
    task = asyncio.create_task(bot._wiki_worker(state))
    try:
        state.entities.put_nowait((path, "op", "Fact."))
        await asyncio.wait_for(state.entities.join(), timeout=2)
        assert state.wiki_ready.is_set()
        state.wiki_ready.clear()
        state.changed(put(state.config.base_dir / "Raw/Hidden.md", "untrusted"))
        state.changed(put(state.config.base_dir / "Synthesis/Generated.md", "generated"))
        assert not state.wiki_ready.is_set()
        state.changed(put(state.config.base_dir / "Answers/Selected.md", "user selected"))
        assert state.wiki_ready.is_set()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_wiki_timer_recovers_missed_events_and_transient_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    monkeypatch.setattr(bot, "VAULT_REFRESH_SECONDS", 0.05)
    calls = MagicMock(side_effect=[OSError(), {"written": 0, "failures": 0, "unavailable": 0}])
    monkeypatch.setattr(wiki, "run_maintenance", calls)
    task = asyncio.create_task(bot._synthesis_worker(state))
    try:
        await until(lambda: calls.call_count >= 2)
        assert not task.done()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_automation_requires_a_managed_vault_and_preserves_manual_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    put(root / "AI/Case.md", "Case study")
    assert not wiki.initialized(root)
    monkeypatch.setattr(wiki, "OpenAI", MagicMock())
    state.config.capture_provider = "openai"
    stats = wiki.run_maintenance(state.config, tmp_path / "state")
    assert stats["written"] == 0 and wiki.initialized(root)
    assert len(list((tmp_path / "state/wiki-backups").glob("*.zip"))) == 1
    put(root / "index.md", "Manual page.")
    assert not wiki.initialized(root)
    with pytest.raises(Conflict):
        wiki.run_maintenance(state.config, tmp_path / "state")
    assert (root / "index.md").read_text() == "Manual page."


def test_manual_and_event_driven_work_serialize_without_locking_captures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = make_state(tmp_path, monkeypatch)
    state.config.capture_provider = "openai"
    monkeypatch.setattr(wiki, "OpenAI", MagicMock())

    def inspect_lock(*args, **kwargs):
        with (
            sqlite3.connect(tmp_path / "state/wiki-lock.sqlite3", timeout=0) as db,
            pytest.raises(sqlite3.OperationalError, match="locked"),
        ):
            db.execute("BEGIN IMMEDIATE")
        with state.journal.db:
            state.journal.db.execute("BEGIN IMMEDIATE")
        return {"written": 0}

    monkeypatch.setattr(wiki, "maintain", inspect_lock)
    wiki.run_maintenance(state.config, tmp_path / "state")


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


def test_ask_restores_only_unique_dated_citations(tmp_path: Path) -> None:
    for name in (
        "2027-01-01 10-15 Alpha",
        "2027-01-01 11-20 Beta",
        "2027-01-02 10-15 Beta",
        "Gamma",
        "2027-01-02 10-15 Gamma",
    ):
        put(tmp_path / "AI" / f"{name}.md", "Pilot program.")
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(
        "[[Alpha]] [[Beta]] [[Gamma]] [[Unknown]] [[2027-01-01 10-15 Alpha]]"
    )
    result = answer_from_vault("pilot", tmp_path, ai)
    assert result.answer == (
        "[[2027-01-01 10-15 Alpha]] [[Beta]] [[Gamma]] [[Unknown]] [[2027-01-01 10-15 Alpha]]"
    )


def test_openai_answer_citations(tmp_path: Path) -> None:
    put(tmp_path / "AI/First.md", "The pilot begins in March.")
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply("March [[First]]")
    result = answer_from_vault("pilot", tmp_path, ai)
    assert "March [[First]]" in result.answer and len(result.sources) == 1
    request = ai.chat.completions.create.call_args.kwargs
    assert request["store"] is False
    assert request["model"] == "gpt-6-luna"
    assert request["reasoning_effort"] == "medium"
    assert request["max_completion_tokens"] > 1500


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


async def test_save_citations_from_visible_synthesis_evidence(tmp_path, monkeypatch):
    from engram import linker
    from engram.vault import SearchHit

    state = make_state(tmp_path, monkeypatch)
    root = state.config.base_dir
    first = put(root / "AI/2027-01-01 10-00 First.md", "Pilot begins in March.")
    other = put(root / "AI/Other.md", "The new date is May.")
    put(root / "AI/Unrelated.md", "Unrelated.")
    put(root / "Raw/Secret.md", "Private.")
    page = root / "Synthesis/Pilot synthesis.md"
    page.parent.mkdir(exist_ok=True)
    wiki._write(page, None, (
        "# Pilot synthesis\n"
        f"> - [[AI/{first.stem}|{first.stem}]] · “Pilot begins in March.”\n"
        "> - [[AI/Other|Other]] · “The new date is May.”\n"
        "> - [[Raw/Secret|Secret]] · “Private.”\n"
        "[[AI/Unrelated|Unrelated]]"
    ))
    hit = SearchHit(page, page.stem, "", 10, "Synthesis")
    monkeypatch.setattr(linker, "hybrid_search", lambda *a, **kw: [hit])
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(
        "March [[First]], now May [[AI/Other|Other]]. [[Pilot synthesis]]"
    )
    result = answer_from_vault("When?", root, ai)
    assert {h.path for h in result.sources} == {page, first, other}
    assert f"[[{first.stem}]]" in result.answer and "[[Other]]" in result.answer
    msg = _fake_message("/save")
    msg.reply_to_message = SimpleNamespace(message_id=33)
    state._ask_threads[(999, 33)] = bot._AskThread(
        [("When?", result.answer)], created_at=bot.time.time(), sources=[h.path for h in result.sources]
    )
    await bot.save_answer(state, _fake_update(msg))
    assert len(list((root / "Answers").glob("*.md"))) == 1
    other.write_text("Different source.")
    assert other not in {h.path for h in answer_from_vault("When?", root, ai).sources}


def test_busy_wiki_defers_only_overviews(tmp_path, monkeypatch):
    example(tmp_path)
    put(tmp_path / "AI/Third.md", "Different project.")
    gen = MagicMock(side_effect=[json.dumps(response()), '{"supported":[1]}'] * 2)
    monkeypatch.setattr(wiki, "complete", gen)
    stats = wiki.maintain(tmp_path, MagicMock(), defer_overviews=True)
    assert stats["deferred"] and stats["written"] == 1
    assert (tmp_path / "Synthesis/Orchid synthesis.md").exists()
    assert not (tmp_path / "Synthesis/AI overview.md").exists()
    assert wiki.maintain(tmp_path, MagicMock())["written"] == 1
    assert (tmp_path / "Synthesis/AI overview.md").exists()
    assert gen.call_count == 4


async def test_deferred_overview_runs_after_quiet_period(tmp_path, monkeypatch):
    state = make_state(tmp_path, monkeypatch)
    calls = []

    def scan(*args, defer_overviews, **kwargs):
        calls.append(defer_overviews)
        return {"written": 0, "unavailable": 0, "failures": 0, "deferred": defer_overviews}

    monkeypatch.setattr(bot, "OVERVIEW_QUIET_SECONDS", 0.05)
    monkeypatch.setattr(wiki, "run_maintenance", scan)
    state.wiki_ready.set()
    task = asyncio.create_task(bot._synthesis_worker(state))
    try:
        await until(lambda: len(calls) >= 2)
        assert calls == [True, False]
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_duplicate_entities_keep_distinct_evidence_and_existing_links(tmp_path, monkeypatch):
    example(tmp_path)
    gen = MagicMock(side_effect=[json.dumps(response()), '{"supported":[1]}'] * 5)
    monkeypatch.setattr(wiki, "complete", gen)
    wiki.maintain(tmp_path, MagicMock())
    original = tmp_path / "Synthesis/Orchid synthesis.md"
    old = original.read_bytes()
    entity = (tmp_path / "Projects/Orchid.md").read_text()
    put(tmp_path / "Concepts/Orchid.md", entity.replace("project", "concept"))
    put(tmp_path / "Projects/Lily.md", entity.replace("Orchid", "Lily"))
    wiki.maintain(tmp_path, MagicMock())
    assert original.read_bytes() == old
    assert (tmp_path / "Synthesis/Lily synthesis.md").exists()
    new = tmp_path / "Synthesis/Orchid (Concepts) synthesis.md"
    assert "[[Concepts/Orchid|Orchid]]" in new.read_text()
    assert "Orchid (Concepts) synthesis" in (tmp_path / "index.md").read_text()
    assert wiki.maintain(tmp_path, MagicMock())["written"] == 0
