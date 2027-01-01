import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from openai import OpenAI

from engram import bot, config
from engram.linker import enrich_note
from engram.vault import VaultIndex
from engram.vision import ocr_image
from tests.test_capture_queue import client, update


def reply(data: str | dict, reason: str = "stop") -> SimpleNamespace:
    content = data if isinstance(data, str) else json.dumps(data)
    choice = SimpleNamespace(finish_reason=reason, message=SimpleNamespace(content=content))
    return SimpleNamespace(choices=[choice])


def metadata() -> dict:
    return {
        "kind": "Fact",
        "title": "Orchid pilot costs four pounds",
        "tags": "orchid transport",
        "confidence": "high",
        "folder": "Personal",
        "related": [1, 2],
    }


def test_provider_requires_explicit_configuration_and_key(monkeypatch) -> None:
    monkeypatch.setattr(config, "load_dotenv", lambda **kwargs: None)
    for key in ("TELEGRAM_BOT_TOKEN", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "BASE_DIR"):
        monkeypatch.setenv(key, "test")
    monkeypatch.setenv("ALLOWED_USER_IDS", "42")
    monkeypatch.delenv("CAPTURE_PROVIDER", raising=False)
    assert config.load_config().capture_provider == "anthropic"
    monkeypatch.setenv("CAPTURE_PROVIDER", "openai")
    assert config.load_config().capture_provider == "openai"
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        config.load_config()
    monkeypatch.setenv("CAPTURE_PROVIDER", "unknown")
    with pytest.raises(RuntimeError, match="CAPTURE_PROVIDER"):
        config.load_config()


def test_openai_brief_verbatim_and_relevant_links_only() -> None:
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(metadata())
    raw = "The Orchid pilot costs four pounds."
    index = VaultIndex(titles=["Orchid transport", "Local fruit prices"])
    result = enrich_note(raw, index, ai, brief=True)
    assert result.summary == f"- **Fact** · Captured text · {raw}" and result.tags == ["orchid"]
    assert result.related == ["Orchid transport"]
    call = ai.chat.completions.create.call_args.kwargs
    assert call["model"] == "gpt-6-luna"
    assert call["reasoning_effort"] == "none"
    assert call["max_completion_tokens"] == 256
    assert call["store"] is False and call["response_format"]["json_schema"]["strict"]
    assert call["messages"][-1]["content"] == raw


@pytest.mark.parametrize("problem", ["repeat", "short", "embed", "truncated", "invalid"])
def test_article_quality_retry_and_fail_closed(problem: str) -> None:
    url = "https://example.org/story"
    page = "Orchid pilot schedule " * 400
    sentences = [
        "Pilot cost",
        "Staff numbers",
        "Expected demand",
        "Open hours",
        "Route length",
        "Survey results",
        "Parking rules",
        "Public reactions",
        "Timetable",
        "Next steps",
    ]
    points = [{"kind": "Fact", "source": "Schedule", "text": s} for s in sentences]
    good = dict(metadata(), related=[], source_type="article", summary=points, tags=["orchid"])
    bad = dict(good, summary=[dict(item) for item in points])
    if problem == "repeat":
        bad["summary"][3]["text"] = "PILOT COST!"
    if problem == "short":
        bad["summary"].pop()
    if problem == "embed":
        bad["summary"][3]["text"] = "![[malicious]]"
    wrong = reply(
        "{" if problem == "invalid" else bad, "length" if problem == "truncated" else "stop"
    )
    ai = MagicMock(spec=OpenAI)
    create = ai.chat.completions.create
    create.side_effect = [wrong, reply(good), wrong, wrong]
    result = enrich_note(url, VaultIndex(), ai, {url: page})
    assert result.summary.splitlines() == [f"- **Fact** · Schedule · {s}" for s in sentences]
    assert create.call_count == 2
    for call in create.call_args_list:
        assert call.kwargs["store"] is False and page in call.kwargs["messages"][-1]["content"]
        assert call.kwargs["reasoning_effort"] == "none"
    failed = enrich_note(url, VaultIndex(), ai, {url: page})
    assert failed.failed and failed.summary == url and create.call_count == 4


def test_openai_ocr_handles_none_and_truncation(tmp_path: Path) -> None:
    image = tmp_path / "test.jpg"
    image.write_bytes(b"jpeg")
    ai = MagicMock(spec=OpenAI)
    create = ai.chat.completions.create
    create.side_effect = [reply("one\ntwo"), reply("NONE"), reply("incomplete", "length")]
    assert ocr_image(image, ai) == "one\ntwo"
    assert ocr_image(image, ai) is None
    assert ocr_image(image, ai) is None
    call = create.call_args.kwargs
    assert call["store"] is False
    assert call["reasoning_effort"] == "none"
    assert call["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;")


def test_excess_and_invalid_links_cannot_discard_valid_metadata() -> None:
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(
        dict(metadata(), related=[0, 99, 6, 6, 4, 1, 2, 3, 5, 7])
    )
    titles = [f"Orchid {n}" for n in range(1, 8)]
    result = enrich_note(
        "The Orchid pilot costs four pounds.", VaultIndex(titles=titles), ai, brief=True
    )
    assert not result.failed and result.tags == ["orchid"]
    assert result.related == ["Orchid 6", "Orchid 4", "Orchid 1", "Orchid 2", "Orchid 3"]
    ai.chat.completions.create.assert_called_once()
    fmt = ai.chat.completions.create.call_args.kwargs["response_format"]
    assert fmt["json_schema"]["schema"]["properties"]["related"]["maxItems"] == 5


def test_article_links_require_source_evidence_and_valid_ids() -> None:
    url = "https://example.org/article"
    page = "The Orchid ferry requires a booking for every passenger."
    titles = [
        "2026-09-20 15-01 Keep eight seats for volunteers",
        "2026-09-20 15-03 Orchid ferry timetable",
        "2026-09-20 15-07 The price for cakes",
    ]
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(
        dict(
            metadata(),
            source_type="article",
            related=[1, 2, 2, 3, 0, -1, 99, True, "1"],
            summary=[{"kind": "Fact", "source": "Guide", "text": "The Orchid ferry requires advance booking."}],
            tags=["ferry"],
        )
    )
    result = enrich_note(url, VaultIndex(titles=titles), ai, {url: page})
    assert result.related == [titles[1]]
    assert not result.failed
    call = ai.chat.completions.create.call_args.kwargs
    prompt = call["messages"][0]["content"]
    assert "2. Orchid ferry timetable" in prompt and "2026-09-20" not in prompt
    schema = call["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["related"]["items"]["type"] == "integer"


def test_missing_url_content_preserves_retryable_source() -> None:
    ai = MagicMock(spec=OpenAI)
    url = "https://example.org/unavailable"
    result = enrich_note(url, VaultIndex(), ai)
    assert result.failed and result.summary == url
    ai.chat.completions.create.assert_not_called()


async def test_wrapped_ocr_keeps_exact_text_and_brief_metadata(tmp_path: Path, monkeypatch) -> None:
    from tests.test_capture_queue import make_state

    state = make_state(tmp_path, monkeypatch)
    ai = MagicMock(spec=OpenAI)
    state.capture_client = ai
    raw = "The Orchid pilot costs\nfour pounds."
    ai.chat.completions.create.side_effect = [
        reply(raw),
        reply(dict(metadata(), related=[])),
        AssertionError("unexpected retry"),
    ]
    image = tmp_path / "test.jpg"
    image.write_bytes(b"photo")

    async def download(*args) -> Path:
        return image

    monkeypatch.setattr(bot, "_download_photo", download)
    msg = SimpleNamespace(photo=True, text=None, caption=None)
    path, _ = await bot._process_messages(state, [msg], forward_info={"from": "test"})
    content = path.read_text()
    assert raw in content and "#orchid" in content and "source-type: image" in content
    assert ai.chat.completions.create.call_args.kwargs["max_completion_tokens"] == 256


def test_capture_entities_use_the_selected_client() -> None:
    from engram.entities import extract_entities

    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(
        '[{"name":"Orchid","type":"project","observation":"Orchid costs four pounds."}]'
    )
    result = extract_entities(ai, "Orchid pilot", "Orchid costs four pounds.")
    assert len(result) == 1 and result[0].name == "Orchid"
    assert ai.chat.completions.create.call_args.kwargs["store"] is False


async def test_provider_selection_respects_private_capture(tmp_path: Path, monkeypatch) -> None:
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(dict(metadata(), related=[]))
    monkeypatch.setattr(bot, "OpenAI", lambda **kwargs: ai)
    monkeypatch.setattr(bot, "OpenAIEmbedder", lambda **kwargs: None)
    cfg = config.Config(
        "123:fake",
        "key",
        "test",
        {42},
        tmp_path / "vault",
        capture_provider="openai",
        private_folders=("Health",),
    )
    state = bot.BotState(cfg, state_dir=tmp_path / "state", anthropic=MagicMock())
    msg = update(client(), 1, "Private reminder.").message
    await bot._process_messages(state, [msg], forced_folder="Health")
    ai.chat.completions.create.assert_not_called()
    path, _ = await bot._process_messages(
        state, [], extra_text="The Orchid pilot costs four pounds."
    )
    ai.chat.completions.create.assert_called_once()
    state.anthropic.messages.create.assert_not_called()
    assert "Orchid pilot costs four pounds" in path.read_text()


@pytest.mark.parametrize("case", ["short", "truncated", "long", "large_vault"])
async def test_photo_metadata_reuse_requires_full_context(
    tmp_path: Path, monkeypatch, case: str
) -> None:
    from tests.test_capture_queue import make_state

    state = make_state(tmp_path, monkeypatch)
    state.config.capture_provider = "openai"
    ai = MagicMock(spec=OpenAI)
    state.capture_client = ai
    text = "The Orchid pilot costs\nfour pounds."
    brief = dict(metadata(), related=[1])
    combined = reply(dict(brief, text=text))
    responses = [combined]
    state.config.base_dir.mkdir(exist_ok=True)
    (state.config.base_dir / "Orchid launch.md").write_text("Pilot")
    state.refresh_vault()
    if case == "large_vault":
        state._vault_index.titles += [f"Other {i}" for i in range(35)]
        responses = [reply(text), reply(brief)]
    elif case == "truncated":
        responses = [reply({}, "length"), reply(text), reply(brief)]
    elif case == "long":
        text *= 12
        responses = [
            reply(dict(brief, text=text)),
            reply(dict(brief, summary=[{"kind": "Fact", "source": "Photo", "text": "All project details."}], tags=["orchid"], related=[])),
        ]
    create = ai.chat.completions.create
    create.side_effect = [*responses, AssertionError("unexpected call")]
    image = tmp_path / "test.jpg"
    image.write_bytes(b"photo")

    async def download(*args) -> Path:
        return image

    monkeypatch.setattr(bot, "_download_photo", download)
    msg = SimpleNamespace(photo=True, text=None, caption=None)
    path, _ = await bot._process_messages(
        state, [msg], token="single", forward_info={"from": "test"}
    )
    assert state.journal.operation("single")["source"] == text
    assert create.call_count == len(responses)
    assert all(call.kwargs["store"] is False for call in create.call_args_list)
    note = path.read_text()
    if case == "long":
        assert "All project details." in note
    else:
        assert text in note and "[[Orchid launch]]" in note and "#orchid" in note


@pytest.mark.parametrize(
    ("content", "reason", "expected"),
    [
        ('{"match":true}', "stop", True),
        ('{"match":false}', "stop", False),
        ('{"match":"yes"}', "stop", False),
        ('{"match":1}', "stop", False),
        ('{"match":true,"extra":1}', "stop", False),
        ('{"match":true}', "length", False),
        ("not json", "stop", False),
    ],
)
def test_openai_judge_requires_a_complete_boolean_and_limits_context(
    content: str, reason: str, expected: bool
) -> None:
    from engram.dedupe import _judge_match

    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(content, reason)
    result = _judge_match(ai, "title", "n" * 1200 + "NEW_TAIL", "p" * 1500 + "OLD_TAIL")
    assert result is expected
    call = ai.chat.completions.create.call_args.kwargs
    assert call["store"] is False and call["response_format"]["json_schema"]["strict"]
    message = call["messages"][-1]["content"]
    assert "p" * 1500 in message and "n" * 1200 in message
    assert "NEW_TAIL" not in message and "OLD_TAIL" not in message


async def test_openai_duplicate_check_protects_private_and_stale_candidates(
    tmp_path: Path, monkeypatch
) -> None:
    from engram.embeddings import NearestHit
    from tests.test_capture_queue import make_state

    state = make_state(tmp_path, monkeypatch)
    ai = MagicMock(spec=OpenAI)
    state.capture_client = ai
    ai.chat.completions.create.return_value = reply({"match": True})
    index = state._semantic_index
    index.embedder = MagicMock()
    index.ignore_dirs = ("Health",)
    vault = state.config.base_dir
    private = vault / "Health" / "Secret.md"
    private.parent.mkdir(parents=True)
    private.write_text("private medical note")
    public = vault / "Public.md"
    public.write_text("Orchid pilot cost four pounds.")
    (vault / "shortcut").symlink_to(private.parent, target_is_directory=True)
    hits = [NearestHit(p, 0.8) for p in (private, vault / "shortcut" / "Secret.md", public)]
    monkeypatch.setattr(index, "nearest", lambda *args, **kwargs: hits)
    result = await bot._duplicate(state, None, "The Orchid project needs four pounds.")
    assert result == public
    state.anthropic.messages.create.assert_not_called()
    assert ai.chat.completions.create.call_count == 1
    assert "private medical note" not in str(ai.chat.completions.create.call_args)
    ai.chat.completions.create.side_effect = OSError("service failure")
    assert await bot._duplicate(state, None, "New quote for Orchid.") is None


@pytest.mark.parametrize("changed", ["intact", "edited", "undone", "private", "folder_first"])
async def test_exact_repeats_are_local_suggestions_only(
    tmp_path: Path, monkeypatch, changed: str
) -> None:
    from tests.test_capture_queue import make_state

    state = make_state(tmp_path, monkeypatch)
    state._semantic_index.embedder = MagicMock()
    source = "The northbound ferry leaves at noon."
    path = state.config.base_dir / "Personal" / "Ferry.md"
    state.journal.save("old", 42, path, None, f"- {source}".encode(), source)
    if changed == "edited":
        path.write_text("a different journey")
    if changed == "undone":
        state.journal.undo(42, "old")
    if changed == "private":
        state.ignore_dirs = ("Personal",)
    if changed == "folder_first":
        state.config.folder_first = True
    lookup = MagicMock(return_value=None)
    monkeypatch.setattr(bot, "find_semantic_duplicate", lookup)
    result = await bot._duplicate(state, None, source)
    if changed == "intact":
        assert result == path
        lookup.assert_not_called()
    else:
        assert result is None
        lookup.assert_called_once()


@pytest.mark.parametrize(
    ("other", "match"),
    [
        ("Ferry leaves at noon. Fare is £4.", True),
        ("Ferry leaves at noon.\n\nFare is £4.", False),
        ("Ferry leaves at noon. Fare is £5.", False),
        ("Ferry leaves at noon? Fare is £4.", False),
    ],
)
def test_single_line_wrap_in_duplicate_suggestions(tmp_path: Path, other: str, match: bool) -> None:
    from engram.journal import Journal

    journal = Journal(None, tmp_path, "test")
    text = "Ferry leaves at noon.\nFare is £4."
    journal.save("photo", 42, tmp_path / "photo.md", None, text.encode(), text)
    assert (journal.recent_original(other) is not None) is match
    assert journal.operation("photo")["source"] == text


@pytest.mark.parametrize("duration", [None, 0, 61, 5])
def test_short_audio_falls_back_with_full_original_file(
    tmp_path: Path, duration: int | None
) -> None:
    from engram.whisper import transcribe

    ai = MagicMock(spec=OpenAI)
    path = tmp_path / "test.mp3"
    path.write_bytes(b"recording")
    calls = []

    def transcribe_file(model, file):
        calls.append((model, file.read()))
        if model == "gpt-4o-transcribe":
            return SimpleNamespace(text="")
        return SimpleNamespace(text="Recovered")

    ai.audio.transcriptions.create.side_effect = transcribe_file
    assert transcribe(path, "test", duration=duration, client=ai) == "Recovered"
    expected = [("whisper-1", b"recording")]
    if duration == 5:
        expected.insert(0, ("gpt-4o-transcribe", b"recording"))
    assert calls == expected


def test_rebuild_uses_capture_provider_only_for_the_judge(tmp_path: Path, monkeypatch) -> None:
    from engram import retro
    from engram.embeddings import NearestHit

    first = tmp_path / "Budget.md"
    second = tmp_path / "Orchid budget.md"
    first.write_text("The Orchid pilot costs four pounds.")
    second.write_text("Four pounds for the Orchid pilot.")
    index = MagicMock(enabled=True)
    index.nearest.return_value = [NearestHit(second, 0.8)]
    judge = MagicMock(spec=OpenAI)
    judge.chat.completions.create.return_value = reply({"match": True})
    merge = MagicMock(return_value="")
    monkeypatch.setattr(retro, "merge_note", merge)
    writer = MagicMock()
    assert retro.merge_duplicate_notes(tmp_path, index, writer, [first], judge_client=judge) == 0
    judge.chat.completions.create.assert_called_once()
    assert merge.call_args.args[0] is writer
    assert first.exists() and second.exists()


async def test_short_recording_reuses_capture_client_and_preserves_audio(
    tmp_path: Path, monkeypatch
) -> None:
    from datetime import timedelta

    from tests.test_capture_queue import make_state

    state = make_state(tmp_path, monkeypatch)
    state.config.openai_api_key = "fake"
    state.config.capture_provider = "openai"
    state.capture_client = MagicMock(spec=OpenAI)
    create = state.capture_client.audio.transcriptions.create
    create.side_effect = [OSError("service unavailable"), SimpleNamespace(text="Orchid pilot")]
    clip = tmp_path / "test.ogg"
    clip.write_bytes(b"recording")

    async def download(message) -> Path:
        return clip

    monkeypatch.setattr(bot, "_download_voice", download)
    voice = SimpleNamespace(duration=timedelta(seconds=5))
    msg = SimpleNamespace(voice=voice, audio=None, document=None, caption=None)
    capture = await bot._prepare(state, [msg], "test")
    assert capture.extra_text == "Orchid pilot"
    assert capture.pending_files[0].read_bytes() == b"recording"
    assert [c.kwargs["model"] for c in create.call_args_list] == ["gpt-4o-transcribe", "whisper-1"]


def test_capture_and_embeddings_share_transport_only(tmp_path: Path) -> None:
    cfg = config.Config(
        "123:fake", "key", "test", {42}, tmp_path / "vault", capture_provider="openai"
    )
    state = bot.BotState(cfg, state_dir=tmp_path / "state", anthropic=MagicMock())
    embedder = state._semantic_index.embedder
    assert embedder._client is not state.capture_client
    assert embedder._client._client is state.capture_client._client
