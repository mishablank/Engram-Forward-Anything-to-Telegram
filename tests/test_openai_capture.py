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
    assert result.summary == f"- {raw}" and result.tags == ["orchid"]
    assert result.related == ["Orchid transport"]
    call = ai.chat.completions.create.call_args.kwargs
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
    good = dict(metadata(), related=[], source_type="article", summary=sentences, tags=["orchid"])
    bad = dict(good, summary=sentences.copy())
    if problem == "repeat":
        bad["summary"][3] = "PILOT COST!"
    if problem == "short":
        bad["summary"].pop()
    if problem == "embed":
        bad["summary"][3] = "![[malicious]]"
    wrong = reply(
        "{" if problem == "invalid" else bad, "length" if problem == "truncated" else "stop"
    )
    ai = MagicMock(spec=OpenAI)
    create = ai.chat.completions.create
    create.side_effect = [wrong, reply(good), wrong, wrong]
    result = enrich_note(url, VaultIndex(), ai, {url: page})
    assert result.summary.splitlines() == [f"- {s}" for s in sentences]
    assert create.call_count == 2
    for call in create.call_args_list:
        assert call.kwargs["store"] is False and page in call.kwargs["messages"][-1]["content"]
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
    state._vault_index.titles = ["Orchid launch"]
    if case == "large_vault":
        state._vault_index.titles += [f"Other {i}" for i in range(35)]
        responses = [reply(text), reply(brief)]
    elif case == "truncated":
        responses = [reply({}, "length"), reply(text), reply(brief)]
    elif case == "long":
        text *= 12
        responses = [
            reply(dict(brief, text=text)),
            reply(dict(brief, summary=["All project details."], tags=["orchid"], related=[])),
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
