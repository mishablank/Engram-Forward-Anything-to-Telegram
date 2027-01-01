from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from openai import OpenAI

from engram import curate, linker
from engram.vault import VaultIndex
from tests.test_curate import sample
from tests.test_openai_capture import metadata, reply


@pytest.mark.parametrize("photo", [False, True])
def test_grounded_brief_can_infer_ai_topic(tmp_path: Path, photo: bool) -> None:
    ai = MagicMock(spec=OpenAI)
    raw = "Use Claude Code to draft threads for X."
    data = dict(
        metadata(),
        folder="AI",
        title=raw,
        related=[],
        tags="claude-code x invented",
        ai_topic="ai-social-media",
        ai_secondary="none",
    )
    ai.chat.completions.create.return_value = reply(
        dict(data, text=raw) if photo else data
    )
    if photo:
        path = tmp_path / "example.jpg"
        path.write_bytes(b"jpeg")
        _, result = linker.photo_note(path, VaultIndex(), ai, ("AI",))
    else:
        result = linker.enrich_note(raw, VaultIndex(), ai, brief=True)
    assert result and result.tags == ["ai-social-media", "claude-code", "x"]
    assert raw in result.summary
    call = ai.chat.completions.create.call_args.kwargs
    schema = call["response_format"]["json_schema"]["schema"]
    assert "harness" in schema["properties"]["ai_topic"]["enum"]
    assert "ai_secondary" in schema["required"]
    assert "ai-social-media" in call["messages"][0]["content"]


def test_engineering_topic_and_secondary_precede_tool_tags() -> None:
    ai = MagicMock(spec=OpenAI)
    data = dict(
        metadata(),
        folder="Other",
        related=[],
        source_type="article",
        title="Test portable agent skills",
        title_kind="Fact",
        ai_topic="harness",
        ai_secondary="ai-knowledge",
        tags=["ai-tools", "codex", "claude-code", "ai-industry", "skills"],
        summary=[{"kind": "Fact", "source": "Guide", "text": "Test reusable skills."}],
    )
    ai.chat.completions.create.return_value = reply(data)
    result = linker.enrich_note("Test reusable skills.", VaultIndex(), ai)
    assert result.folder == "Other"
    assert result.tags == [
        "ai-engineering",
        "harness",
        "ai-knowledge",
        "codex",
        "claude-code",
    ]
    assert ai.chat.completions.create.call_count == 1
    assert "harness" in linker._system_prompt(("AI",), article=True)


def test_ai_reviews_require_exact_tags_and_focus_on_the_question(
    tmp_path: Path, monkeypatch
) -> None:
    cfg = sample(tmp_path)
    spec = {
        "tags": ["ai-engineering"],
        "detail": "harness",
        "days": 7,
        "question": "How can I improve my harness?",
    }
    notes = {
        Path("AI/One.md"): "One observation.\n#ai-engineering #harness",
        Path("AI/Two.md"): "A social workflow.\n#ai-social-media #claude-code",
        Path("Other/Three.md"): "More evidence.\n#ai-engineering #harness",
        Path("Other/Four.md"): "Equipment.\n#harness",
        Path("AI/Five.md"): "Workflow.\n#ai-engineering #coding-workflow",
    }
    for path, text in notes.items():
        (cfg.base_dir / path).parent.mkdir(exist_ok=True)
        (cfg.base_dir / path).write_text(text)
    synth = Mock(return_value="# Harness\n\nReviewed claim.")
    monkeypatch.setattr(curate.wiki, "_synthesize", synth)
    for _ in range(2):
        result = curate.review(
            cfg, tmp_path / "state", {"Harness": spec}, datetime.now(UTC), Mock()
        )
        assert not result["errors"]
    synth.assert_called_once()
    assert set(synth.call_args.args[2]) == {Path("AI/One.md"), Path("Other/Three.md")}
    assert synth.call_args.kwargs["question"] == spec["question"]


def test_topic_priority_and_deduplication() -> None:
    from engram.ai_topics import classify_tags

    assert classify_tags(
        {"ai_topic": "none", "ai_secondary": "harness"},
        ["infrastructure", "ai-social-media"],
        5,
    ) == ["infrastructure"]
    assert classify_tags(
        {"ai_topic": "coding-workflow", "ai_secondary": "harness"},
        ["ai-agents", "codex", "codex"],
        5,
    ) == ["ai-engineering", "coding-workflow", "codex"]
    assert classify_tags(
        {"ai_topic": "ai-product-design", "ai_secondary": "ai-social-media"},
        ["brik"],
        5,
    ) == ["ai-product-design", "ai-social-media", "brik"]


def test_weekly_review_includes_the_relevant_ai_questions(monkeypatch) -> None:
    from engram import insights

    groups = {
        "Harness": {
            "tags": ["ai-engineering"],
            "detail": "harness",
            "question": "Which hooks?",
        },
        "Social": {"tags": ["ai-social-media"], "question": "Which formats?"},
    }
    notes = {
        Path("One.md"): "Configure hooks.\n#ai-engineering #harness",
        Path("Two.md"): "Compare hooks.\n#ai-social-media",
    }
    synth = Mock(return_value="# Review\n\nA claim.")
    monkeypatch.setattr(curate.wiki, "_synthesize", synth)
    insights.deep(notes, groups, datetime.now(UTC), Mock())
    assert synth.call_args.args[3] == {
        Path("One.md"): {"Harness": "Which hooks?"},
        Path("Two.md"): {"Social": "Which formats?"},
    }
