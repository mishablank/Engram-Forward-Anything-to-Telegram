import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from openai import OpenAI

from engram import entities, linker, merger, wiki
from engram.vault import VaultIndex
from tests.test_capture_queue import model_reply
from tests.test_openai_capture import metadata, reply


def point(kind: str, text: str, source: str = "Mira") -> dict:
    return {"kind": kind, "source": source, "text": text}


def capture(*items: dict) -> dict:
    return dict(
        metadata(),
        title="Search wins",
        summary=list(items),
        source_type="other",
        tags=["search"],
        related=[],
    )


def test_separate_editorial_test_and_capture_claims() -> None:
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(
        capture(
            point("Hypothesis", "Search may help with vague queries."),
            point("Fact", "The guide lists eight tools."),
            point("Opinion", "The interface feels clear."),
            point("Prediction", "More teams may adopt it next year."),
            point("Report", "A vendor claims the default can be disabled."),
        )
    )
    raw = "A guide\n\nhttps://example.org\n\nSuggested test · Disconnect the Mac. Check recovery."
    result = linker.enrich_note(raw, VaultIndex(), ai, {"https://example.org": "Guide"})
    assert result.title.startswith("Hypothesis")
    assert "**Fact** · Mira · The guide" in result.summary
    assert "**Opinion** · Mira" in result.summary
    assert "**Prediction** · Mira" in result.summary
    assert "**Report** · Mira" in result.summary
    assert result.summary.endswith(
        "**Proposal** · Capture suggestion · Disconnect the Mac. Check recovery."
    )
    request = ai.chat.completions.create.call_args.kwargs
    assert "Disconnect the Mac" not in request["messages"][-1]["content"]
    assert "just state the content directly" not in request["messages"][0]["content"]


@pytest.mark.parametrize(
    "bad",
    [
        point("Certain", "It works."),
        point("Fact", "It works.", ""),
        point("Opinion", "Test.\n- New fact."),
        "An untyped sentence.",
    ],
)
def test_bad_classification_keeps_input_for_review(bad: dict | str) -> None:
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(capture(bad))
    result = linker.enrich_note("Maybe it works.", VaultIndex(), ai)
    assert result.failed and result.summary == "Maybe it works."


def test_brief_retains_wording_and_intent() -> None:
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(dict(metadata(), kind="Prediction"))
    raw = "Orchid may cost four pounds next year."
    result = linker.enrich_note(raw, VaultIndex(), ai, brief=True)
    assert result.title.startswith("Prediction")
    assert result.summary == f"- **Prediction** · Captured text · {raw}"


def test_anthropic_redo_preserves_attribution() -> None:
    ai = MagicMock()
    ai.messages.create.return_value = model_reply(
        json.dumps(
            dict(
                capture(), summary="- **Opinion** · Alex · Building can feel like play."
            )
        )
    )
    result = linker.enrich_note("Alex on building", VaultIndex(), ai, redo=True)
    assert result.title.startswith("Opinion")
    assert result.summary.startswith("- **Opinion** · Alex")


BODY = "- **Hypothesis** · Mira · Search may help. No trial yet."
SECOND = "- **Prediction** · Lee · Adoption might increase in 2027."


@pytest.mark.parametrize("openai", [True, False])
def test_entity_cannot_rewrite_or_invent_observations(
    openai: bool, tmp_path: Path
) -> None:
    data = json.dumps(
        [
            {
                "name": "Search",
                "type": "concept",
                "claim": 1,
                "observation": "Search wins.",
            },
            {
                "name": "Junk",
                "type": "concept",
                "claim": 99,
                "observation": "Invented.",
            },
            {"name": "False", "type": "project", "claim": True},
        ]
    )
    if openai:
        ai = MagicMock(spec=OpenAI)
        ai.chat.completions.create.return_value = reply(data)
    else:
        ai = MagicMock()
        ai.messages.create.return_value = model_reply(data)
    found = entities.extract_entities(ai, "Test", BODY + "\n" + SECOND)
    assert len(found) == 1 and found[0].observation == BODY[2:]
    page = entities.upsert_entity_page(tmp_path, found[0], "Test")
    assert (BODY + " ([[Test]])") in page.read_text()
    assert "wins" not in entities._synthesize_lead(ai, "Search", [BODY[2:]])


def test_merge_uses_safe_append_for_typed_evidence() -> None:
    ai = MagicMock()
    ai.messages.create.return_value = model_reply("Search wins.")
    assert not merger.merge_note(ai, "Prior note", BODY)
    assert not merger.merge_note(ai, SECOND, "New input")
    ai.messages.create.assert_not_called()


def test_passages_keep_scope_and_links_together() -> None:
    body = BODY.replace("Search", "[[Concepts/Search|Search]]")
    assert wiki._passages(body + "\n" + SECOND) == {1: BODY[2:], 2: SECOND[2:]}


def test_synthesis_checks_kind_even_if_review_approves(monkeypatch) -> None:
    def claim(kind: str, text: str, i: int) -> dict:
        return {
            "kind": kind,
            "text": text,
            "conflict": False,
            "evidence": [{"id": i, "passage": 1}],
        }

    result = {
        "claims": [
            claim("Fact", "Search wins.", 1),
            claim("Prediction", "Lee expects more adoption in 2027.", 2),
            claim("Hypothesis", "Mira suggests search could help.", 1),
        ],
        "question": "Has this been tested?",
    }
    stub = MagicMock(
        side_effect=[json.dumps(result), json.dumps({"supported": [1, 2, 3]})]
    )
    monkeypatch.setattr(wiki, "complete", stub)
    page = wiki._synthesize(
        None, Path("Search.md"), {Path("a.md"): BODY, Path("b.md"): SECOND}, {}, {}
    )
    assert "Search wins" not in page
    assert "**Hypothesis** · Mira · Mira suggests" in page
    assert "**Prediction** · Lee · Lee expects" in page
    assert "No trial yet." in page
    assert "attribution" in stub.call_args.kwargs["system"].lower()


def test_wrapped_capture_is_one_attributed_passage() -> None:
    body = (
        "- **Opinion** · Captured text · Нравится скорость.\nНо точность не проверял."
    )
    expected = body[2:].replace("\n", " ")
    assert wiki._passages(body) == {1: expected}
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.return_value = reply(
        '[{"name":"Speed","type":"concept","claim":1}]'
    )
    assert entities.extract_entities(ai, "Speed", body)[0].observation == expected


def test_mixed_brief_is_split_into_individual_claims() -> None:
    ai = MagicMock(spec=OpenAI)
    ai.chat.completions.create.side_effect = [
        reply(dict(metadata(), kind="Mixed")),
        reply(
            capture(
                point("Fact", "The pilot started."), point("Prediction", "It may grow.")
            )
        ),
    ]
    note = linker.enrich_note(
        "The pilot started. It may grow.", VaultIndex(), ai, brief=True
    )
    assert "**Fact** · Mira" in note.summary and "**Prediction** · Mira" in note.summary


def test_explicit_test_only_never_becomes_result() -> None:
    ai = MagicMock(spec=OpenAI)
    note = linker.enrich_note(
        "Suggested test · Try the same queries.", VaultIndex(), ai
    )
    assert note.summary == "- **Proposal** · Capture suggestion · Try the same queries."
    ai.chat.completions.create.assert_not_called()


def test_weekly_source_check_cannot_verify_a_forecast_by_repetition(
    monkeypatch,
) -> None:
    from engram import insights

    live = "Lee predicts adoption may increase in 2027."
    response = {"id": 1, "verdict": "supported", "quote": live}
    monkeypatch.setattr(
        insights, "complete", MagicMock(return_value=json.dumps(response))
    )
    assert insights.compare(None, SECOND, live) == ("unclear", SECOND[2:], "")


def test_mixed_evidence_keeps_both_labels(monkeypatch) -> None:
    claim = {
        "kind": "Mixed",
        "text": "Mira proposes a hypothesis. Lee offers a forecast.",
        "conflict": False,
        "evidence": [{"id": 1, "passage": 1}, {"id": 2, "passage": 1}],
    }
    result = {"claims": [claim], "question": "How could we test this?"}
    monkeypatch.setattr(
        wiki,
        "complete",
        MagicMock(side_effect=[json.dumps(result), json.dumps({"supported": [1]})]),
    )
    page = wiki._synthesize(
        None, Path("Search.md"), {Path("a.md"): BODY, Path("b.md"): SECOND}, {}, {}
    )
    assert "**Hypothesis** · Mira / **Prediction** · Lee" in page


def test_headline_is_classified_separately_from_background() -> None:
    ai = MagicMock(spec=OpenAI)
    output = capture(
        point("Fact", "The study covers eight tools."),
        point("Hypothesis", "Search might help with vague queries."),
    )
    output["title_kind"] = "Hypothesis"
    ai.chat.completions.create.return_value = reply(output)
    note = linker.enrich_note("Does search help?", VaultIndex(), ai)
    assert note.title.startswith("Hypothesis · ")
    request = ai.chat.completions.create.call_args.kwargs
    assert (
        "title_kind" in request["response_format"]["json_schema"]["schema"]["required"]
    )


def test_mixed_legacy_comparison_does_not_attribute_both_clauses_to_one_person(
    monkeypatch,
) -> None:
    evidence = [{"id": 1, "passage": 1}, {"id": 2, "passage": 1}]
    comparison = {
        "kind": "Mixed",
        "text": "The manual lists a search tool. Mira hypothesizes it could help.",
        "conflict": False,
        "evidence": evidence,
    }
    promotion = dict(comparison, kind="Fact", text="Search wins.")
    result = {
        "claims": [comparison, promotion],
        "question": "Has anyone tested the hypothesis?",
    }
    monkeypatch.setattr(
        wiki,
        "complete",
        MagicMock(side_effect=[json.dumps(result), json.dumps({"supported": [1, 2]})]),
    )
    page = wiki._synthesize(
        None,
        Path("Search.md"),
        {
            Path("Manual.md"): "The manual lists a search tool.",
            Path("Mira.md"): BODY,
        },
        {},
        {},
    )
    assert "**Comparison** · The manual lists" in page
    assert "**Hypothesis** · Mira · The manual" not in page
    assert "Search wins" not in page
    assert BODY[2:] in page
