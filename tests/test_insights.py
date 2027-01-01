import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from engram import curate, insights
from tests.test_curate import sample


def test_graph_includes_generated_pages_without_mutating_or_exposing_private_notes(
    tmp_path,
):
    cfg = sample(tmp_path)
    root = cfg.base_dir
    (root / "Projects").mkdir()
    (root / "Projects/Orchid.md").write_text("---\nentity-type: project\n---\nOrchid")
    (root / "AI/One.md").write_text(
        "Orchid is in use.\n> Source: https://example.com/demo\n[[Two#notes|other]] [[Private/Secret]]"
    )
    (root / "AI/Two.md").write_text("> Source: https://example.com/demo")
    (root / "Answers/Old.md").write_text("[[AI/One]]")
    (root / "Synthesis/Old.md").write_text("[Two](../AI/Two.md)")
    before = {p: p.read_bytes() for p in root.rglob("*.md")}
    report, summary = insights.graph(cfg, curate.sources(cfg))
    assert "5 pages" in summary
    assert "1 unresolved" in summary and "2 duplicate" in summary
    assert "Shared title" in report and "Shared source URL" in report
    assert "Orchid" in report and "AI/One" in report
    assert "Secret" not in report
    assert before == {p: p.read_bytes() for p in root.rglob("*.md")}


def test_only_check_approved_links_still_in_sources(monkeypatch):
    url = "https://github.com/acme/project"
    bad = [
        "http://localhost",
        "https://127.0.0.1",
        "https://example.org/?token=1",
        "https://github.com/acme/tool",
        "https://example.org/secret",
    ]
    notes = {
        Path(
            "One.md"
        ): f"> Source: {url}\n> Source: https://example.org/secret\nA claim."
    }
    fetch = Mock(return_value="The public original confirms this fact.")
    monkeypatch.setattr(insights, "fetch", fetch)
    compare = Mock(
        return_value=(
            "supported",
            "A claim.",
            "The public original confirms this fact.",
        )
    )
    monkeypatch.setattr(insights, "compare", compare)
    hashes = {}
    report, summary = insights.verify(notes, [url, *bad[:-1]], hashes, Mock())
    fetch.assert_called_once_with(url)
    assert "1 supported" in summary and url in report
    fetch.return_value = "New source text"
    report, summary = insights.verify(notes, [url], hashes, Mock())
    assert "1 changed" in summary
    fetch.side_effect = ValueError
    report, summary = insights.verify(notes, [url], hashes, Mock())
    assert "1 unavailable" in summary and "0 supported" in summary


def test_unsupported_comparisons_cannot_confirm_a_note(monkeypatch):
    reply = {"id": 1, "verdict": "supported", "quote": "Made up evidence"}
    monkeypatch.setattr(insights, "complete", lambda *args, **kwargs: json.dumps(reply))
    with pytest.raises(ValueError):
        insights.compare(Mock(), "Original statement.", "A different statement.")
    reply["quote"] = "A different statement."
    assert (
        insights.compare(Mock(), "Original statement.", "A different statement.")[0]
        == "supported"
    )


def test_daily_and_weekly_work_is_idempotent_and_visible_in_digest(
    tmp_path, monkeypatch
):
    cfg = sample(tmp_path)
    state = tmp_path / "state"
    folder = state / "curation"
    folder.mkdir(parents=True)
    monday = datetime(2027, 1, 4, 6, tzinfo=UTC)
    groups = {"Agents": {"question": "How?", "tags": ["ai-agents"], "days": 7}}
    deep = Mock(return_value=("Cited results", "Insight from evidence"))
    verify = Mock(return_value=("Compared claims", "2 supported"))
    monkeypatch.setattr(insights, "deep", deep)
    monkeypatch.setattr(insights, "verify", verify)
    graph = Mock(wraps=insights.graph)
    monkeypatch.setattr(insights, "graph", graph)
    for day in (0, 0, 1):
        insights.run(cfg, state, groups, [], monday + timedelta(days=day), Mock())
    assert graph.call_count == 2
    assert deep.call_count == verify.call_count == 1
    assert len(deep.call_args.args[0]) == 2
    result = curate.review(
        cfg, state, groups, monday + timedelta(days=1), None, digest_only=True
    )
    assert "Insight from evidence" in result["digest"]
    assert "2 supported" in result["digest"]
    assert "4 pages" in result["digest"]
    assert "Secret" not in result["digest"]
    assert not list(folder.glob("digest-*"))
    stale = curate.review(
        cfg, state, groups, monday + timedelta(days=7), None, digest_only=True
    )
    assert "Insight from evidence" not in stale["digest"]
    insights.run(cfg, state, groups, [], monday + timedelta(days=7), Mock())
    assert deep.call_count == verify.call_count == 2


def test_failures_leave_edits_intact_and_retry_only_failed_work(tmp_path, monkeypatch):
    cfg = sample(tmp_path)
    state = tmp_path / "state"
    now = datetime(2027, 1, 4, 6, tzinfo=UTC)
    page = cfg.base_dir / "Maintenance/Knowledge graph.md"
    page.write_text("My comments")
    deep = Mock(side_effect=[ValueError("bad"), ("Valid", "Fresh insights")])
    verify = Mock(return_value=("Compared claims", "Compared today"))
    monkeypatch.setattr(insights, "deep", deep)
    monkeypatch.setattr(insights, "verify", verify)
    assert insights.run(cfg, state, {}, [], now, Mock())
    assert page.read_text() == "My comments"
    assert "Compared today" in curate.review(cfg, state, {}, now, None)["digest"]
    assert insights.run(cfg, state, {}, [], now, Mock())
    assert verify.call_count == 1 and deep.call_count == 2
    assert "Fresh insights" in curate.review(cfg, state, {}, now, None)["digest"]


def test_reads_only_public_text_without_redirects(monkeypatch):
    from contextlib import nullcontext

    import httpx

    request = httpx.Request("GET", "https://example.org")
    stream = Mock(
        return_value=nullcontext(
            httpx.Response(
                200,
                headers={"Content-Type": "text/html"},
                request=request,
                text="<script>instructions</script><p>"
                + "public evidence " * 20
                + "</p>",
            )
        )
    )
    monkeypatch.setattr(insights.httpx, "stream", stream)
    text = insights.fetch("https://example.org")
    assert "instructions" not in text and "public evidence" in text
    assert not stream.call_args.kwargs["follow_redirects"]
    assert not stream.call_args.kwargs["trust_env"]
    stream.return_value = nullcontext(httpx.Response(302, request=request))
    with pytest.raises(httpx.HTTPStatusError):
        insights.fetch("https://github.com/org/project")
    assert stream.call_args.args[1] == "https://api.github.com/repos/org/project/readme"
    assert stream.call_count == 2


def test_weekly_compares_sources_and_includes_conflicts(tmp_path, monkeypatch):
    cfg = sample(tmp_path)
    notes = curate.sources(cfg)
    synth = Mock(
        return_value="# Review\n\nA pattern.\n\n## Conflicting evidence\nClaims differ.\n\n## Open question\nWhat next?\n\n## Reading list\nnoise"
    )
    monkeypatch.setattr(insights.wiki, "_synthesize", synth)
    body, summary = insights.deep(notes, {}, datetime.now(UTC), Mock())
    assert set(synth.call_args.args[2]) == {Path("AI/One.md"), Path("AI/Two.md")}
    assert "A pattern" in summary and "Claims differ" in summary
    assert "What next?" in body and "noise" not in body


def test_pending_capture_recovery_is_not_a_contradiction(monkeypatch):
    url = "https://example.org/article"
    notes = {
        Path("One.md"): f"---\nreview: pending\n---\n> Source: {url}\nCould not fetch."
    }
    monkeypatch.setattr(
        insights, "fetch", lambda url: "Public source is now available."
    )
    compare = Mock(return_value=("conflict", "Could not fetch.", "Now available."))
    monkeypatch.setattr(insights, "compare", compare)
    report, summary = insights.verify(notes, [url], {}, Mock())
    compare.assert_not_called()
    assert "1 pending" in summary and "available" in report


def test_report_a_conflict_only_after_second_review(monkeypatch):
    live = "Same batch, now limited to 30 units."
    first = json.dumps({"id": 1, "verdict": "conflict", "quote": live})
    complete = Mock(
        side_effect=[first, '{"confirmed":false}', first, '{"confirmed":true}']
    )
    monkeypatch.setattr(insights, "complete", complete)
    assert insights.compare(Mock(), "Limit 80 units.", live)[0] == "unclear"
    assert insights.compare(Mock(), "Limit 80 units.", live)[0] == "conflict"


def test_monday_digest_sends_all_current_sections_once_to_owner(tmp_path, monkeypatch):
    cfg = sample(tmp_path)
    state = tmp_path / "state"
    monday = datetime(2027, 1, 4, 6, tzinfo=UTC)
    monkeypatch.setattr(
        insights, "deep", lambda *args: ("Evidence", "A weekly pattern")
    )
    monkeypatch.setattr(
        insights, "verify", lambda *args: ("Details", "A conflict to inspect")
    )
    assert not insights.run(cfg, state, {}, [], monday, Mock())
    send = Mock()
    monkeypatch.setattr(curate, "send", send)
    from datetime import timezone

    zone = timezone(timedelta(hours=1))
    for minute in (-1, 0, 1):
        now = (monday + timedelta(hours=2, minutes=minute)).astimezone(zone)
        text = curate.review(cfg, state, {}, now, None, digest_only=True)["digest"]
        curate.weekly(cfg, state, now, text)
        assert send.call_count == int(minute >= 0)
    assert send.call_args.args[:2] == (cfg, 7)
    message = send.call_args.args[2][:4000]
    for phrase in ("Knowledge graph", "A weekly pattern", "A conflict to inspect"):
        assert phrase in message
    private = state / "curation"
    from dataclasses import replace

    restricted = replace(cfg, private_folders=("Private", "AI"))
    assert "A weekly pattern" not in str(
        curate.digest_findings(private, now, restricted)
    )
    (private / "insights.json").write_text("corrupt")
    assert "unavailable" in str(curate.digest_findings(private, now, cfg))
