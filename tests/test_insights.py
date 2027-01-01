import json
import re
from datetime import UTC, datetime, timedelta
from html import unescape
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from engram import curate, insights
from tests.test_curate import record_captures, sample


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
    deep = Mock(return_value=(
        ("Insight from evidence\n\n> [!quote]- Evidence from 2 notes\n"
        "> - [[AI/One|One]] · “Subject matter.”\n"
        "> - [[AI/Two|Two]] · “Subject matter.”"),
        "Insight from evidence",
    ))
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
    record_captures(cfg, state, monday - timedelta(days=2), "AI/One.md", "AI/Two.md")
    result = curate.review(
        cfg, state, groups, monday + timedelta(days=1), None, digest_only=True
    )
    assert "Subject matter." in result["digest"] and "Insight from evidence" not in result["digest"]
    assert "One.md" in result["digest"] and "Two.md" in result["digest"]
    assert "One</a>" not in result["digest"] and "Two</a>" not in result["digest"]
    assert "contradict" not in result["digest"].lower()
    assert "2 supported" not in result["digest"]
    assert "4 pages" not in result["digest"]
    assert "2 supported" in (folder / "insights.json").read_text()
    assert "Secret" not in result["digest"]
    assert not list(folder.glob("digest-*"))
    stale = curate.review(
        cfg, state, groups, monday + timedelta(days=7), None, digest_only=True
    )
    assert "No new" in stale["digest"] and "One.md" not in stale["digest"]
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
    assert all(call.kwargs["reasoning_effort"] == "medium" for call in complete.call_args_list)


def test_monday_digest_sends_brief_once_to_owner(tmp_path, monkeypatch):
    cfg = sample(tmp_path)
    (cfg.base_dir / "AI/Two.md").write_text("Subject matter.\n> Source: https://example.org\n")
    state = tmp_path / "state"
    monday = datetime(2027, 1, 4, 6, tzinfo=UTC)
    monkeypatch.setattr(
        insights, "deep", lambda *args: (
            ("A weekly pattern\n\n> [!quote]- Evidence from 2 notes\n"
            "> - [[AI/One|One]] · “Subject matter.”\n"
            "> - [[AI/Two|Two]] · “Subject matter.”"), "A weekly pattern"
        )
    )
    monkeypatch.setattr(
        insights, "verify", lambda *args: (
            "- [[AI/Two|Two]] · https://example.org\n  - conflict · Saved claim\n  - Current text · “Updated text”",
            "1 possible conflict · 0 changed pages\nCheck example.org · Saved claim"
        )
    )
    assert not insights.run(cfg, state, {}, [], monday, Mock())
    record_captures(cfg, state, monday - timedelta(days=1), "AI/One.md", "AI/Two.md")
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
    for phrase in ("Subject matter.", "example.org", "One thing to try this week"):
        assert phrase in message
    assert "Two.md" in message.split("Possible contradiction")[1].split("One thing to try")[0]
    assert message.count("One thing to try this week") == 1 and "today" not in message
    assert "Knowledge graph" not in message
    assert "changed pages" not in message
    private = state / "curation"
    from dataclasses import replace

    restricted = replace(cfg, private_folders=("Private", "AI"))
    assert "A weekly pattern" not in str(
        curate.digest_findings(private, now, restricted)
    )
    (private / "insights.json").write_text("corrupt")
    assert not curate.digest_findings(private, now, cfg)


def test_weekly_citations_must_still_match_eligible_originals(tmp_path: Path) -> None:
    cfg = sample(tmp_path)
    now = datetime(2027, 1, 4, 8, tzinfo=UTC)
    title = "Weekly synthesis"
    rel = Path("Maintenance/Weekly synthesis.md")
    body = (
        "# Weekly synthesis\n\nChecked 2027-01-04 (UTC)\n\n"
        "Private claim\n\n> [!quote]- Evidence from 2 notes\n"
        "> - [[Private/Secret|Secret]] · “Subject matter.”\n"
        "> - [[AI/One|One]] · “Subject matter.”\n\n"
        "## Conflicting evidence\nThey disagree.\n\n> [!quote]- Evidence from 2 notes\n"
        "> - [[AI/One|One]] · “Subject matter.”\n"
        "> - [[AI/Two|Two]] · “Subject matter.”"
    )
    curate.publish(cfg.base_dir, rel, body, None)
    notes = curate.sources(cfg)
    def evidence() -> tuple | None:
        return curate.digest_conflict(cfg, now, {title: "Private claim"}, notes)
    assert evidence() == ("They disagree.", [Path("AI/One.md"), Path("AI/Two.md")])
    notes[Path("AI/One.md")] = "Changed."
    assert evidence() is None
    (cfg.base_dir / rel).write_text(body)
    notes = curate.sources(cfg)
    assert evidence() is None


def test_opener_uses_only_the_fragment_for_vault_and_path() -> None:
    path = Path("AI/One + two & #3 (é).md")
    link = curate.note_link("A & B", path, "Q&A")
    url = urlsplit(unescape(re.search(r'href="([^"]+)"', link)[1]))
    assert url.scheme == "https" and url.netloc == "mishablank.github.io"
    assert url.path == "/open-in-obsidian/" and not url.query
    assert parse_qs(url.fragment) == {"vault": ["A & B"], "file": [path.as_posix()]}


def test_weekly_window_uses_saved_time_and_only_current_eligible_passages(tmp_path):
    import sqlite3
    from datetime import timezone

    cfg = sample(tmp_path)
    state = tmp_path / "state"
    now = datetime(2027, 1, 5, 12, tzinfo=timezone(timedelta(hours=1)))
    start, end = curate.previous_week(now)
    assert start.isoformat() == "2026-12-28T00:00:00+01:00"
    assert end.isoformat() == "2027-01-04T00:00:00+01:00"
    for name in ("Late", "Early", "Pending", "Edited", "Deleted", "Undone", "Other"):
        (cfg.base_dir / f"AI/{name}.md").write_text(f"{name} claim.")
    (cfg.base_dir / "AI/Pending.md").write_text("---\nreview: pending\n---\nUnverified claim.")
    (cfg.base_dir / "AI/Two.md").write_text("An older claim.\nA new detail.")
    record_captures(cfg, state, start - timedelta(seconds=1), "AI/Early.md")
    record_captures(cfg, state, start, "AI/One.md", "AI/Pending.md", "AI/Edited.md",
                    "AI/Deleted.md", "AI/Undone.md", "AI/Other.md", "Private/Secret.md")
    record_captures(cfg, state, end - timedelta(seconds=1), "AI/Two.md")
    record_captures(cfg, state, end, "AI/Late.md")
    with sqlite3.connect(state / "captures.sqlite3") as db:
        db.execute("UPDATE operations SET before=? WHERE path='AI/Two.md'", (b"An older claim.",))
        db.execute("UPDATE operations SET status='undone' WHERE path='AI/Undone.md'")
        db.execute("UPDATE operations SET chat=8 WHERE path='AI/Other.md'")
    (cfg.base_dir / "AI/Deleted.md").unlink()
    (cfg.base_dir / "AI/Edited.md").write_text("Newer edit.")
    metadata = "---\ncreated: 2026-12-31T02:00:03\nsource: telegram\n---\n"
    (cfg.base_dir / "AI/Capture.md").write_text(metadata + "Earlier wording.")
    record_captures(cfg, state, end - timedelta(days=2), "AI/Capture.md")
    (cfg.base_dir / "AI/Capture.md").rename(cfg.base_dir / "AI/Renamed.md")
    (cfg.base_dir / "AI/Renamed.md").write_text(metadata + "Corrected wording.")
    notes = curate.weekly_captures(cfg, state, curate.sources(cfg), start, end)
    assert notes == {
        Path("AI/One.md"): "Subject matter.", Path("AI/Two.md"): "A new detail.",
        Path("AI/Renamed.md"): "Corrected wording.",
    }


def test_three_lesson_brief_ranks_all_sources_and_links_each_choice(monkeypatch):
    start, end = curate.previous_week(datetime(2027, 1, 4, 8, tzinfo=UTC))
    notes = {
        Path("Tools/Note.md"): "Note stores files.",
        Path("Tools/Unrelated.md"): "Another idea.",
        Path("AI/Saved & tested.md"): "A saved workflow is portable.",
        Path("Tools/Réplay.md"): "Réplay tests a workflow.",
    }
    draft = {
        "lesson1": "*Réplay* can test a saved workflow.",
        "lesson2": "*Saved & tested* makes it portable.",
        "lesson3": "*Note* keeps my files in one place.",
        "connection": "Note can keep the steps I want to check with Réplay.",
        "action": "Try one saved checklist on your next receipt.",
    }
    ranking = {"lesson1": 4, "lesson2": 3, "lesson3": 1}
    editor = Mock(side_effect=[json.dumps(ranking), json.dumps(draft)])
    monkeypatch.setattr(curate, "complete", editor)
    brief = curate.brief(start, end, "2brain", notes, None, Mock())
    assert all(call.kwargs["reasoning_effort"] == "medium" for call in editor.call_args_list)
    visible = unescape(re.sub(r"<[^>]+>", "", brief))
    assert "28 Dec" in visible and "3 Jan" in visible
    assert "Another idea." in editor.call_args_list[0].args[1] and "Unrelated" not in brief
    assert "Another idea." not in editor.call_args.args[1]
    assert json.loads(editor.call_args.args[1])["lesson1"]["excerpt"] == "Réplay tests a workflow."
    assert "R%C3%A9play.md" in brief and "Réplay</a> can test" in brief
    assert "Saved%20%26%20tested.md" in brief and "Saved &amp; tested</a> makes" in brief
    assert 'Note.md">Note</a> keeps' in brief and "Note</a> can keep" in brief
    assert visible.count("One thing to try this week") == 1
    assert visible.endswith(draft["action"]) and draft["connection"] in visible
    assert len(visible.split()) < 110 and "contradict" not in visible.lower()
    assert len(re.findall(r"^[123]\. ", visible, re.MULTILINE)) == 3
    for bad in (4, 5, True):
        editor.side_effect = [json.dumps(dict(ranking, lesson2=bad))]
        result = curate.brief(start, end, "2brain", notes, None, Mock())
        assert draft["connection"] not in result and "bad.invalid" not in result
    editor.side_effect = [json.dumps(ranking), json.dumps(dict(draft, lesson2="Visit https://bad.invalid"))]
    assert "bad.invalid" not in curate.brief(start, end, "2brain", notes, None, Mock())
    editor.side_effect = [json.dumps(ranking), json.dumps(dict(draft, action="Try it next week."))]
    assert "next week" not in curate.brief(start, end, "2brain", notes, None, Mock())


def test_short_weeks_never_borrow_unrelated_lessons(monkeypatch):
    start, end = curate.previous_week(datetime(2027, 1, 4, 8, tzinfo=UTC))
    editor = Mock(side_effect=TimeoutError())
    monkeypatch.setattr(curate, "complete", editor)
    empty = curate.brief(start, end, "2brain", {}, None, Mock())
    assert "No new" in empty and "<a " not in empty
    editor.assert_not_called()
    one = curate.brief(start, end, "2brain", {Path("AI/One.md"): "Original lesson."}, None, Mock())
    assert "One.md" in one and "2. " not in one and "How they connect" not in one
    assert "Original lesson." in one and one.count("One thing to try this week") == 1
