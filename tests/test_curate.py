import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest

from engram import curate
from engram.config import Config
from engram.journal import Journal


def record_captures(cfg: Config, state: Path, when: datetime, *names: str) -> None:
    journal = Journal(state, cfg.base_dir, cfg.telegram_token.partition(":")[0])
    with journal.db:
        for name in names:
            journal.db.execute(
                "INSERT INTO operations VALUES (?,7,?,NULL,?,'saved',?,'',0)",
                (f"{name}-{when}", name, (cfg.base_dir / name).read_bytes(), when.timestamp()),
            )
    journal.db.close()


def sample(tmp_path: Path) -> Config:
    root = tmp_path / "vault"
    for folder in ("AI", "Answers", "Synthesis", "Private", "Raw/Notes", "Maintenance"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    for path in (
        "AI/One.md",
        "AI/Two.md",
        "Private/Secret.md",
        "Answers/Old.md",
        "Synthesis/Old.md",
    ):
        (root / path).write_text(f"# {path}\nSubject matter.\n#ai-agents\n")
    (root / "index.md").write_text("index")
    return Config(
        telegram_token="1:test",
        anthropic_api_key="",
        openai_api_key="test",
        allowed_user_ids={7},
        base_dir=root,
        categories=("AI",),
        private_folders=("Private",),
        capture_provider="openai",
    )


def test_review_updates_only_changed_topics_and_protects_edits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = sample(tmp_path)
    state = tmp_path / "state"
    clock = datetime(2027, 1, 1, 9, tzinfo=UTC)
    group = {"Agents": {"tags": ["ai-agents"], "question": "What changed?", "days": 7}}
    synth = Mock(
        return_value="# Agents\nDerived from sources\n\nA claim about two sources.\n\n## Open question\nWhy?"
    )
    monkeypatch.setattr(curate.wiki, "_synthesize", synth)
    first = curate.review(cfg, state, group, clock, Mock())
    assert first["sources"] == 2
    assert len(synth.call_args.args[2]) == 2
    page = cfg.base_dir / "Synthesis/Core - Agents.md"
    assert page.exists() and "A claim" in page.read_text()
    curate.review(cfg, state, group, clock + timedelta(days=8), Mock())
    assert synth.call_count == 1
    (cfg.base_dir / "AI/Two.md").write_text("Updated data. #ai-agents")
    curate.review(cfg, state, group, clock + timedelta(days=9), Mock())
    assert synth.call_count == 2
    page.write_text("Hand edited")
    (cfg.base_dir / "AI/One.md").write_text("New evidence. #ai-agents")
    result = curate.review(cfg, state, group, clock + timedelta(days=10), Mock())
    assert page.read_text() == "Hand edited"
    assert result["errors"]
    assert "Secret" not in result["digest"]


def test_digest_only_once_and_only_to_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = sample(tmp_path)
    state = tmp_path / "state"
    now = datetime(2027, 1, 4, 9, tzinfo=UTC)
    send = Mock()
    monkeypatch.setattr(curate, "send", send)
    curate.weekly(cfg, state, now - timedelta(minutes=1), "content")
    send.assert_not_called()
    curate.weekly(cfg, state, now, "content")
    curate.weekly(cfg, state, now + timedelta(days=1), "content")
    send.assert_called_once_with(cfg, 7, "content")
    cfg.allowed_user_ids.add(8)
    with pytest.raises(ValueError):
        curate.weekly(cfg, state, now + timedelta(days=7), "private")
    assert send.call_count == 1


def test_cloud_digest_keeps_vault_read_only_and_honors_offset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = sample(tmp_path)
    state = tmp_path / "state"
    folder = state / "curation"
    groups = {"Agents": {"tags": ["ai-agents"], "question": "What changed?", "days": 7}}
    start = datetime(2027, 1, 4, 8, tzinfo=UTC)
    curate.review(cfg, state, groups, start - timedelta(days=2), None)
    plan = {
        "owner": 7,
        "root": str(cfg.base_dir.resolve()),
        "first_digest": "2027-01-04T09:00:00+01:00",
        "topics": groups,
    }
    (folder / "plan.json").write_text(json.dumps(plan))
    (cfg.base_dir / "AI/Two.md").write_text("New finding. #ai-agents")
    record_captures(cfg, state, start - timedelta(days=2), "AI/Two.md")
    (cfg.base_dir / "Synthesis/Core - Agents.md").write_text("Updated on Mac")

    def snapshot() -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in cfg.base_dir.rglob("*") if p.is_file()}

    before = snapshot()
    send = Mock()
    clock = Mock(wraps=datetime)
    monkeypatch.setattr(curate, "datetime", clock)
    monkeypatch.setattr(curate, "complete", Mock(side_effect=TimeoutError()))
    monkeypatch.setattr(curate, "send", send)
    monkeypatch.setattr(curate, "load_config", lambda: cfg)
    monkeypatch.setenv("ENGRAM_STATE_DIR", str(state))
    monkeypatch.setattr("sys.argv", ["curate", "--digest-only"])
    clock.now.return_value = start
    curate.main()
    send.assert_not_called()
    monkeypatch.setattr("sys.argv", ["curate", "--digest-only", "--scheduled"])
    for due in (start, datetime(2027, 7, 5, 8, tzinfo=UTC)):
        clock.now.return_value = due - timedelta(seconds=1)
        count = send.call_count
        curate.main()
        assert send.call_count == count
        clock.now.return_value = due
        curate.main()
        clock.now.return_value = due + timedelta(minutes=15)
        curate.main()
        assert send.call_count == count + 1
    assert snapshot() == before
    assert send.call_args_list[0].args[:2] == (cfg, 7)
    body = send.call_args_list[0].args[2]
    assert "New finding" in body and "Secret" not in body
    assert "backup" not in body.lower()


def test_local_updates_remove_unsupported_claims_and_keep_source_history(tmp_path: Path) -> None:
    cfg = sample(tmp_path)
    state = tmp_path / "state"
    now = datetime(2027, 1, 4, 10, tzinfo=UTC)
    groups = {"Agents": {"tags": ["ai-agents"], "days": 7, "question": "What changed?"}}
    path = cfg.base_dir / "AI/One.md"
    first = "> Source: https://example.org/one\nOld finding. #ai-agents"
    path.write_text(first)
    result = curate.review(cfg, state, groups, now, None)
    page = cfg.base_dir / "Synthesis/Core - Agents.md"
    assert "Old finding." in page.read_text()
    assert "1 linked" in result["digest"]
    path.write_text(first.replace("Old finding.", "Fresh evidence."))
    update = curate.review(cfg, state, groups, now + timedelta(hours=1), None)
    assert "Fresh evidence." in page.read_text() and "Old finding." not in page.read_text()
    assert "1 revised" in update["digest"]
    assert len(list((cfg.base_dir / "Maintenance/Versions").rglob("*.md"))) == 1
    assert "Secret" not in update["digest"]
    previous = page.read_bytes()
    curate.review(cfg, state, groups, now + timedelta(days=8), None)
    assert page.read_bytes() == previous


def test_watch_only_explicit_repositories_still_in_source_notes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = datetime(2027, 1, 4, 9, tzinfo=UTC)
    get = Mock()
    get.return_value.json.return_value = {"sha": "a" * 40}
    monkeypatch.setattr(curate.httpx, "get", get)
    notes = {Path("AI/Doc.md"): "> Source: https://github.com/org/tool"}
    state = {}
    assert not curate.watch_sources(notes, [], state, now)
    get.assert_not_called()
    approved = ["org/tool", "org/private", "../secret", "invalid/path/extra"]
    assert not curate.watch_sources(notes, approved, state, now)
    assert not curate.watch_sources(notes, approved, state, now)
    assert get.call_count == 1
    assert get.call_args.args[0] == "https://api.github.com/repos/org/tool/readme"
    get.return_value.json.return_value = {"sha": "b" * 40}
    alerts = curate.watch_sources(notes, approved, state, now + timedelta(days=1))
    assert len(alerts) == 1 and "changed" in alerts[0]
    assert not curate.watch_sources({}, approved, state, now + timedelta(days=2))
    assert not state and get.call_count == 2


def test_private_message_transport(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cfg = sample(tmp_path)
    post = Mock()
    post.return_value.json.return_value = {"ok": True}
    monkeypatch.setattr(curate.httpx, "post", post)
    curate.send(cfg, 7, "Preview")
    request = post.call_args.kwargs["json"]
    assert request["chat_id"] == 7 and request["text"] == "Preview"
    assert request["link_preview_options"]["is_disabled"]
    with pytest.raises(ValueError):
        curate.send(cfg, 8, "no")
    assert post.call_count == 1


def test_only_keep_claims_with_their_original_quotes() -> None:
    path = Path("AI/One.md")
    quote = "> - [[AI/One|One]] · “Original statement.”"
    old = f"An accepted claim.\n\n> [!quote]- Evidence from 1 notes\n{quote}".encode()
    kept = curate.local_review(old, {path: "Original statement."}, set())
    assert "An accepted claim." in kept
    revised = curate.local_review(old, {path: "Replacement evidence."}, {str(path)})
    assert "An accepted claim." not in revised
    assert "Replacement evidence." in revised
