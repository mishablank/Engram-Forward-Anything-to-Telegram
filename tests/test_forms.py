from pathlib import Path

import pytest

from engram import bot, forms, inbox
from engram.linker import Enrichment
from tests.test_capture_queue import make_state

OWNER = "me@example.org"
SHEET = "abcd" * 10
HEAD = ["Timestamp", "Email Address", "Link or text", "Why save this?"]
URL = "https://docs.python.org/3/library/pathlib.html"
ROW = [45678.25, OWNER, URL, "Compare Path and os.path."]


def test_only_verified_response_layout_and_owner(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    with pytest.raises(ValueError):
        forms.stage(state.journal, SHEET, OWNER, [HEAD[::-1], ROW])
    bad = [
        [1, "other@example.org", URL],
        [1, OWNER, ""],
        [1, OWNER, "file:///tmp/private"],
    ]
    assert forms.stage(state.journal, SHEET, OWNER, [HEAD, *bad, ROW, ROW]) == (1, 3)
    assert forms.stage(state.journal, SHEET, OWNER, [HEAD, ROW]) == (0, 0)


@pytest.mark.parametrize(
    "value",
    [
        "https://127.0.0.1/",
        "http://169.254.169.254/",
        "https://[::1]/",
        "https://user:secret@example.org/",
        "https://intranet/",
        "https://host.internal/x",
        "https://example.org/?X-Amz-Signature=abc",
        "https://example.org/?access_token=oops",
        "https://team.slack.com/archives/123",
        "https://drive.google.com/file/d/private",
        "https://example.org:9443/",
        "https://example.org/link#access_token=example",
    ],
)
def test_reject_sensitive_or_nonpublic_urls(value: str) -> None:
    with pytest.raises(ValueError):
        forms.validate(value)


async def test_retry_and_idempotence(tmp_path: Path, monkeypatch) -> None:
    state = make_state(tmp_path, monkeypatch)
    rows = [HEAD, ROW]
    forms.stage(state.journal, SHEET, OWNER, rows)
    calls = []

    def enrich(raw: str, *args, **kw) -> Enrichment:
        calls.append(raw)
        if len(calls) == 1:
            raise RuntimeError("transient")
        return Enrichment(
            "Paths",
            "- **Report** · Documentation · Use Path.",
            [],
            [],
            "AI",
            confidence="high",
        )

    monkeypatch.setattr(bot, "enrich_note", enrich)
    monkeypatch.setattr(forms, "public_pages", lambda urls: {URL: "Use Path."})
    monkeypatch.setattr(bot, "find_semantic_duplicate", lambda *_: None)
    assert await forms.drain(state) == 0
    assert await forms.drain(state) == 1
    assert forms.stage(state.journal, SHEET, OWNER, rows) == (0, 0)
    assert await forms.drain(state) == 0
    assert calls == [URL + "\n\nCompare Path and os.path."] * 2
    path = state.vault_index().find_by_url(URL)
    assert path and "source: google-form" in path.read_text()
    assert not inbox.is_pending(path.read_text())
    assert OWNER not in path.read_text()
    assert (
        state.journal.db.execute("select count(*) from operations").fetchone()[0] == 1
    )


def test_response_sheet_only(monkeypatch) -> None:
    from unittest.mock import Mock

    from google.auth.transport import requests
    from google.oauth2 import service_account

    creds = Mock()
    auth = Mock()
    monkeypatch.setattr(service_account.Credentials, "from_service_account_file", creds)
    monkeypatch.setattr(requests, "AuthorizedSession", auth)
    auth.return_value.get.return_value.status_code = 200
    auth.return_value.get.return_value.json.return_value = {"values": [HEAD]}
    reader = forms.Reader(SHEET, Path("private"))
    assert reader.read() == [HEAD]
    assert creds.call_args.kwargs["scopes"] == [
        "https://www.googleapis.com/auth/spreadsheets.readonly"
    ]
    assert (
        auth.return_value.get.call_args.args[0]
        == f"https://sheets.googleapis.com/v4/spreadsheets/{SHEET}/values/A:D"
    )
    assert not auth.return_value.get.call_args.kwargs["allow_redirects"]
    with pytest.raises(ValueError):
        forms.Reader("../not-a-sheet", Path("private"))


@pytest.mark.parametrize("edit", ["none", "before", "during"])
async def test_recover_form_only_if_unmodified(
    tmp_path: Path, monkeypatch, edit: str
) -> None:
    state = make_state(tmp_path, monkeypatch)
    forms.stage(state.journal, SHEET, OWNER, [HEAD, ROW])
    monkeypatch.setattr(forms, "public_pages", lambda urls: {URL: "Use Path."})
    failed = Enrichment("Captured link", "", [], [], failed=True)
    monkeypatch.setattr(bot, "enrich_note", lambda *a, **kw: failed)
    assert await forms.drain(state) == 1
    path = state.vault_index().find_by_url(URL)
    original = path.read_bytes()
    assert inbox.is_pending(path.read_text())
    attempts = []

    def enrich(*args, **kw) -> Enrichment:
        attempts.append(True)
        if edit == "during":
            path.write_text("My changes")
        return Enrichment(
            "Paths",
            "- **Report** · Documentation · Use Path.",
            [],
            [],
            "AI",
            confidence="high",
        )

    due = {}
    await forms.recover(state, due, now=10**10)
    assert path.read_bytes() == original
    monkeypatch.setattr(bot, "enrich_note", enrich)
    if edit == "before":
        path.write_text("My changes")
    await forms.recover(state, due, now=10**10 + 60)
    assert not attempts
    await forms.recover(state, due, now=10**10 + 3600)
    await forms.recover(state, {}, now=10**10 + 7200)
    assert len(list(state.config.base_dir.rglob("*.md"))) == 1
    if edit == "none":
        assert len(attempts) == 1
        assert not inbox.is_pending(path.read_text())
        assert "source: google-form" in path.read_text()
        assert ROW[3] in path.read_text()
        assert "Use Path." in path.read_text()
    else:
        assert path.read_text() == "My changes"
        assert len(attempts) == int(edit == "during")


async def test_form_search_during_openai_outage(tmp_path: Path, monkeypatch) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from openai import OpenAIError

    state = make_state(tmp_path, monkeypatch)
    forms.stage(state.journal, SHEET, OWNER, [HEAD, ROW])
    monkeypatch.setattr(forms, "public_pages", lambda urls: {URL: "Use Path."})
    failed = Enrichment("Captured link", "", [], [], failed=True)
    monkeypatch.setattr(bot, "enrich_note", lambda *a, **kw: failed)
    assert await forms.drain(state) == 1
    private = state.config.base_dir / "Personal"
    private.mkdir(exist_ok=True)
    (private / "Private result.md").write_text("Compare Path and os.path.")
    state._semantic_index.ignore_dirs += ("Personal",)
    state._semantic_index.embedder = Mock()
    nearest = Mock(side_effect=OpenAIError("Quota exhausted"))
    monkeypatch.setattr(state._semantic_index, "nearest", nearest)
    chat = SimpleNamespace(type="private", send_message=AsyncMock())
    update = SimpleNamespace(effective_user=SimpleNamespace(id=42), effective_chat=chat)
    await bot.make_handlers(state)[5](update, SimpleNamespace(args=["Compare", "Path"]))
    nearest.assert_called_once()
    message = chat.send_message.await_args.args[0]
    assert "Captured link" in message
    assert "Private result" not in message
