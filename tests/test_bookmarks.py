import io
import json
import sys
from pathlib import Path

import httpx
import pytest

from engram import bookmarks, x_auth
from engram.embeddings import _surface_text
from engram.vault import scan_vault

URL = "https://x.com/example/status/1234567890123456789"
ITEM = {
    "url": URL + "?s=20",
    "title": "Finding the right source",
    "summary": "The author describes retrieval errors.",
    "application": "Measure exact citations on ten questions.",
    "coverage": "preview",
    "related": "Projects/Engram",
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "Reading").mkdir()
    (tmp_path / "Projects").mkdir()
    (tmp_path / "Projects/Engram.md").write_text("# Engram")
    (tmp_path / "index.md").touch()
    (tmp_path / "Raw/Notes").mkdir(parents=True)
    return tmp_path


def test_idempotent_source_and_search(root: Path) -> None:
    assert bookmarks.publish(root, [ITEM], apply=False)["new"] == 1
    assert not list((root / "Reading").iterdir())
    result = bookmarks.publish(root, [ITEM, ITEM], apply=True)
    assert result["new"] == result["skipped"] == 1
    path = root / result["files"][0]
    assert scan_vault(root).find_by_url(URL) == path
    assert ITEM["summary"] in _surface_text(path)
    assert ITEM["application"] in _surface_text(path)
    assert "[[Projects/Engram|Engram]]" in path.read_text()
    assert "coverage: preview" in path.read_text()
    path.write_text(path.read_text() + "Manual edit")
    assert bookmarks.publish(root, [ITEM], apply=True)["new"] == 0
    assert path.read_text().endswith("Manual edit")


def test_existing_grouped_and_telegram_notes(root: Path) -> None:
    old = root / "Reading/History.md"
    for text in (
        f"---\nsource: x-bookmarks\nurls:\n  - {URL}\n---\n",
        "> Source: https://mobile.twitter.com/Example/status/1234567890123456789?s=1",
        "---\nurl: https://x.com/i/web/status/1234567890123456789\n---\n",
    ):
        old.write_text(text)
        assert bookmarks.publish(root, [ITEM], apply=True)["skipped"] == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"url": URL.replace("x.com", "x.com.attacker.invalid")},
        {"url": URL.replace("https://", "https://password@")},
        {"url": URL + "/../../other"},
        {"summary": "a\n---\nb"},
        {"summary": "![[unrelated]]"},
        {"application": "![image](https://tracker.invalid)"},
        {"coverage": "verified"},
        {"related": "../Outside"},
        {"related": "Projects/Unknown"},
    ],
)
def test_reject_bad_batch(root: Path, bad: dict) -> None:
    with pytest.raises(ValueError):
        bookmarks.publish(root, [ITEM, ITEM | bad], apply=True)
    assert not list((root / "Reading").iterdir())


def test_fail_closed_with_incomplete_replica(root: Path) -> None:
    (root / "Reading/.old.md.icloud").touch()
    with pytest.raises(ValueError):
        bookmarks.publish(root, [ITEM], apply=True)


def test_never_overwrite_manual_file(root: Path) -> None:
    path = root / bookmarks.publish(root, [ITEM], apply=False)["files"][0]
    path.write_text("Unrelated note")
    with pytest.raises(FileExistsError):
        bookmarks.publish(root, [ITEM], apply=True)
    assert path.read_text() == "Unrelated note"


def test_interrupt_and_resume(tmp_path: Path) -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/2/users/42/bookmarks"
        cursor = request.url.params.get("pagination_token")
        calls.append(cursor)
        if cursor and len(calls) == 2:
            return httpx.Response(429, json={"title": "Rate limited"})
        ids = ["1", "2"] if not cursor else ["2", "3", "4", "5", "6", "7"]
        return httpx.Response(
            200,
            json={
                "data": [{"id": key, "text": "test"} for key in ids],
                "meta": {"result_count": len(ids), "next_token": "page2"},
            },
        )

    seen = set("34567")
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(RuntimeError, match="429"):
            bookmarks.collect(client, "42", seen, tmp_path)
        assert len(bookmarks.pending(tmp_path, seen)) == 2
        result = bookmarks.collect(client, "42", seen, tmp_path)
        assert calls == [None, "page2", "page2"]
        assert not result["more"] and result["queued"] == 0
        assert not (tmp_path / "1.json").stat().st_mode & 0o077


def test_account_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENGRAM_X_USER", "personal")
    with (
        httpx.Client(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(
                    200, json={"data": {"id": "42", "username": "other"}}
                )
            )
        ) as client,
        pytest.raises(ValueError, match="Wrong X account"),
    ):
        x_auth.identify(client)


def test_refresh_replaces_only_with_read_grant(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grant = tmp_path / "oauth.json"
    monkeypatch.setattr(x_auth, "GRANT", grant)
    monkeypatch.setattr(x_auth, "credentials", lambda: ("app", "fake"))
    grant.write_text(json.dumps({"expires": 1, "refresh_token": "old"}))
    grant.chmod(0o600)
    new = {
        "scope": " ".join(x_auth.SCOPES),
        "expires_in": 300,
        "access_token": "mock",
        "refresh_token": "new",
    }

    def refresh(url: str, **kwargs: object) -> httpx.Response:
        assert url == "https://api.x.com/2/oauth2/token"
        assert kwargs["data"] == {"grant_type": "refresh_token", "refresh_token": "old"}
        return httpx.Response(200, json=new)

    monkeypatch.setattr(httpx, "post", refresh)
    with x_auth.session() as client:
        assert client.headers["Authorization"] == "Bearer mock"
    assert json.loads(grant.read_bytes())["refresh_token"] == "new"
    before = grant.read_bytes()
    new["scope"] += " tweet.write"
    with pytest.raises(ValueError, match="scopes"):
        x_auth.exchange({"grant_type": "refresh_token", "refresh_token": "old"}, before)
    assert grant.read_bytes() == before


@pytest.mark.parametrize(
    "text", ["Only the beginning…", "https://t.co/abc", "Preview… https://t.co/xyz"]
)
def test_require_queued_source_and_preserve_preview(
    root: Path, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    store = root / ".test-store"
    store.mkdir()
    monkeypatch.setattr(x_auth, "STORE", store)
    monkeypatch.setattr(sys, "argv", ["bookmarks", "apply", "--vault", str(root)])
    batch = json.dumps([ITEM | {"coverage": "post"}])
    monkeypatch.setattr(sys, "stdin", io.StringIO(batch))
    with pytest.raises(ValueError, match="queued"):
        bookmarks.main()
    row = {
        "id": "1234567890123456789",
        "text": text,
        "created_at": "2026-12-31T12:00:00Z",
    }
    (store / "1234567890123456789.json").write_text(
        json.dumps({"post": row, "url": URL})
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO(batch))
    bookmarks.main()
    content = next((root / "Reading").glob("*.md")).read_text()
    assert "posted: 2026-12-31" in content and "coverage: preview" in content
    assert not bookmarks.pending(store, bookmarks.known(root))


def test_wrong_account_login_preserves_saved_grant(tmp_path: Path, monkeypatch) -> None:
    grant = tmp_path / "oauth.json"
    before = b"old grant"
    grant.write_bytes(before)
    monkeypatch.setattr(x_auth, "GRANT", grant)
    monkeypatch.setenv("ENGRAM_X_USER", "personal")
    monkeypatch.setattr(x_auth, "credentials", lambda: ("app", "fake"))
    new = {
        "scope": " ".join(x_auth.SCOPES),
        "expires_in": 3600,
        "access_token": "new",
        "refresh_token": "mock",
    }
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: httpx.Response(200, json=new))

    def wrong_account(client: httpx.Client, route: str) -> dict:
        assert route == "users/me"
        assert client.headers["Authorization"] == "Bearer new"
        return {"data": {"id": "42", "username": "another"}}

    monkeypatch.setattr(x_auth, "request", wrong_account)
    with pytest.raises(ValueError, match="Wrong X account"):
        x_auth.exchange({"grant_type": "authorization_code"}, before)
    assert grant.read_bytes() == before
