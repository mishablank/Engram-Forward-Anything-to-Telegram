"""Read-only X OAuth for bookmarks. Keep Engram's grant separate from xurl's grant."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx

from .journal import atomic_write, read_current

SCOPES = {"bookmark.read", "tweet.read", "users.read", "offline.access"}
CALLBACK = "http://localhost:8080/callback"
STORE = Path(os.environ.get("ENGRAM_X_STORE", Path.home() / ".engram" / "x-bookmarks"))
GRANT = STORE / "oauth.json"


def credentials() -> tuple[str, str]:
    """Read only the app settings from xurl 1.1's simple, unquoted YAML layout."""
    if "ENGRAM_X_STORE" in os.environ:
        path = Path(os.environ["CREDENTIALS_DIRECTORY"]) / "x-client.json"
        settings = json.loads(path.read_bytes())
        return settings["client_id"], settings["client_secret"]
    app = os.environ["ENGRAM_X_APP"]
    path = Path.home() / ".xurl"
    if path.is_symlink() or path.stat().st_mode & 0o077:
        raise ValueError("xurl configuration must be private")
    lines = path.read_text().splitlines()
    start = lines.index(f"    {app}:") + 1
    values = {}
    for line in lines[start:]:
        if not line.startswith("        "):
            break
        match = re.fullmatch(r"        (client_id|client_secret): ([\w=-]+)", line)
        if match:
            values[match[1]] = match[2]
    if len(values) != 2:
        raise ValueError("Missing xurl app configuration")
    return values["client_id"], values["client_secret"]


def request(client: httpx.Client, route: str, params: dict | None = None) -> dict:
    response = client.get("https://api.x.com/2/" + route, params=params)
    if not response.is_success:
        raise RuntimeError(
            f"X returned HTTP {response.status_code} on {route.split('/')[-1]}"
        )
    return response.json()


def exchange(fields: dict, before: bytes | None) -> dict:
    response = httpx.post(
        "https://api.x.com/2/oauth2/token",
        auth=credentials(),
        data=fields,
        timeout=25,
        trust_env=False,
    )
    if not response.is_success:
        raise RuntimeError(
            f"X OAuth returned HTTP {response.status_code}. Reconnect X."
        )
    grant = response.json()
    if set(grant.get("scope", "").split()) != SCOPES:
        raise ValueError("Unexpected X access scopes")
    if not grant.get("access_token") or not grant.get("refresh_token"):
        raise ValueError("Missing renewable X grant")
    grant["expires"] = int(time.time()) + int(grant["expires_in"])
    if fields["grant_type"] == "authorization_code":
        with _client(grant) as client:
            identify(client)
    atomic_write(GRANT, json.dumps(grant).encode(), before)
    return grant


def session() -> httpx.Client:
    raw = read_current(GRANT)
    if not raw or GRANT.stat().st_mode & 0o077:
        raise ValueError("Connect X first, using a private grant file")
    grant = json.loads(raw)
    if grant["expires"] < time.time() + 120:
        grant = exchange(
            {"grant_type": "refresh_token", "refresh_token": grant["refresh_token"]},
            raw,
        )
    if set(grant["scope"].split()) != SCOPES:
        raise ValueError("Unexpected X access scopes")
    return _client(grant)


def _client(grant: dict) -> httpx.Client:
    return httpx.Client(
        headers={"Authorization": "Bearer " + grant["access_token"]},
        timeout=25,
        trust_env=False,
        follow_redirects=False,
    )


def identify(client: httpx.Client) -> str:
    me = request(client, "users/me")["data"]
    if me["username"].casefold() != os.environ["ENGRAM_X_USER"].casefold():
        raise ValueError("Wrong X account. Reconnect with your personal account.")
    if not me["id"].isdigit():
        raise ValueError("Invalid X account identifier")
    return me["id"]


def login() -> None:
    os.umask(0o077)
    if STORE.resolve() != STORE:
        raise ValueError("Expected a local grant directory")
    STORE.mkdir(parents=True, exist_ok=True, mode=0o700)
    before = read_current(GRANT)
    state = secrets.token_urlsafe(32)
    verifier = secrets.token_urlsafe(48)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
    args = {
        "client_id": credentials()[0],
        "response_type": "code",
        "redirect_uri": CALLBACK,
        "scope": " ".join(sorted(SCOPES)),
        "state": state,
        "code_challenge_method": "S256",
        "code_challenge": challenge.decode().rstrip("="),
    }
    result = []

    class Callback(BaseHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            if self.headers.get("Host") != "localhost:8080":
                self.send_error(400)
                return
            url = urlsplit(self.path)
            if url.path == "/engram":
                self.send_response(302)
                self.send_header(
                    "Location", "https://x.com/i/oauth2/authorize?" + urlencode(args)
                )
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            query = parse_qs(url.query)
            if url.path != "/callback" or query.get("state") != [state]:
                self.send_error(404)
                return
            try:
                code = query.get("code", [""])[0]
                if not code:
                    raise ValueError("Authorization cancelled")
                exchange(
                    {
                        "grant_type": "authorization_code",
                        "code": code,
                        "redirect_uri": CALLBACK,
                        "code_verifier": verifier,
                    },
                    before,
                )
            except (
                ValueError,
                KeyError,
                RuntimeError,
                OSError,
                httpx.HTTPError,
            ) as exc:
                result.append(
                    str(exc) if type(exc) is RuntimeError else "X connection failed"
                )
                message = (
                    "X connection failed. Check your account and app settings in Codex."
                )
            else:
                result.append("ok")
                message = "Engram connected to your personal X account. You can close this tab."
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(message.encode())

    with HTTPServer(("127.0.0.1", 8080), Callback) as server:
        server.timeout = 4
        deadline = time.monotonic() + 1200
        print("Waiting for X approval at http://localhost:8080/engram", flush=True)
        while not result and time.monotonic() < deadline:
            server.handle_request()
    if result != ["ok"]:
        raise SystemExit(result[0] if result else "Authorization timed out")
    print("Personal account verified")


if __name__ == "__main__":
    login()
