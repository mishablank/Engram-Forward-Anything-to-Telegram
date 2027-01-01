"""Review personal X bookmarks in the local Engram vault."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from datetime import UTC, date, datetime
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values

from . import x_auth
from .bridge import _check_local
from .claims import bullet
from .journal import atomic_write, read_current
from .links import Links
from .vault import SEARCH_EXCLUDES, _extract_urls, excluded

HOST = re.compile(r"(?:(?:www|mobile)\.)?(?:x|twitter)\.com")
POST = re.compile(
    r"/([a-zA-Z0-9_]{1,15}|i/web)/status/([0-9]{1,20})(?:/(?:photo|video)/[0-9]+)?/?"
)


def review_stem(key: str) -> str:
    return f"X review {hashlib.sha256(key.encode()).hexdigest()[:16]}"


def post(url: str) -> tuple[str, str]:
    parts = urlsplit(url)
    match = POST.fullmatch(parts.path)
    if parts.scheme != "https" or not HOST.fullmatch(parts.netloc.lower()) or not match:
        raise ValueError("Expected an X post permalink")
    return match[2], f"https://x.com/{match[1]}/status/{match[2]}"


def known(root: Path) -> set[str]:
    _check_local(root)
    ids = set()
    for path in root.rglob("*.md"):
        if excluded(path, root, (*SEARCH_EXCLUDES, "Synthesis", "Answers")):
            continue
        for url in _extract_urls(path.read_text()):
            try:
                ids.add(post(url)[0])
            except ValueError:
                continue
    return ids


def plain(text: str, limit: int) -> str:
    if not isinstance(text, str) or not 0 < len(text.strip()) <= limit:
        raise ValueError("Missing or overlong review field")
    if re.search(r"[\x00-\x1f\[\]<>\\#|^*\x60]|://|\u202e", text):
        raise ValueError("Review fields must be plain text")
    return text.strip().replace("\u2014", "–")


def publish(root: Path, items: list[dict], *, apply: bool) -> dict:
    ids = known(root)
    links = Links(root)
    notes = {}
    for item in items:
        key, url = post(item["url"])
        title = plain(item["title"], 100)
        summary = plain(item["summary"], 850)
        application = plain(item["application"], 500)
        coverage = item["coverage"]
        if coverage not in ("preview", "post"):
            raise ValueError("Label the source as post or preview")
        related = ""
        if item.get("related"):
            target = links.resolve(item["related"])
            if target is None or not (ref := links.reference(target, full=True)):
                raise ValueError("Unknown or ambiguous related note")
            related = f"\n\nRelated to [[{ref}]]."
        if key in ids:
            continue
        ids.add(key)
        today = datetime.now(UTC).astimezone().date().isoformat()
        path = root / "Reading" / f"X bookmark {key}.md"
        if path.exists():
            raise FileExistsError(path)
        author = url.split("/")[3]
        source = "X post" if author == "i" else f"@{author}"
        posted = item.get("posted")
        when = f"posted: {date.fromisoformat(posted)}\n" if posted else ""
        notes[path] = (
            f"---\ntype: reading\nsource: x-bookmarks\ncreated: {today}\n{when}"
            f"coverage: {coverage}\nurls:\n  - {url}\ntags: [x-bookmarks, reading]\n"
            f"ai-first: true\n---\n# {title}\n\n"
            f"{bullet('Report', source + ' ' + coverage, summary)}\n"
            f"{bullet('Proposal', 'Bookmark review', application)}\n"
            f"> Source: {url}{related}\n"
        )
    if apply:
        for path, text in notes.items():
            atomic_write(path, text.encode(), None)
    return {
        "new": len(notes),
        "skipped": len(items) - len(notes),
        "files": [str(p.relative_to(root)) for p in notes],
    }


def collect(
    client: httpx.Client,
    user: str,
    ids: set[str],
    store: Path,
    *,
    public_only: bool = False,
    page_size: int = 25,
) -> dict:
    """Checkpoint pages only after their unseen posts are safely queued."""
    cursor = store / "cursor.json"
    before = read_current(cursor)
    token = json.loads(before)["next"] if before else None
    queued = scanned = run = protected = 0
    for _ in range(4):
        params = {"max_results": page_size, "tweet.fields": "created_at,author_id,article"}
        if public_only:
            params["tweet.fields"] += ",note_tweet,possibly_sensitive"
            params.update({"expansions": "author_id", "user.fields": "protected"})
        if token:
            params["pagination_token"] = token
        page = x_auth.request(client, f"users/{user}/bookmarks", params)
        if "result_count" not in page.get("meta", {}):
            raise ValueError(
                "Incomplete bookmark response. Check X access before retrying."
            )
        rows = page.get("data", [])
        authors = {
            u["id"]: u.get("protected")
            for u in page.get("includes", {}).get("users", [])
        }
        for row in rows:
            key = row["id"]
            if not re.fullmatch(r"[0-9]{1,20}", key):
                raise ValueError("Invalid X identifier")
            scanned += 1
            file = store / f"{key}.json"
            run = run + 1 if key in ids or (public_only and file.is_file()) else 0
            if key not in ids and not file.exists():
                record = {"url": f"https://x.com/i/web/status/{key}", "post": row}
                if public_only:
                    record["public"] = authors.get(row.get("author_id")) is False
                    protected += int(not record["public"])
                atomic_write(
                    file, json.dumps(record, ensure_ascii=False).encode(), None
                )
                queued += 1
        # Preserve every returned post even if an expansion or another row failed.
        # Keep the cursor on this page until X supplies a complete response.
        if page.get("errors") or len(rows) != page["meta"]["result_count"]:
            raise ValueError("Incomplete X page")
        token = page["meta"].get("next_token")
        if run >= 5 or not token:
            token = None
        after = json.dumps({"next": token}).encode()
        atomic_write(cursor, after, before)
        before = after
        if not token:
            break
    result = {"read": scanned, "queued": queued, "more": bool(token)}
    if public_only:
        result["protected"] = protected
    return result


def pending(store: Path, ids: set[str]) -> dict[str, dict]:
    records = {}
    for path in sorted(store.glob("*.json")):
        if not path.stem.isdigit() or path.stem in ids or path.is_symlink():
            continue
        entry = json.loads(path.read_text())
        if post(entry["url"])[0] != path.stem or entry["post"]["id"] != path.stem:
            raise ValueError("Inconsistent queued bookmark")
        records[path.stem] = entry
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("status", "fetch", "pending", "check", "apply")
    )
    parser.add_argument("--vault", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.vault or Path(dotenv_values(".env")["BASE_DIR"]).expanduser()
    store = x_auth.STORE
    if store.resolve() != store:
        raise ValueError("Expected a local queue")
    store.mkdir(mode=0o700, parents=True, exist_ok=True)
    ids = known(root)
    if args.command == "fetch":
        with x_auth.session() as client:
            result = collect(client, x_auth.identify(client), ids, store)
    elif args.command == "status":
        result = {
            "known": len(ids),
            "pending": len(pending(store, ids)),
            "grant_saved": x_auth.GRANT.is_file(),
        }
    elif args.command == "pending":
        result = list(pending(store, ids).values())[:10]
    else:
        items = json.load(sys.stdin)
        queue = pending(store, ids)
        for item in items:
            key, url = post(item["url"])
            if key in ids:
                continue
            if key not in queue or queue[key]["url"] != url:
                raise ValueError("Only queued X sources can be published")
            original = queue[key]["post"]
            item["posted"] = original["created_at"][:10]
            body = re.sub(r"https?://\S+", "", original["text"]).strip()
            if original.get("article") or not body or body.endswith(("…", "...")):
                item["coverage"] = "preview"
        result = publish(root, items, apply=args.command == "apply")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
