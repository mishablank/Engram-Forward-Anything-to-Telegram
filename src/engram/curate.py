"""Maintain a source-backed reading list and a private weekly digest."""

import argparse
import fcntl
import json
import os
import re
from datetime import datetime, timedelta
from pathlib import Path

import httpx
from openai import OpenAI, OpenAIError

from . import wiki
from .config import Config, load_config
from .embeddings import SemanticIndex
from .journal import Conflict, atomic_write, read_current
from .vault import (
    SEARCH_EXCLUDES,
    _extract_tags,
    _extract_urls,
    _strip_frontmatter,
    excluded,
    is_available,
)


def sources(cfg: Config) -> dict[Path, str]:
    root = cfg.base_dir
    if not (root / "index.md").is_file() or not (root / "Raw/Notes").is_dir():
        raise ValueError("Missing wiki")
    result = {}
    for p in sorted(root.rglob("*.md")):
        if excluded(p, root, (*SEARCH_EXCLUDES, *cfg.private_folders, "Synthesis", "Answers")):
            continue
        if not is_available(p):
            raise ValueError("Partial vault")
        body = wiki._checked(root, p).read_text()
        if not re.search(r"^entity-type: \w+", body, re.MULTILINE):
            result[p.relative_to(root)] = body
    if not result:
        raise ValueError("No source notes")
    return result


def select(notes: dict[Path, str], spec: dict) -> dict[Path, str]:
    tags = set(spec["tags"])
    return {
        p: t
        for p, t in notes.items()
        if tags.intersection(_extract_tags(t))
        or any(word.casefold() in p.stem.casefold() for word in spec.get("titles", []))
    }


def publish(root: Path, relative: Path, text: str, expected: bytes | None) -> None:
    path = wiki._checked(root, root / relative)
    body = (text.rstrip() + "\n").encode()
    data = body + b"\n<!-- curator " + wiki._hash(body).encode() + b" -->\n"
    if expected == data:
        return
    if expected is not None:
        before, sep, mark = expected.rpartition(b"\n<!-- curator ")
        if not sep or mark != wiki._hash(before).encode() + b" -->\n":
            raise Conflict
        history = wiki._checked(
            root, root / "Maintenance/Versions" / relative.stem / (wiki._hash(expected) + ".md")
        )
        if not history.exists():
            atomic_write(history, expected, None)
    atomic_write(path, data, expected)


def local_review(previous: bytes | None, inputs: dict[Path, str], changed: set[str]) -> str:
    quotes = {}
    for path, text in inputs.items():
        excerpts = []
        for sentence in wiki._passages(text).values():
            if sentence.startswith("#"):
                continue
            safe = re.sub(r"([\[\]<>])", r"\\\1", sentence.replace("\u2014", "–"))
            excerpts.append(f"> - {wiki._link(path)} · “{safe}”")
        quotes[path] = excerpts
    valid = {q for parts in quotes.values() for q in parts}
    retained = []
    if previous:
        old = previous.decode().partition("## Reading list")[0]
        blocks = old.split("\n\n")
        for i, block in enumerate(blocks):
            if not i or not block.startswith("> [!quote]- Evidence"):
                continue
            refs = {s for s in block.splitlines() if s.startswith("> - ")}
            if refs and refs.issubset(valid):
                retained.append(blocks[i - 1] + "\n\n" + block)
    # Never silently present a new excerpt as a verified inference.
    ordered = sorted(inputs, key=lambda p: (str(p) not in changed, p))
    excerpts = [quotes[p][0] for p in ordered if quotes[p]]
    sections = ["## Source excerpts for review", "\n".join(excerpts)]
    if retained:
        sections.extend(["## Previously reviewed claims with matching evidence", *retained])
    return "\n\n".join(sections)


def short_finding(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("> - "):
            line = line.partition(" · “")[2].removesuffix("”")
        if line and not line.startswith(("#", ">")):
            if len(line) <= 390:
                return line
            return line[:385].rsplit(" ", 1)[0] + "…"
    return "Review the linked source notes."


def watch_sources(
    notes: dict[Path, str], approved: list[str], state: dict, now: datetime
) -> list[str]:
    """Check only approved public GitHub README revisions, never fetch arbitrary vault links."""
    eligible = {
        url.removeprefix("https://github.com/").rstrip("/")
        for text in notes.values()
        for url in _extract_urls(text)
        if re.fullmatch(
            r"https://github\.com/[a-zA-Z0-9][a-zA-Z0-9-]*/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*/?", url
        )
    }.intersection(approved)
    for key in state.keys() - eligible:
        del state[key]
    alerts = []
    for repo in sorted(eligible):
        item = state.setdefault(repo, {})
        if now.timestamp() >= item.get("next", 0):
            try:
                response = httpx.get(
                    f"https://api.github.com/repos/{repo}/readme",
                    timeout=8,
                    follow_redirects=False,
                    trust_env=False,
                )
                response.raise_for_status()
                sha = response.json()["sha"]
                if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{40,64}", sha):
                    raise ValueError
                if item.get("revision", sha) != sha:
                    item["changed"] = now.timestamp()
                item.update(revision=sha, offline=False, next=now.timestamp() + 86400)
            except (httpx.HTTPError, ValueError, KeyError, TypeError):
                item.update(offline=True, next=now.timestamp() + 21600)
        if item.get("offline"):
            alerts.append(f"{repo} · unavailable")
        elif item.get("changed", 0) > now.timestamp() - 7 * 86400:
            alerts.append(f"{repo} · README changed, verify the saved claims")
    return alerts


def digest_findings(folder: Path, now: datetime, cfg: Config) -> list[str]:
    path = folder / "insights.json"
    if not path.exists():
        return []
    try:
        ledger = json.loads(read_current(path) or b"{}")
        if ledger.get("scope") != wiki._hash(wiki._json(list(cfg.private_folders))):
            return ["Review settings changed. Waiting for fresh findings."]
        lines = []
        day = now.date()
        monday = day - timedelta(days=day.weekday())
        for title in ("Knowledge graph", "Weekly synthesis", "External verification"):
            item = ledger.get(title, {})
            expected = day if title == "Knowledge graph" else monday
            summary = "No current result. Check the review job."
            if item.get("period") == expected.isoformat():
                summary = item["summary"][:650]
            lines.extend(["", title, summary])
        return [*lines, "Full reports in 2brain → Maintenance."]
    except (OSError, Conflict, AttributeError, TypeError, ValueError, KeyError):
        return ["Review results unavailable. Check the review job."]


def review(
    cfg: Config,
    state: Path,
    groups: dict,
    now: datetime,
    client: OpenAI | None,
    approved: list[str] | None = None,
    *,
    digest_only: bool = False,
) -> dict:
    root = cfg.base_dir
    folder = state / "curation"
    ledger = folder / "ledger.json"
    prev = read_current(ledger)
    data = json.loads(prev) if prev else {}
    notes = sources(cfg)
    watch = data.setdefault("watch", {})
    alerts = watch_sources(notes, approved or [], watch, now)
    date = now.date().isoformat()
    checksums = {str(p): wiki._hash(t.encode()) for p, t in notes.items()}
    prior = data.get("sources", checksums)
    revised = {key for key in checksums if checksums[key] != prior.get(key)}
    events = data.get("events", [])
    if prior != checksums:
        events.append(
            {
                "day": date,
                "at": now.timestamp(),
                "added": len(checksums.keys() - prior.keys()),
                "revised": sum(prior[k] != checksums[k] for k in prior.keys() & checksums.keys()),
                "removed": len(prior.keys() - checksums.keys()),
            }
        )
    data["sources"] = checksums
    status = data.setdefault("topics", {})
    errors = []
    covered = set()
    board = [
        "# Core topics",
        "Each review compares saved sources. A review date does not certify that a website is still current.",
    ]
    for title, spec in groups.items():
        if not re.fullmatch(r"[\w &(),+-]+", title):
            raise ValueError("Invalid topic")
        inputs = select(notes, spec)
        covered.update(inputs)
        rel = Path("Synthesis") / f"Core - {title}.md"
        page = wiki._checked(root, root / rel)
        if excluded(page, root, cfg.private_folders):
            continue
        meta = status.setdefault(title, {})
        fingerprint = wiki._hash(wiki._json([spec, {str(p): checksums[str(p)] for p in inputs}]))
        old = read_current(page)
        changed = meta.get("fingerprint") != fingerprint or (old is None and not digest_only)
        due = meta.get("next", "") <= date
        link = wiki._link(rel) if old else title
        if len(inputs) < 2:
            if digest_only:
                meta.clear()
            elif old:
                try:
                    publish(root, rel, f"# {title}\n\nInsufficient current evidence.", old)
                    meta.clear()
                except Conflict:
                    errors.append(title)
            board.append(f"- {title} · {len(inputs)} sources · needs more evidence")
            continue
        if not digest_only and old and meta.get("hash") and wiki._hash(old) != meta["hash"]:
            errors.append(title)
            board.append(f"- {link} · hand edited, review before updating")
            continue
        if changed and meta.get("failed") == fingerprint and meta.get("retry", 0) > now.timestamp():
            errors.append(title)
        elif changed or due:
            try:
                if changed:
                    clean = {
                        p: wiki.RELATED_BLOCK_RE.sub("", _strip_frontmatter(t)).strip()
                        for p, t in inputs.items()
                    }
                    if client is None:
                        analysis = local_review(None if digest_only else old, clean, revised)
                    else:
                        review_text = wiki._synthesize(client, Path(title + ".md"), clean, {}, {})
                        analysis = review_text.split("\n\n", 1)[1]
                    if any(read_current(root / p) != text.encode() for p, text in inputs.items()):
                        raise Conflict
                    body = [
                        f"# {title}",
                        spec["question"],
                        f"Evidence updated {date} · {len(inputs)} source notes",
                        analysis,
                        "## Reading list\n" + "\n".join("- " + wiki._link(p) for p in inputs),
                    ]
                    if not digest_only:
                        publish(root, rel, "\n\n".join(body), old)
                        meta["hash"] = wiki._hash(page.read_bytes())
                    meta.update(fingerprint=fingerprint, finding=short_finding(analysis))
                    link = wiki._link(rel)
                    events.append(
                        {"day": date, "at": now.timestamp(), "topic": title, "first": old is None}
                    )
                meta.update(last=date, next=(now + timedelta(days=spec["days"])).date().isoformat())
                meta.pop("failed", None)
                meta.pop("retry", None)
            except (
                Conflict,
                OSError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                OpenAIError,
            ) as error:
                print("Review deferred", title, type(error).__name__, flush=True)
                meta.update(failed=fingerprint, retry=now.timestamp() + 6 * 3600)
                errors.append(title)
        if not digest_only and title not in errors and old and not changed:
            meta["finding"] = short_finding(old.decode().split("\n\n", 3)[-1])
        action = "needs review" if title in errors else "next " + meta["next"]
        board.append(
            f"- {link} · {len(inputs)} sources · checked {meta.get('last', 'never')} · {action}"
        )
    stale = [p for p in notes if wiki._old(notes[p])]
    pending = [p for p in notes if re.search(r"^review: pending", notes[p], re.MULTILINE)]
    linked = {p for p, t in notes.items() if _extract_urls(t)}
    index = SemanticIndex(
        root,
        None,
        ignore_dirs=(*SEARCH_EXCLUDES, *cfg.private_folders),
        db_path=state / "reading.db",
    )
    if not digest_only:
        index.refresh_passages()
    originals = index._originals({str(p) for p in linked})
    missing = {
        p
        for p in linked
        if not any(
            s.partition("\n")[0].rstrip("/") in _extract_urls(notes[p])
            and s.partition("\n")[2].strip()
            for s in originals.get(str(p), [])
        )
    }
    priority = sorted(
        missing, key=lambda p: (p not in pending, p not in covered, p not in stale, p)
    )
    backlog = sorted(
        (p for p in stale if p in covered and p in linked), key=lambda p: (p not in missing, p)
    )
    start = ((now.date().toordinal() - 1) // 7 * 3) % max(len(backlog), 1)
    queue = (backlog[start:] + backlog[:start])[:3]
    board.extend(
        [
            "## Priority checks",
            f"{len(stale)} sources older than 180 days. {len(pending)} pending captures.",
            *["- " + wiki._link(p) for p in pending],
            "## Public source monitoring",
            f"{len(watch)} approved GitHub repositories checked daily."
            if watch
            else "Checking saved notes and their local archives only.",
            *["- " + a for a in alerts],
            "## This week · recheck these originals",
            *["- " + wiki._link(p) for p in queue],
            "## Missing a verified local article copy",
            *(
                ["[[Maintenance/Recovered sources|Recovered text, dates and media]]"]
                if (root / "Maintenance/Recovered sources.md").is_file()
                else []
            ),
            f"{len(linked)} linked sources · {len(missing)} without a verified article. The Mac journal may predate cloud captures.",
            *["- " + wiki._link(p) for p in priority],
            "## Older sources used in core pages",
            *["- " + wiki._link(p) for p in stale if p in covered],
            "## Outside the current topics",
            *["- " + wiki._link(p) for p in notes if p not in covered],
        ]
    )
    last = max(
        (
            record.stat().st_mtime
            for record in folder.glob("digest-*.json")
            if json.loads(record.read_bytes()).get("status") == "sent"
        ),
        default=0,
    )
    cutoff = last or (now - timedelta(days=7)).timestamp()
    events = [
        e
        for e in events
        if e.get("at", datetime.fromisoformat(e["day"]).astimezone().timestamp()) > cutoff
    ]
    data["events"] = events
    summary = [
        f"2brain · Week ending {date}",
        f"{sum(e.get('added', 0) for e in events)} new sources · {sum(e.get('revised', 0) for e in events)} revised · {sum(e.get('removed', 0) for e in events)} removed",
        f"{len(notes)} sources · {len(covered)} covered by core topics",
        f"{len(linked)} linked sources · {len(missing)} without a verified local article",
        f"{len(pending)} pending captures · {len(stale)} over 180 days old · {len(errors)} review issues",
    ]
    topics = list(
        dict.fromkeys(
            e["topic"]
            for e in reversed(events)
            if "topic" in e
            and e["topic"] in groups
            and e["topic"] not in errors
            and status[e["topic"]].get("finding")
        )
    )
    summary.append(f"{len(topics)} topics with changes")
    summary.extend(digest_findings(folder, now, cfg))
    if alerts:
        summary.extend(["", "Public source checks", *alerts[:5]])
    status_file = state / "protection/last.json"
    if digest_only:
        summary.append("Based on the cloud vault. Offline edits appear after sync.")
    elif status_file.is_file():
        backup = json.loads(status_file.read_bytes())
        if (
            now.timestamp() - backup["verified_at"] > 7200
            or not (state / "sealed" / Path(backup["file"]).name).is_file()
        ):
            summary.append("Check backups. No current verified local snapshot.")
    else:
        summary.append("No verified local backup recorded.")
    for title in topics[:3]:
        summary.extend(["", title, status[title]["finding"]])
    if queue:
        summary.extend(
            [
                "",
                "Check these older sources",
                *["• " + p.stem.replace("\u2014", "–")[:100] for p in queue],
            ]
        )
    active = [k for k in groups if k not in errors and status[k].get("next")]
    if active:
        focus = min(active, key=lambda k: status[k]["next"])
        summary += ["", f"Next review · {focus}", groups[focus]["question"]]
    summary.extend(["", "Open Maintenance/Core topics in 2brain."])
    digest = "\n".join(summary)
    if data != (json.loads(prev) if prev else {}):
        atomic_write(ledger, wiki._json(data), prev)
    if not digest_only:
        path = Path("Maintenance/Core topics.md")
        publish(root, path, "\n\n".join(board), read_current(root / path))
    return {"sources": len(notes), "covered": len(covered), "errors": errors, "digest": digest}


def send(cfg: Config, owner: int, text: str) -> None:
    if owner <= 0 or cfg.allowed_user_ids != {owner}:
        raise ValueError("A single private recipient is required")
    try:
        result = httpx.post(
            "https://api.telegram.org/bot" + cfg.telegram_token + "/sendMessage",
            json={
                "chat_id": owner,
                "text": text[:4000],
                "link_preview_options": {"is_disabled": True},
            },
            timeout=25,
        ).json()
    except (httpx.HTTPError, ValueError):
        raise RuntimeError("Telegram delivery uncertain, inspect the chat") from None
    if not result.get("ok"):
        raise RuntimeError("Telegram rejected digest")


def weekly(cfg: Config, state: Path, now: datetime, text: str) -> None:
    if len(cfg.allowed_user_ids) != 1:
        raise ValueError("A single private recipient is required")
    folder = state / "curation"
    monday = (now - timedelta(days=now.weekday())).replace(
        hour=9, minute=0, second=0, microsecond=0
    )
    if now < monday:
        return
    file = folder / f"digest-{monday.date()}.json"
    if file.exists():
        if json.loads(file.read_bytes())["status"] != "sent":
            raise RuntimeError("Check previous delivery before retry")
        return
    sending = wiki._json({"status": "sending", "digest": text})
    atomic_write(file, sending, None)
    send(cfg, next(iter(cfg.allowed_user_ids)), text)
    atomic_write(file, wiki._json({"status": "sent", "digest": text}), sending)


def main() -> None:
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduled", action="store_true")
    parser.add_argument("--digest-only", action="store_true", help="Leave vault pages unchanged")
    parser.add_argument("--find", help="Search the local reading index without sending a message")
    args = parser.parse_args()
    cfg = load_config()
    state = Path(os.getenv("ENGRAM_STATE_DIR", "~/.engram")).expanduser()
    folder = state / "curation"
    plan = json.loads((folder / "plan.json").read_bytes())
    if (
        cfg.capture_provider != "openai"
        or str(cfg.base_dir.resolve()) != plan["root"]
        or cfg.allowed_user_ids != {plan["owner"]}
    ):
        raise ValueError("Check vault, provider and owner")
    with (state / "review.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.find:
            index = SemanticIndex(
                cfg.base_dir,
                None,
                ignore_dirs=(*SEARCH_EXCLUDES, *cfg.private_folders),
                db_path=state / "reading.db",
            )
            index.refresh_passages()
            for item in index.search_passages(args.find):
                print(item.path.relative_to(cfg.base_dir))
            return
        first = datetime.fromisoformat(plan["first_digest"])
        now = datetime.now().astimezone(first.tzinfo)
        result = review(
            cfg,
            state,
            plan["topics"],
            now,
            None,
            plan.get("watch_repos"),
            digest_only=args.digest_only,
        )
        digest = result.pop("digest")
        if args.scheduled and now >= first.astimezone():
            weekly(cfg, state, now, digest)
        preview = folder / "preview.txt"
        old = read_current(preview)
        if old != digest.encode():
            atomic_write(preview, digest.encode(), old)
        print(now.isoformat(), result, flush=True)


if __name__ == "__main__":
    main()
