"""Run with PYTHONPATH=src .venv/bin/python -B benchmarks/capture.py on either tree."""

import asyncio
import logging
import time
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from engram import bot
from engram.config import EMBEDDING_DIM, Config
from engram.embeddings import SemanticIndex
from engram.linker import Enrichment
from engram.note_writer import CapturedMessage, write_note
from engram.vault import scan_vault


class Offline:
    dim = EMBEDDING_DIM

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.5] * self.dim] * len(texts)


def add(root: Path, i: int) -> Path:
    return write_note(
        CapturedMessage(
            title=f"Local language model performance on test case {i:05d}",
            source_urls=[f"https://example.org/story/{i}"],
            text="- The local model completed its evaluation task in four seconds with a stable memory footprint.\n"
            * 10,
        ),
        root / "AI",
        [],
        ["model", "evaluation"],
    )


def burst(root: Path) -> float:
    for i in range(1000):
        add(root, i)
    index = scan_vault(root)
    sem = SemanticIndex(root, Offline())
    sem.refresh()
    start = time.perf_counter()
    for i in range(1000, 1010):
        note = add(root, i)
        if hasattr(index, "update"):
            index.update(note)
            sem.update([note])
        else:
            index = scan_vault(root)
            sem.refresh()
        assert index.find_by_url(f"https://example.org/story/{i}") == note
        assert sem._matrix.shape == (i + 1, EMBEDDING_DIM)
    if hasattr(index, "update"):
        # Include the cost of a full reconciliation once per burst.
        fresh = scan_vault(root)
        sem.refresh()
        assert index == fresh
    return (time.perf_counter() - start) * 1000


async def album(root: Path) -> tuple[float, int]:
    downloads = 0

    async def download(message: SimpleNamespace, directory: Path, n: int) -> Path:
        nonlocal downloads
        downloads += 1
        await asyncio.sleep(0.03)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"test-{n}.jpg"
        path.write_bytes(bytes([n]) * 8192)
        return path

    def ocr(path: Path, client: object) -> str:
        time.sleep(0.06)
        return f"photo {path.read_bytes()[0]}"

    def enrich(text: str, *args, **kwargs) -> Enrichment:
        assert text == "\n\n".join(f"photo {i}" for i in range(1, 7))
        return Enrichment("Album", text, [], [], "AI", "image", "high")

    with (
        patch.object(bot, "Anthropic", MagicMock()),
        patch.object(bot, "_download_photo", download),
        patch.object(bot, "ocr_image", ocr),
        patch.object(bot, "enrich_note", enrich),
        patch.object(bot, "extract_entities", return_value=[]),
    ):
        state = bot.BotState(
            Config("123:test", "test", None, {42}, root / "vault"), state_dir=root / "state"
        )
        state.refresh_vault()
        messages = [
            SimpleNamespace(
                photo=[i],
                text="",
                caption="",
                forward_origin=None,
                forward_from=None,
                forward_from_chat=None,
                forward_date=None,
                forward_from_message_id=None,
            )
            for i in range(6)
        ]
        start = time.perf_counter()
        path, _ = await bot._process_messages(state, messages)
        elapsed = (time.perf_counter() - start) * 1000
        items = [line[3:-2] for line in path.read_text().splitlines() if line.startswith("![[")]
        assert [(path.parent / p).read_bytes()[0] for p in items] == list(range(1, 7))
        return elapsed, downloads


async def captures(root: Path) -> None:
    """Twenty-item bursts. Baseline receives an immediate human folder choice."""
    from unittest.mock import AsyncMock

    from telegram import Update

    tg = MagicMock()
    tg.defaults = None
    tg.send_message = AsyncMock(return_value=SimpleNamespace(message_id=900))
    tg.edit_message_text = AsyncMock()
    arrivals = {}
    receipts = []
    completed = []
    count = 0
    cfg = Config("123:test", "test", None, {42}, root / "vault")

    def enrich(raw: str, *args, **kw) -> Enrichment:
        nonlocal count
        count += 1
        time.sleep(0.035)
        number = int(raw.split()[-1])
        return Enrichment(
            raw, raw, [], [], cfg.categories[number % len(cfg.categories)], "other", "high"
        )

    def entities(*args) -> list:
        time.sleep(0.015)
        return []

    events = [
        Update.de_json(
            {
                "update_id": i,
                "message": {
                    "message_id": i,
                    "text": f"Offline example {i}",
                    "date": 1800000000,
                    "chat": {"id": 42, "type": "private"},
                    "from": {"id": 42, "first_name": "test", "is_bot": False},
                },
            },
            tg,
        )
        for i in range(1, 101)
    ]

    def observe(text: str, **kwargs) -> None:
        if text.startswith("Saved"):
            n = int(text.split()[-1].split(".")[0])
            completed.append((time.perf_counter() - arrivals[n]) * 1000)

    tg.edit_message_text.side_effect = observe
    with (
        patch.object(bot, "Anthropic", MagicMock()),
        patch.object(bot, "enrich_note", enrich),
        patch.object(bot, "extract_entities", entities),
    ):
        state = bot.BotState(cfg, state_dir=root / "state")
        state.refresh_vault()
        queued = hasattr(bot, "CaptureQueue")
        if queued:
            queue = bot.CaptureQueue(state)
            await bot.start_workers(state, tg)
        else:
            handlers = bot.make_handlers(state)
        started = time.perf_counter()
        for start in range(0, 100, 20):
            for event in events[start : start + 20]:
                arrivals[event.update_id] = time.perf_counter()
            for event in events[start : start + 20]:
                i = event.update_id
                if queued:
                    await queue.put(event)
                else:
                    await handlers[0](event, None)
                receipts.append((time.perf_counter() - arrivals[i]) * 1000)
                if not queued:
                    token = next(iter(state._pending))
                    query = SimpleNamespace(
                        answer=AsyncMock(),
                        edit_message_text=AsyncMock(side_effect=observe),
                        data=f"f|{token}|{i % len(cfg.categories)}",
                    )
                    cb = SimpleNamespace(
                        effective_user=event.effective_user,
                        effective_chat=event.effective_chat,
                        callback_query=query,
                    )
                    await handlers[4](cb, None)
            if queued:
                async with asyncio.timeout(30):
                    while len(completed) < start + 20:
                        await asyncio.sleep(0.002)
        elapsed = time.perf_counter() - started
        if queued:
            await state.entities.join()
            for event in events:
                await queue.put(event)
            assert (
                state.journal.db.execute(
                    "SELECT count(*) FROM jobs WHERE status='done'"
                ).fetchone()[0]
                == 100
            )
            await bot.stop_workers(state)
        assert count == len(completed) == len(list(cfg.base_dir.rglob("*.md"))) == 100
        for note in cfg.base_dir.rglob("*.md"):
            i = int(note.stem.split()[-1])
            assert (
                note.parent.relative_to(cfg.base_dir).as_posix()
                == cfg.categories[i % len(cfg.categories)]
            )
        print(
            f"100 captures, 5 bursts: {elapsed:.3f} s, intake p95 {sorted(receipts)[94]:.1f} ms, saved p50/p95 {median(completed):.1f}/{sorted(completed)[94]:.1f} ms",
            flush=True,
        )


def warm(root: Path) -> None:
    from engram.config import DEFAULT_CATEGORIES
    from engram.linker import _build_index_block, _build_user_message, _system_prompt

    for i in range(5000):
        add(root, i)
    sem = SemanticIndex(root, Offline())
    index = scan_vault(root)
    sem.refresh()
    original = Path.read_text
    count = 0

    def counted(path: Path, *args, **kwargs) -> str:
        nonlocal count
        if path.suffix == ".md":
            count += 1
        return original(path, *args, **kwargs)

    path = index.find_by_url("https://example.org/story/4999")
    data = path.read_text()
    times = []
    for i in range(3):
        path.write_text(data.replace("Local language", f"Revision {i}"))
        count = 0
        with patch.object(Path, "read_text", counted):
            start = time.perf_counter()
            if hasattr(index, "update"):
                index.update(path)
                sem.update([path])
            else:
                index = scan_vault(root)
                sem.refresh()
            times.append((time.perf_counter() - start) * 1000)
    raw = "An example short capture."
    context = index.context(raw) if hasattr(index, "context") else index
    size = (
        len(_system_prompt(DEFAULT_CATEGORIES))
        + len(_build_index_block(context))
        + len(_build_user_message(raw, {}))
    )
    print(
        f"5k vault, single change: {count} Markdown reads, median {median(times):.1f} ms, {size} input characters",
        flush=True,
    )


async def main(root: Path) -> None:
    logging.disable(logging.CRITICAL)
    await captures(root / "captures")
    print("Index burst (ms)", median(burst(root / f"burst{i}") for i in range(3)), flush=True)
    albums = [await album(root / f"album{i}") for i in range(5)]
    print("Album (ms)", median(ms for ms, n in albums), "downloads", albums[0][1], flush=True)
    warm(root / "warm")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="engram-offline-") as tmp:
        asyncio.run(main(Path(tmp)))
