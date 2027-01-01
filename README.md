# Engram

> **Forward anything to Telegram. Get a tagged, linked, deduplicated Obsidian note back.**

[![CI](https://github.com/mishablank/Engram-Forward-Anything-to-Telegram/actions/workflows/ci.yml/badge.svg)](https://github.com/mishablank/Engram-Forward-Anything-to-Telegram/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/engram-bot.svg)](https://pypi.org/project/engram-bot/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An *engram* is the physical trace a memory leaves in the brain — the durable scar left behind after an experience. **Engram** is a single-tenant Telegram bot that does the same thing for your chat stream: drop in a tweet, voice memo, PDF, YouTube link, or photo of a whiteboard, and the configured model classifies it, summarises it, tags it, finds related notes already in your [Obsidian](https://obsidian.md/) vault, and writes a Markdown file with proper frontmatter and `[[backlinks]]`. The forgettable river of messages becomes durable, indexed memory.

Built as a personal second-brain pipeline; published in case it's useful to anyone else.

[![Deploy on Railway](https://railway.com/button.svg)](https://railway.com/new/template?template=https://github.com/mishablank/Engram-Forward-Anything-to-Telegram)

---

## What it does

- **Capture anything** — text, URLs, photos, voice notes, PDFs, Word docs (`.docx`/`.doc`), plain-text/code files, forwarded posts, YouTube links. Media groups (multi-photo posts) are debounced and stitched into a single note.
- **Read the contents, not just the message** — vision OCR from the configured provider for photos, OpenAI Whisper for voice, PyPDF/python-docx for documents, YouTube Transcript API for videos, plain HTTP fetcher for web pages.
- **Automatic filing** – Engram files clear captures directly. Medium-confidence routing also qualifies when the claims are attributed and backed by a fetched source, a source line or your folder choice. /inbox and /review explain missing evidence, OCR gaps, uncertain routing, possible duplicates and write conflicts. Set `FOLDER_FIRST=true` to choose every folder manually.
- **Reversible deduplication** – Replayed Telegram updates are ignored. A matching source URL can trigger a merge. In automatic mode, similar titles and semantic matches are suggestions for review. The journal retains the original source, the previous note and its replacement.
- **Entity (wiki) pages** — every capture also grows typed backbone pages under `People/`, `Concepts/`, and `Projects/`. Each entity page accumulates one grounded observation per source note plus `[[backlinks]]`, turning the chronological capture stream into a navigable wiki.
- **Source attribution** – Engram labels individual statements as facts, opinions, predictions, hypotheses, reports or proposals. Entity pages and synthesis use these labels to keep the speaker and qualifications attached to the claim.
- **[Weekly digest](SECOND_BRAIN.md#cloud-digest)** – The optional cloud job sends the owner up to three lessons from last week's captures, links to the original notes and one thing to try. It runs Mondays at 08:00 UTC.
- **Vault-grounded Q&A** – `/ask` retrieves notes with keyword and semantic search, then sends the question, recent turns and matching excerpts to the configured capture provider. Reply with `/save` to retain a cited answer.
- **Retroactive rebuild** — `/rebuild` git-snapshots the vault, merges existing duplicate notes, and rebuilds all entity pages from scratch. One command turns an existing note pile into the wiki.
- **Capture controls** – Use Open for an Obsidian URI, Move to refile a newly created note, or Undo to reverse a capture. Retry is available for failed processing or enrichment.
- **Private chats** – Only people on the allowlist can use the bot. They share one vault.

## Private Google Forms capture

This optional input supports one allowed Telegram user. Restrict the form to your Google account, collect **verified** email addresses and link it to a dedicated response spreadsheet. Keep the response tab first. After the timestamp and verified email columns, add these two paragraph questions in order.

1. **Link or text** (required)
2. **Why save this?** (optional)

Enable the Google Sheets API and give a dedicated service account Viewer access to just that spreadsheet. Store its JSON credential outside the repository and vault. For systemd, add a service override with the following settings and replace the placeholders.

```ini
[Service]
Environment=ENGRAM_RESPONSE_SHEET=SPREADSHEET_ID
Environment=ENGRAM_FORM_OWNER=YOUR_VERIFIED_EMAIL
LoadCredential=sheets-reader.json:/etc/engram/sheets-reader.json
```

Install the locked dependencies, reload systemd and restart Engram. Other process managers must provide the same environment variables and a `CREDENTIALS_DIRECTORY` containing `sheets-reader.json`. Leave `ENGRAM_RESPONSE_SHEET` unset to disable polling.

Engram checks the sheet roughly once a minute. It skips unrecognized addresses and unsupported links. Submit only personal text or public HTTPS links. Google retains the responses, Jina Reader retrieves linked pages and the configured AI provider processes eligible content. Avoid credentials, private links and confidential documents.

A form receipt confirms submission to Google. Search for a distinctive phrase in the vault to verify import. If enrichment fails, Engram saves the original for review and retries unchanged notes after five minutes, then hourly while running. Search falls back to local keywords during OpenAI errors.

## Links and renames

Engram checks suggested links against available notes before saving. When a specific file is known, matching names can be distinguished by folder. A title alone cannot select among namesakes. Review queues exclude maintenance fixtures, archives, derived pages and private folders.

New captures carry an engram-id property. Keep it when renaming a note. The worker checks for moves on startup, during the ten-minute index refresh and on /refresh. It updates saved journal paths and unambiguous wiki references. Older notes need a unique match to the original saved bytes or a checksum-verified Markdown snapshot. Copies, unmatched edits and occupied destinations are left alone. Manual edits still block unsafe undo. Generated synthesis pages refresh separately.

## How it works

```
Private Telegram message
    ↓
SQLite journal → receipt
    ↓
Three workers → download once, extract, enrich and check for duplicates
    ↓
One vault writer → record original and proposed bytes, publish atomically
    ↓
Saved confirmation → background entity pages and batched embedding updates
```

## Requirements

- Python **3.11+**
- [`uv`](https://docs.astral.sh/uv/) (or plain `pip` if you prefer)
- A Telegram bot token from [@BotFather](https://t.me/BotFather)
- An [Anthropic API key](https://console.anthropic.com/)
- *(optional)* An [OpenAI API key](https://platform.openai.com/) for voice transcription, semantic dedupe, semantic `/search`, and `/relink`
- An existing Obsidian vault (or any folder you want filled with `.md` files)

## Setup

### Install from PyPI

```bash
pip install engram-bot   # or: uv pip install engram-bot
# create .env in your working dir (see Configuration below), then:
engram
```

The PyPI distribution name is `engram-bot` (because `engram` is squatted on PyPI); the Python import name and the console script are both `engram`.

### From source

```bash
git clone https://github.com/mishablank/Engram-Forward-Anything-to-Telegram.git Engram
cd Engram
uv sync
cp .env.example .env
# edit .env — see Configuration below
uv run python -m engram.bot
```

### Always-on Engram with a Mac iCloud bridge

Run the bot on one persistent Linux host. Keep the Mac signed in to iCloud with the Obsidian vault marked **Keep Downloaded**. The cloud worker stores new captures, answers questions and maintains its replica even while the Mac is asleep. On wake, the Mac initiates bidirectional SSH sync using Unison. Other Apple devices receive the new files through iCloud. A Telegram receipt means the server recorded a message. A saved reply means it wrote the note on the server. Device delivery can lag while the bridge is offline.

**Before moving**

- Back up the vault, journal, staged files and settings. Run `python -m engram.cloud check` from the configured installation. Resolve waiting, failed or incomplete captures before proceeding. [Telegram retains uncollected updates for up to 24 hours](https://core.telegram.org/bots/api#getting-updates).
- Provision a dedicated unprivileged `engram` user with a private home under `/var/lib/engram`. Use encrypted persistent storage, separate backups and matching Python dependencies on both sides. Install the runtime at `/opt/engram/venv` and the checked-out application under `/opt/engram/current`. Keep credentials in a root-only `/etc/engram/bot.env`, outside the synced tree. Preserve the bot ID, allowlist, folder policy, exclusions and providers. Keep any local `.env` out of the release.
- Install compatible Unison versions on each host. Put the Linux executable at `/opt/engram/unison` and [the wrapper](deploy/unison-server) at `/opt/engram/unison-server`. Configure a private SSH profile on the Mac with alias `engram-cloud`, strict host key verification, batch mode, timeouts and keepalives. The profile must work unattended and support `sudo -n -Hu engram /opt/engram/unison-server`. Use an existing authenticated tunnel such as Google IAP. No new public port is required.

**One-time cutover**

1. Pause editing and drain the existing bot. Disable its automatic restart and stop its poller. Keep the original configuration pointing at the source. Run `python -m engram.cloud export /absolute/private/handoff`. This bundle contains plaintext history and embeddings. Keep it off synced storage and transfer it through a trusted encrypted channel.
2. Seed `/var/lib/engram/2brain` with the nonhidden vault files, including the raw JSON archive and media, preserving exact contents and paths. Leave `/var/lib/engram/state` absent. Hidden settings, Git metadata and the source state directory stay on the Mac.
3. Load the destination configuration and paths from the [service unit](deploy/engram.service). Run `python -m engram.cloud restore /absolute/private/handoff` as the service user. Restore verifies the replica, settings and database copies and rebinds the copied journal. Existing destinations are refused.
4. On the Mac, run the bridge once with the same values intended for the launch agent. Verify exit code 0 and inspect both replicas before starting Telegram polling.

```sh
python -B -m engram.bridge --vault "$BASE_DIR" --state "$HOME/.engram/bridge" \
  --ssh-config "$HOME/.engram/ssh_config" --unison "$(command -v unison)" --once
```

5. Start the same command without `--once` in a KeepAlive LaunchAgent, using absolute paths and a PATH that includes any SSH proxy. Enable the Linux service at boot. The worker lock protects a single state directory. It cannot detect another machine polling the same bot.

The bridge checks the local vault before each pass. It retries every 30 seconds after errors and otherwise waits 15 seconds between passes. Check `status.json` in the bridge state directory for the latest finish time and exit code. Review `last-error.txt` after a nonzero result. Simultaneous edits require manual resolution. Unison keeps three prior versions centrally, outside the synced tree. Normal deletions propagate. Retain independent backups.

Verify with a new Telegram URL while the Mac is asleep, check the server receipt and saved reply, then wake the Mac and check the note, search and the bridge status. For rollback, stop cloud polling first. After new work has been accepted, drain and export the latest journal and sync current files back before restoring to a fresh state directory. Starting the stale journal risks duplicate processing.

### Railway for a new bot

Click the **Deploy on Railway** button above. Railway will build the project, prompt you for the env vars below, and run `uv run python -m engram.bot` as a long-lived process.

The catch: your Obsidian vault is *local*, but Railway runs in the cloud. Two ways to make this work:

1. Attach a Railway volume mounted at e.g. `/data`, set `BASE_DIR=/data/vault` and `ENGRAM_STATE_DIR=/data/state`, and use [Obsidian Sync](https://obsidian.md/sync), Syncthing, or rclone to mirror only the vault directory into your local Obsidian vault. The bot writes to the cloud copy; your desktop reads it via sync.
2. **Quick test** — point `BASE_DIR` at the container filesystem and treat it as ephemeral. Notes survive restarts but vanish if Railway redeploys without a volume. Fine for kicking the tyres, not for real use.

If you don't want any of that, just run it on your laptop or a home server. See "Running it as a daemon" below.

## Configuration

All config is via environment variables (loaded from `.env` if present). See [.env.example](.env.example).

With `CAPTURE_PROVIDER=openai`, Engram uses GPT-6 Luna. Capture, image transcription, tagging, entity extraction and duplicate checks run with reasoning off. Wiki synthesis, evidence review, maintenance source checks, weekly digest selection and writing, and `/ask` use medium reasoning. Each medium request allows up to 4,096 additional tokens for reasoning and output. Embeddings and audio transcription use separate models.

| Variable | Required | Purpose |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | yes | Bot token from @BotFather |
| `ANTHROPIC_API_KEY` | yes | Default capture provider. Also handles merges and entity rebuilds |
| `ALLOWED_USER_IDS` | yes | Comma-separated Telegram numeric IDs. Only these users can talk to the bot. Find yours via [@userinfobot](https://t.me/userinfobot). |
| `BASE_DIR` | yes | Absolute path to your Obsidian vault root |
| `OPENAI_API_KEY` | no | Enables audio transcription, semantic dedupe, `/relink`, and semantic ranking inside `/search` and `/ask` |
| `CAPTURE_PROVIDER` | no | Defaults to `anthropic`. With `openai`, OpenAI receives capture text, fetched pages, images, selected vault titles and tags, and up to 1,500 characters from a candidate note for uncertain duplicate checks. Also covers `/ask`, new entity extraction and duplicate checks during `/rebuild`. Recordings up to 60 seconds use GPT-4o Transcribe with Whisper fallback. Longer recordings and those with unknown duration use Whisper. |
| `CATEGORIES` | no | Comma-separated folder names. Default: `AI,Crypto,Startups/YC,Personal,Health,Reading,Other` |
| `LOG_FILE` | no | Defaults to `~/.engram.log` with owner-only permissions and rotation |
| `ENGRAM_STATE_DIR` | no | Dedicated, persistent directory outside the vault. Defaults to `~/.engram` |
| `FOLDER_FIRST` | no | Set to `true` to wait for a folder choice before extracting content |
| `PRIVATE_FOLDERS` | no | Comma-separated directories excluded from vault context, search and embeddings |

## Commands

| Command | Effect |
|---|---|
| `/start` | Show usage hint with the current category list |
| `/search <query>` | Hybrid (keyword + embedding) search across titles, tags, and bodies |
| `/ask <question>` | Ask about your vault. Reply to continue the thread (up to 6 turns) |
| `/save` | Reply to a cited answer within an hour, before a bot restart, to store it under `Answers/` |
| `/inbox` | List notes flagged for review (low-confidence routing) |
| `/review` | Walk pending notes one at a time with move / mark-reviewed / delete buttons |
| `/relink [folder]` | Refresh related-note backlinks. No arg = last capture; with arg = entire folder |
| `/rebuild` | Git-snapshot the vault, merge existing duplicate notes, and rebuild all `People`/`Concepts`/`Projects` entity pages from scratch. Destructive but reversible (see below) |
| `/redo` | Reply with `/redo` to regenerate a capture using the higher-quality Opus model |
| `/edit <text>` | Replace the source of the last capture and re-enrich |
| `/undo` | Reverse the last unchanged capture in this chat. Restore a merged or edited note, or remove a new one |
| `/refresh` | Reconcile external edits immediately. Background reconciliation runs every ten minutes |

### Continuous wiki maintenance

To opt in, start the bot once, run `python -B -m engram.wiki` from the project directory with the same vault and state directory, then restart the bot. This requires `CAPTURE_PROVIDER=openai` and consumes API credits for new or revised evidence. The bot recognizes an initialized vault by its managed `index.md` and `Raw/Notes` archive. Retire any separate wiki timer when upgrading. The bot now handles scheduling and daily backups. Avoid using `/rebuild` for routine maintenance.

- The bot indexes each new capture immediately. After entity extraction, one background worker checks for changed evidence. It also wakes on saves, edits, moves and undo. Changes that arrive during a pass request another pass. Capture and Telegram confirmation never wait for synthesis.
- Each verified topic page is published before folder overviews and queued for indexing as soon as the write succeeds. Generated pages cannot trigger another synthesis. The bot scans at startup and after ten minutes of inactivity for external edits or missed events. The CLI and the worker share a lock outside the capture journal.

- Synthesis pages compare two or more sources. Folder overviews group captures by top-level folder and include associated entities. The model selects numbered passages. Engram copies the quoted text from the local source and requests a second model review of each claim. Edited pages are preserved. Failed generations retry after six hours or sooner if the evidence changes.
- `index.md`, `log.md` and `Maintenance/Health.md` provide navigation, activity and a review queue. The maintenance job skips incomplete local scans. The bot searches sources, entities, syntheses and saved answers. Raw files and maintenance documents stay out of search. Generated answers and synthesis pages are excluded from new synthesis inputs.
- Initial maintenance snapshots eligible source Markdown in `Raw/Notes`. Once this folder exists, new non-private captures also retain the submitted text, available web extracts and media in `Raw/Captures` and `Raw/Media`. The archive syncs with the vault and survives undo. Old websites are not fetched again.
- Daily local backups rotate through seven weekday ZIP files in `ENGRAM_STATE_DIR/wiki-backups`. Each includes nonhidden vault files, including private material, and an integrity-checked SQLite journal copy. Store an independent off-device backup for disk failures. The local archive omits hidden vault settings, credentials, staged downloads and the rebuildable search cache.
- OpenAI receives eligible source text and entity hints for synthesis. Configure `PRIVATE_FOLDERS` before use. Changing exclusions later cannot recall prior disclosures or remove previously generated content. Review older derived pages and backups separately.

### Recovery and upgrades

Run one bot process per state directory. Stop the old process before upgrading. Back up the existing state and vault, including any pending files. The bot imports legacy folder choices from `pending.json` when it can determine the owner. If several users share a vault, old records without a sender remain on disk for manual recovery.

The receipt confirms that the Telegram message and file identifiers have been journaled. A media download can still be pending. After restart, the bot resumes unfinished jobs and retries notifications separately. Telegram may deliver a duplicate receipt if the process stops between sending it and recording the reply ID. The final confirmation covers the note and attachments. Background wiki work is best effort.

Use Undo for an individual capture. If the file changed afterwards, Engram refuses to overwrite the later version. An edit retains the filename so existing links keep working. Moving a note copies any local attachment it needs and leaves shared originals intact. Undo does not remove attachments or reverse wiki edits.

Only an explicit `/rebuild` takes vault-wide Git snapshots. It stops if the pre-rebuild version cannot be verified. Use the reported revision to inspect or restore specific files. Review the diff first.

## What a note looks like

```markdown
---
title: "Notes on bitter-lesson scaling laws"
created: 2026-05-11T18:32:04
source: https://example.com/post
source_type: article
tags: [scaling-laws, rich-sutton, ai]
forwarded_from: "@somechannel"
forwarded_at: 2026-05-11T18:30:00
---

Sutton argues that the only methods that consistently win across decades
are those that scale with compute and data — search and learning — and that
hand-tuned domain knowledge tends to be a local optimum at best.

## Related
- [[The bitter lesson, revisited]]
- [[Compute overhang and capability surprises]]

![[attachments/2026-05-11_18-32-04-1.jpg]]
```

## Running it as a daemon

The bot is a long-lived process. Some lightweight options:

- **macOS (launchd):** drop a `~/Library/LaunchAgents/com.you.engram.plist` that runs `uv run python -m engram.bot` with `KeepAlive=true`.
- **Linux (systemd user unit):** a one-screen `~/.config/systemd/user/engram.service` with `ExecStart=…` and `Restart=on-failure`, then `systemctl --user enable --now engram`.
- **Quick and dirty:** `tmux new -d -s engram "uv run python -m engram.bot"`.

Logs go to `LOG_FILE` (default `~/.engram.log`).

## Development

```bash
uv sync
uv run pytest -v
```

The test suite covers the bot handlers, vault indexing, embeddings, dedupe, link enrichment, the merge-and-rewrite path, entity extraction/pages, the retroactive `/rebuild` flow, git snapshotting, vision/whisper/youtube/pdf adapters, and the inbox/review flow. `pytest-asyncio` is in `auto` mode. CI runs on push and PR against Python 3.11 / 3.12 / 3.13.

## Roadmap

- **Local-model support** – swap Claude / OpenAI for Ollama or llama.cpp so the bot can run end-to-end without paid API keys. Embeddings first (cheapest win), then enrichment. Tracked in [#1](https://github.com/mishablank/Engram-Forward-Anything-to-Telegram/issues/1) – help welcome.

## Privacy and storage

See the [2brain recovery and review guide](SECOND_BRAIN.md) for encrypted snapshots, isolated restore tests, recovered sources, offline search and the private weekly digest.

The bot accepts allowlisted users in private chats only. Everyone on the allowlist has access to the same vault. Lock down old logs and replace the token through BotFather if an earlier release logged it. The updated logger suppresses HTTP request details and excludes exception messages and raw model output.

The SQLite journal, backups and staged files contain sensitive plaintext. Keep the state directory on a private, encrypted, persistent filesystem outside the synced vault. The bot retains source text and operation history for recovery, including after undo. Completed jobs discard their Telegram JSON but keep replay identifiers. The new embedding cache is also kept in this directory. Its first refresh can re-embed eligible notes.

Automatic routing sends new material to configured providers before it knows the destination folder. To skip external processing for a particular capture, enable `FOLDER_FIRST` and choose a folder listed in `PRIVATE_FOLDERS` before processing. Moving an already processed note cannot undo previous disclosure. Telegram still receives the original. Keep encrypted backups of both the vault and the state directory.

## Offline benchmarks

Run `PYTHONPATH=src .venv/bin/python -B benchmarks/capture.py` from the checkout with development dependencies installed. The harness uses temporary vaults, simulated Telegram and provider calls, and local SQLite. It checks 100 captures in five bursts, a ten-note index burst over 1,000 notes, a six-photo album and an update in a 5,000-note vault. Point `PYTHONPATH` at the baseline checkout's `src` directory to compare revisions with the same harness.

## License

[MIT](LICENSE) © 2026 Mikhail Blank
