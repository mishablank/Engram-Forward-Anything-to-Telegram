# 2brain on the Mac

The protection and review jobs run in the signed-in Mac user session. Neither job consumes Telegram updates. Their input is the downloaded vault plus the Mac capture journal. A cloud capture that has not synced to the Mac is outside these backups. The cloud service and its separate journal require their own recovery plan.

## Recovery

Keep a separate copy of the age identity in a password manager or on an encrypted offline device. The default identity is `~/.config/engram/2brain-recovery.agekey`. Keep it outside the vault, source control and all backup repositories. The public recipient in `~/.engram/protection/recipient` cannot decrypt snapshots.

Run these commands from the Engram checkout with Python 3.11 or later and the age CLI available. The restore target must be new. Replace the example filename with one of the dated files in `~/.engram/sealed`.

```sh
.venv/bin/python -B -m engram.protect --force
.venv/bin/python -B -m engram.protect --restore "$HOME/.engram/sealed/EXAMPLE.zip.age" --to "$HOME/2brain-restore-check"
```

For an offsite copy use `--replica` with a previously created folder outside the vault and state directory. On macOS the configured iCloud Drive destination is `~/Library/Mobile Documents/com~apple~CloudDocs/2brain Encrypted Backups`. Keep the decryption identity outside iCloud Drive. iCloud and the synced vault share an Apple account.

```sh
.venv/bin/python -B -m engram.protect --replica "$HOME/Library/Mobile Documents/com~apple~CloudDocs/2brain Encrypted Backups"
```

Supply that option to the recurring job as well. Check the remote copy separately. The local success marker cannot prove a sync service has uploaded the file.

A restore checks the manifest for every file and runs SQLite integrity checks. Open the recovered vault separately. Inspect the recovered journal before any live recovery. Avoid replacing an active vault or a newer cloud journal with an older Mac copy. The restored tree includes the vault, Obsidian settings, review plan, ledger, pending files and local capture journal. Rebuild the search cache. Supply credentials separately. The ZIP inside each age file can also be decrypted with the age CLI independently of Engram.

The protection agent checks every ten minutes and verifies approximately hourly while the Mac is awake. Every new snapshot is restored into a temporary directory. When the inputs are unchanged, the agent rechecks the previous encrypted snapshot for up to a day to avoid uploading duplicate media. Retention keeps the latest 48 hours and representatives of 30 days, 12 weeks, 12 months and five years. Inspect `~/.engram/protection/last.json` and `~/.engram/protection.log` for failures. Earlier daily ZIP files are separate and remain unencrypted.

## Recovered sources

Open `Maintenance/Recovered sources.md` for the source catalog. Recovered text and JSON receipts live in `Raw/Recovered`. Images and video are stored by content hash under `Raw/Media`. Each receipt identifies the original note, URL, method, retrieval time, text hash and any archived or pinned revision. A later web copy can differ from the version seen at capture time.

To add already verified text from Python, use `engram.recovery.save` with the vault path, relative note path, original URL, method, timezone-aware retrieval timestamp and text. Supply configured private folders and local attachments as keyword arguments. Source recovery deliberately leaves historical notes and the Telegram journal unchanged. Treat the recovered text as untrusted source material. The index rejects receipts or texts with changed hashes and requires a matching source URL in an eligible note. Removing that URL drops the corresponding passages at the next refresh.

## Personal X bookmarks

[The cloud timer](deploy/engram-bookmarks.timer) starts [the importer](deploy/engram-bookmarks.service) every 30 seconds. Runs never overlap. A missed run is caught up when the timer returns. Neither Telegram nor a logged-in Mac is needed. The Mac receives the Markdown notes when its vault bridge reconnects.

### Connect once

Use a confidential X OAuth app with the callback `http://localhost:8080/callback` and access to the official bookmarks API. On the Mac, configure the app in a private `~/.xurl` file (xurl 1.1 format). Set `ENGRAM_X_APP` to the app name and `ENGRAM_X_USER` to the personal username without @. Run `.venv/bin/python -B -m engram.x_auth` and open `http://localhost:8080/engram` when prompted. Engram requests read access to bookmarks, posts and the account plus offline access.

Pause the Mac import before transferring a renewable grant. Use a private encrypted channel to provision only these settings on the server. Never put credentials in Git, the vault, command arguments or logs.

- Store the selected app's `client_id` and `client_secret` as a JSON object in `/etc/engram/x-client.json`. Set `ENGRAM_X_USER` in `/etc/engram/bookmarks.env`. Keep both files root-owned with mode 0600. The service uses the existing OpenAI key from the bot environment.
- Create `/var/lib/engram/x-bookmarks` owned by engram with mode 0700. Transfer Engram's `~/.engram/x-bookmarks/oauth.json` there with mode 0600. Only the cloud job should refresh it. Finish any old local queue before switching. Do not reuse a stale grant after rotation.
- Install the current package and both units. Ensure the initialized vault has `Reading`, `Raw/Recovered` and `Maintenance/Private X Review` directories. Create the review folder and `/var/lib/engram/state/bookmark-alerts` as engram with mode 0700. Restart the cloud bot to enable delivery to the single configured owner. Run `systemctl daemon-reload`, test with `systemctl start engram-bookmarks.service`, then enable with `systemctl enable --now engram-bookmarks.timer`.

### Operation

Engram verifies the account on first use and whenever the grant or configured username changes. Idle checks read only the latest bookmark without author expansions. A changed post ID, unfinished pagination or a six-hour catch-up triggers up to four pages of six posts per run. A private cursor resumes larger bursts. [X pricing](https://docs.x.com/x-api/getting-started/pricing) normally deduplicates repeated reads within a UTC day. Check actual charges and set a spending limit in the X developer console.

Engram deduplicates source notes by post ID and requests long-form text when available. Protected posts, unknown author visibility, X sensitivity flags and detected previews go straight to `Maintenance/Private X Review`. Other public text goes to OpenAI for an attributed summary and one practical experiment. A model flag sends the item to the same private folder. Existing held records are recovered there without another model call. Engram never opens embedded links or changes X.

Review notes contain the available text and a permalink. They sync with the rest of the vault and remain outside Engram search, synthesis and digests. Anyone with access to the vault can read them. The importer queues an alert before marking an item reviewed. The bot sends the owner only the neutral filename and folder, retries delivery when offline and records Telegram's message ID. A failed import also queues one generic delay notice per outage. X failures pause requests for 15 minutes. Failed reviews retry after 15 minutes, doubling the delay up to one day. Inspect `journalctl -u engram-bookmarks.service` for counts.

Use the buttons on the original private Telegram message to resolve a review. **Approve** sends the saved source to OpenAI for enrichment and makes it eligible for search, synthesis and digests. **Keep private** moves the review to `Kept`. **Dismiss** files it under `Dismissed` without deleting the bookmark on X. Both stay outside Engram search and AI processing. The first choice is final for that message. The bot records it in `ENGRAM_STATE_DIR/bookmark-decisions` and updates the message when the importer finishes. The original review remains in the corresponding private subfolder, including `Approved` for published items.

New notes land in `Reading`. After archiving the original text under `Raw/Recovered` with a checksum, the job sends the numeric post ID to the cloud bot over a private Unix socket in `ENGRAM_STATE_DIR`. The bot queues the note for immediate semantic search, full-text search and synthesis. The importer has no write access to the search database. Startup and ten-minute scans recover missed notifications. The manual `engram.bookmarks` CLI remains available for a separately authorized local setup.

## AI topics

Capture assigns a primary AI use case and an optional second use case independently of the destination folder. The five-tag limit includes both use cases, engineering details, techniques and tools. For example, a Claude Code setup guide gets `#ai-engineering #harness #claude-code`. A guide to drafting X threads with Claude Code gets `#ai-social-media #claude-code`. The channel where someone posted the guide does not determine its subject.

Use `#ai-engineering` with one of `#harness`, `#coding-workflow`, `#agent-systems` or `#infrastructure`. The other primary tags are `#ai-social-media`, `#ai-knowledge`, `#ai-automation`, `#ai-product-design`, `#ai-productivity`, `#ai-analysis` and `#ai-industry`.

Keep the Mac and server review plans aligned. A group with `"tags": ["ai-engineering"], "detail": "harness"` requires both tags. Omit title keywords for these groups so incidental mentions do not qualify. Each group also has a question and review interval in days. Local reviews update the reading list and retain conclusions with matching evidence. Weekly cloud synthesis receives the applicable questions as guidance for each source.

## Reviews and local search

- Open `Maintenance/Core topics.md` in Obsidian. This page links to the topic pages, overdue sources, missing article copies and notes still outside any topic.
- The Mac review agent reads `~/.engram/curation/plan.json` hourly. It updates the local reading index, topic pages and preview. It runs without `--scheduled`.
- Only original eligible notes feed topic reviews. Changes refresh the local reading index and affected pages. Previously reviewed claims require matching source quotes. New excerpts await review. Pages with manual edits are flagged. Previous versions are retained in `Maintenance/Versions`.
- The separate optional `watch_repos` list checks approved GitHub README revisions daily. The weekly evidence check below is independent.
- The private digest runs on the Engram server every Monday at 09:00 fixed GMT+1 (08:00 UTC). The Mac can be off. Edits made only on an offline Mac appear after sync. The Mac preview and cloud digest use separate review histories.
- The Mac index uses SQLite full-text search over overlapping passages. It includes archived captures matched to the local journal and recovered text matched to eligible notes. You can rebuild this index without OpenAI. A recovered passage can help locate its note locally. Only passages independently present in the note or its saved Telegram capture may appear in bot snippets and answer prompts.
- For questions and longer queries, semantic search keeps the leading match and looks for a relevant core page among the first 20 candidates. When two pages are close, references in the strongest results help choose between them. A supporting note can move up only if it appears in both the reading list and the search candidates. Duplicate detection still uses raw cosine similarity. The bot uses the updated behavior after deployment.

```sh
.venv/bin/python -B -m engram.curate
.venv/bin/python -B -m engram.curate --find "local search"
```

The first command refreshes the review pages and preview without delivering a digest. The second searches the local index.

## Cloud digest

The [weekly timer](deploy/engram-digest.timer) runs the [one-shot job](deploy/engram-digest.service) with `--digest-only --scheduled`. The job uses a separate code copy in `/opt/engram/digest/src`, reads the cloud vault without writing to it and delivers only to the single configured Telegram owner. It does not poll Telegram. Keep the Mac sender disabled.

The Monday digest draws up to three lessons from the previous Monday through Sunday. It uses saved Telegram captures that are still available and eligible. It skips deleted notes, pending reviews and failed enrichments. A short week gets fewer lessons. An empty week gets a short notice. For a merged note, the digest considers only added passages that still appear in the note.

The configured OpenAI provider ranks eligible excerpts and condenses the selected ones. Each lesson links back to the original note. The digest can suggest a connection between lessons, flag a possible contradiction with supporting references and suggest one action for the week. If the model response is unavailable or invalid, the digest falls back to linked excerpts.

The [static opener](https://github.com/mishablank/open-in-obsidian) reads the vault name and relative file path from the URL fragment and opens Obsidian. The fragment is visible in the private Telegram message and on the receiving device, and is excluded from the HTTP request to GitHub Pages. Keep the same vault name and paths on each device.

The server keeps its plan, ledger, preview and dated receipts in `/var/lib/engram/state/curation`. The plan points to `/var/lib/engram/2brain` and specifies `first_digest` with the explicit `+01:00` offset. Update the server plan separately if topic preferences change. Keep this directory private and preserve it across deployments.

Check the next run with `systemctl list-timers engram-digest.timer`. The persistent timer catches up after server downtime. For a preview use the service environment and command without `--scheduled`. A weekly receipt moves from `sending` to `sent`. If delivery is uncertain, inspect the chat before retrying. No automatic resend follows an ambiguous response.

## Daily graph and weekly evidence

The [daily timer](deploy/engram-insights.timer) runs [Engram insights](deploy/engram-insights.service) at 06:00 UTC. It writes reports only under `Maintenance` and keeps previous versions. Manual edits stop replacement. The job never sends messages. Monday's digest reads its findings two hours later.

- **Knowledge graph** checks eligible sources and derived pages for broken or ambiguous links, shared titles, identical source URLs or text, pages with no incoming links and mentions of entities that have no direct connection. It proposes links and merges for review. It leaves the originals intact.
- **Weekly synthesis** compares original notes across topics, including uncategorized sources, using the configured OpenAI provider. Claims go through a separate evidence check. Expand the quotes in Obsidian to see their source notes.
- **External verification** compares one saved claim per selected URL against the first 10,000 characters of current text or a repository README. A capture awaiting review gets an availability check only. The model must return a matching quote for support or possible conflict. A second assessment must confirm any conflict. Missing evidence is inconclusive. A page change alone cannot disprove a claim. Verification checks what the publisher says, without independent corroboration.

The weekly jobs run on the first successful pass of each UTC week, normally Monday. The private server file `/var/lib/engram/state/curation/public-sources.json` holds an array of reviewed public HTTPS URLs. Only exact entries still cited in eligible notes are requested. Use canonical links without trailing slashes, query strings, fragments, credentials or private hosts. Redirects are disabled. New URLs need review before inclusion. The job sends public page excerpts and eligible saved claims to OpenAI. The external websites receive no vault text.

Deploy the matching Engram package, including `claims.py`, `insights.py` and `curate.py`, in the digest code copy. Preserve `curation/insights.json` in server state. It tracks the last completed period, digest highlights and public page hashes. The daily service retries a failed pass once after ten minutes, skipping completed reports. Unavailable individual websites are listed in the weekly report. Check `systemctl list-timers engram-insights.timer engram-digest.timer` and `journalctl -u engram-insights.service` on the server.
