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

## Reviews and local search

- Open `Maintenance/Core topics.md` in Obsidian. This page links to the topic pages, overdue sources, missing article copies and notes still outside any topic.
- The review agent reads `~/.engram/curation/plan.json` every 15 minutes. The plan determines the vault, single private recipient, first digest date, topic selectors, questions and review intervals.
- Only original eligible notes feed topic reviews. Changes refresh the local reading index and affected pages. Previously reviewed claims require matching source quotes. New excerpts await review. Pages with manual edits are flagged. Previous versions are retained in `Maintenance/Versions`.
- External checks are off by default. The optional `watch_repos` list accepts approved public GitHub owner/repository names already cited in the vault. It checks README revisions daily, without sending note content or following redirects. Changes are flagged for review.
- The private digest runs Monday at 09:00 Mac time, with same-week catch-up on wake. It uses the configured sole Telegram owner. The local preview is `~/.engram/curation/preview.txt`. The dated receipt moves from `sending` to `sent`. If sending is uncertain, check the actual chat before retrying. No automatic resend follows an ambiguous response.
- The Mac index uses SQLite full-text search over overlapping passages. It includes archived captures matched to the local journal and recovered text matched to eligible notes. You can rebuild this index without OpenAI. A recovered passage can help locate its note locally. Only passages independently present in the note or its saved Telegram capture may appear in bot snippets and answer prompts.
- For questions and longer queries, semantic search keeps the leading match and looks for a relevant core page among the first 20 candidates. When two pages are close, references in the strongest results help choose between them. A supporting note can move up only if it appears in both the reading list and the search candidates. Duplicate detection still uses raw cosine similarity. The bot uses the updated behavior after deployment.

```sh
.venv/bin/python -B -m engram.curate
.venv/bin/python -B -m engram.curate --find "local search"
```

The first command refreshes the review pages and preview without delivering a digest. The second searches the local index. Only the scheduled job uses `--scheduled`.
