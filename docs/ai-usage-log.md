# AI Usage Log

One line per **calendar day**, summarizing everything that happened that day — generated from `prompt-logs/YYYY-MM-DD.md`, not written by hand.

**Mechanism (updated 2026-07-08):** each `prompt-logs/YYYY-MM-DD.md` file is itself generated automatically, straight from the Claude Code transcript, triggered every time a commit lands (see `.claude/hooks/log_commit_transcript.py` and CLAUDE.md's "Session logging" section) — it is not written turn-by-turn by hand. This log is keyed by *date* rather than by session and generated on a one-day lag: at the start of a new session, before addressing that session's first message, Claude checks each past date's `prompt-logs/YYYY-MM-DD.md` file — if there's no row here yet, reads the file (including its `**Commit:**` lines) and adds one summary row; if a row already exists, compares the file's current size against the size recorded in `docs/.ai-usage-log-state.json` (a small machine-only file, safe to delete and let it rebuild) as of when the row was last written, and if it grew, re-reads it and overwrites the row instead of leaving it stale. The trigger for this check is documented in `CLAUDE.md` so it survives across fresh sessions rather than depending on memory alone.

Rows written before 2026-07-08 summarize the old per-session `prompt-logs/YYYY-MM-DD-HH-MM.md` files (hand-appended turn by turn); that format is retired but those files and rows are kept as the historical record.

| Date | Summary |
|---|---|
| 2026-07-07 | Two sessions, no code changes. First session: explained VS Code Explorer file-status color-coding (yellow = modified tracked file, green = untracked new file). Second session: debugged and fixed the session-logging hook chain itself — traced a bug where the Stop hook's fallback logic picked the alphabetically-last file in prompt-logs/ (the EXAMPLE template) instead of the true current session file, due to the session not yet being registered in .session-log-map.json; fixed by registering the session id and correcting tracked file/size state. No commits. |
