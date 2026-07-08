# AI Usage Log

One line per **calendar day**, summarizing every session active that day — generated from `prompt-logs/`, not written by hand.

**Mechanism**: Claude can't detect "this session just ended" from inside a conversation, so this log is keyed by *date* rather than by session, and generated on a one-day lag: at the start of a new session, before addressing that session's first message, Claude groups every `prompt-logs/*.md` file by the date in its filename, then for each past date — if there's no row here yet, reads all of that date's files together (including any `**Commit:**` lines) and adds one merged summary row; if a row already exists, compares each file's current size against the size recorded in `docs/.ai-usage-log-state.json` (a small machine-only file, safe to delete and let it rebuild) as of when the row was last written, and if any file grew, re-reads that date's files and overwrites the row instead of leaving it stale. The trigger for this check is documented in `CLAUDE.md` so it survives across fresh sessions rather than depending on memory alone.

| Date | Summary |
|---|---|
| 2026-07-07 | Two sessions, no code changes. First session: explained VS Code Explorer file-status color-coding (yellow = modified tracked file, green = untracked new file). Second session: debugged and fixed the session-logging hook chain itself — traced a bug where the Stop hook's fallback logic picked the alphabetically-last file in prompt-logs/ (the EXAMPLE template) instead of the true current session file, due to the session not yet being registered in .session-log-map.json; fixed by registering the session id and correcting tracked file/size state. No commits. |
