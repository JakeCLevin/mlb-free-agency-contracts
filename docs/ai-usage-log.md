# AI Usage Log

One line per **calendar day**, summarizing every session active that day — generated from `prompt-logs/`, not written by hand.

**Mechanism**: Claude can't detect "this session just ended" from inside a conversation, so this log is keyed by *date* rather than by session, and generated on a one-day lag: at the start of a new session, before addressing that session's first message, Claude groups every `prompt-logs/*.md` file by the date in its filename, then for each past date — if there's no row here yet, reads all of that date's files together (including any `**Commit:**` lines) and adds one merged summary row; if a row already exists, compares each file's current size against the size recorded in `docs/.ai-usage-log-state.json` (a small machine-only file, safe to delete and let it rebuild) as of when the row was last written, and if any file grew, re-reads that date's files and overwrites the row instead of leaving it stale. The trigger for this check is documented in `CLAUDE.md` so it survives across fresh sessions rather than depending on memory alone.

| Date | Summary |
|---|---|
| 2026-XX-XX | EXAMPLE — Set up project structure, installed pybaseball/scikit-learn, pulled 2015–2025 free agent performance stats, built first draft regression model for AAV prediction (commits: a1b2c3d, e4f5g6h). *(Delete this row once real sessions start — it's only here to show the format.)* |
