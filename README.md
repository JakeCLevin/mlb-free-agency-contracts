# Starter Kit for Jake's Project

Read these in order:

1. **`SETUP.md`** — start here. It installs everything (GitHub, Python, VS Code + Claude Code, project packages).
2. **`CLAUDE.md`** — how Claude will work with you on this project, and how the logging system works. Claude reads this automatically at the start of every session.
3. **`docs/`** and **`prompt-logs/`** — example log files showing the format each one uses. They're clearly marked `EXAMPLE` — delete the example content and let real entries take over once the project actually starts.

This whole folder is meant to be moved out to its own place and turned into its own Git repo (see Step 2 of `SETUP.md`) — it isn't part of whatever project folder it's currently sitting inside.

## What belongs in this folder

**Stays here, gets committed to your GitHub repo** — this is the actual coding project:
- `CLAUDE.md`, `SETUP.md`, `README.md`, `requirements.txt`, `.gitignore`
- `.vscode/`, `.claude/` (editor settings and the logging hook — infrastructure, not content)
- `docs/decision-log.md`, `docs/ai-usage-log.md`, and everything in `prompt-logs/` once real entries replace the `EXAMPLE` ones — these are your own logs, not source material, and may even help satisfy an AI-use disclosure requirement if your assignment has one

**Lives locally in this folder, but never committed — `docs/references/`:** coding reference material, like a tutorial book with pybaseball examples. It's excluded from Git entirely via `.gitignore` rather than being copied into `CLAUDE.md` or committed to the repo. Claude Code can still read files here directly when it's actually relevant, since they're present on disk even though Git ignores them.
