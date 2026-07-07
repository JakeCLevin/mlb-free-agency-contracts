#!/usr/bin/env python3
"""Runs on UserPromptSubmit — records the current session's prompt-log
file's byte size, and the current git commit hash, before this turn
begins, so stop.py (the Stop hook) can tell whether (a) the turn actually
got appended to the log, and (b) if a commit happened during the turn,
whether a `**Commit:**` line was added for it. Paired with stop.py to
enforce both the "append every turn" and "commit gets its own log line"
rules from CLAUDE.md's Session logging section — rules that would
otherwise depend on Claude remembering to follow a prose instruction.

Keyed by session_id (from session_start.py's .session-log-map.json), not
"most recently created file in prompt-logs/" — a filename-guessing version
of this can be fooled by anything else that creates a newer file in that
same directory. Falls back to the old heuristic only if no mapping exists
yet (e.g. this hook was added mid-session, before any SessionStart had a
chance to record one), so a fresh install still degrades gracefully
instead of crashing.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)

LOG_DIR = "prompt-logs"
STATE_FILE = os.path.join(".claude", "hooks", ".turn-log-state.json")
SESSION_MAP_FILE = os.path.join(".claude", "hooks", ".session-log-map.json")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(os.path.dirname(STATE_FILE), exist_ok=True)

session_id = None
try:
    raw = sys.stdin.read()
    if raw.strip():
        session_id = json.loads(raw).get("session_id")
except (json.JSONDecodeError, ValueError):
    pass

current_file = None
if session_id and os.path.exists(SESSION_MAP_FILE):
    try:
        with open(SESSION_MAP_FILE) as f:
            session_map = json.load(f)
        current_file = session_map.get(session_id)
    except json.JSONDecodeError:
        pass

if current_file and not os.path.exists(os.path.join(LOG_DIR, current_file)):
    current_file = None  # mapping pointed at a file that's since vanished

if not current_file:
    # Fallback: most-recently-created file, same heuristic as before.
    md_files = sorted(f for f in os.listdir(LOG_DIR) if f.endswith(".md"))
    current_file = md_files[-1] if md_files else None

size = os.path.getsize(os.path.join(LOG_DIR, current_file)) if current_file else 0

# Best-effort — a missing/broken git repo just means the commit-line check
# is skipped for this turn rather than failing the hook entirely.
head_at_turn_start = None
try:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5
    )
    if result.returncode == 0:
        head_at_turn_start = result.stdout.strip()
except (OSError, subprocess.SubprocessError):
    pass

# Turn-state is keyed by session_id too, so a concurrent session's own
# UserPromptSubmit/Stop cycle can't stomp on this session's tracking.
state = {}
if os.path.exists(STATE_FILE):
    try:
        with open(STATE_FILE) as f:
            state = json.load(f)
    except json.JSONDecodeError:
        state = {}

key = session_id or "_unknown"
state[key] = {
    "file": current_file,
    "sizeAtTurnStart": size,
    "headAtTurnStart": head_at_turn_start,
    "blockCount": 0,
}

with open(STATE_FILE, "w") as f:
    json.dump(state, f)
