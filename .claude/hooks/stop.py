#!/usr/bin/env python3
"""Runs on Stop (every time Claude finishes a turn, including /clear,
/resume, /compact) — the harness-enforced half of two CLAUDE.md Session
logging rules: (1) every turn gets appended to this session's prompt-log
file, and (2) if a git commit happened during the turn, a `**Commit:**
<hash> — <message>` line shows up in what was appended, on its own line,
not buried in prose. Capped at MAX_BLOCKS retries so a genuine failure
(wrong file tracked, permissions issue, etc.) can't loop forever — after
that it gives up and lets the turn end with a visible warning instead of
hanging the session.

Reads its own session_id's entry out of .turn-log-state.json (written by
user_prompt_submit.py, keyed by session_id) rather than a single flat
entry — otherwise a concurrent session's own Stop/UserPromptSubmit cycle
would silently clobber this session's tracking, or vice versa.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)

LOG_DIR = "prompt-logs"
STATE_FILE = os.path.join(".claude", "hooks", ".turn-log-state.json")
MAX_BLOCKS = 3

session_id = None
try:
    raw = sys.stdin.read()
    if raw.strip():
        session_id = json.loads(raw).get("session_id")
except (json.JSONDecodeError, ValueError):
    pass

key = session_id or "_unknown"

if not os.path.exists(STATE_FILE):
    # No baseline recorded (e.g. this is the very first hook invocation in
    # this install) — fail open rather than block on a check that was
    # never actually armed for this turn.
    raise SystemExit(0)

try:
    with open(STATE_FILE) as f:
        all_state = json.load(f)
except json.JSONDecodeError:
    raise SystemExit(0)

turn_state = all_state.get(key)
if not turn_state:
    raise SystemExit(0)

tracked_file = turn_state.get("file")
size_before = turn_state.get("sizeAtTurnStart", 0)
head_before = turn_state.get("headAtTurnStart")
block_count = turn_state.get("blockCount", 0)

if not tracked_file:
    raise SystemExit(0)

path = os.path.join(LOG_DIR, tracked_file)
current_size = os.path.getsize(path) if os.path.exists(path) else 0
grew = current_size > size_before

appended_text = ""
if grew:
    with open(path) as f:
        f.seek(size_before)
        appended_text = f.read()

head_now = None
try:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5
    )
    if result.returncode == 0:
        head_now = result.stdout.strip()
except (OSError, subprocess.SubprocessError):
    pass

# Only check for a commit line if we can actually tell a commit happened —
# missing head_before/head_now (e.g. git unavailable) means "can't tell,"
# not "no commit," so this fails open rather than false-blocking.
commit_happened = bool(head_before and head_now and head_before != head_now)
commit_line_missing = commit_happened and "**Commit:**" not in appended_text

if grew and not commit_line_missing:
    raise SystemExit(0)  # appended, and any commit that happened got its line

if block_count >= MAX_BLOCKS:
    if not grew:
        warning = f"prompt-logs/{tracked_file} still wasn't appended after {MAX_BLOCKS} attempts this turn — check it manually."
    else:
        warning = f"A commit happened this turn but prompt-logs/{tracked_file} still has no **Commit:** line after {MAX_BLOCKS} attempts — check it manually."
    print(json.dumps({"systemMessage": warning}))
    raise SystemExit(0)

turn_state["blockCount"] = block_count + 1
all_state[key] = turn_state
with open(STATE_FILE, "w") as f:
    json.dump(all_state, f)

if not grew:
    reason = (
        f"Session-logging check: prompt-logs/{tracked_file} hasn't grown "
        f"since this turn started, so this turn's prompt/response hasn't "
        f"been appended to it yet. Append it now (per CLAUDE.md's Session "
        f"logging section), then finish."
    )
else:
    reason = (
        f"Session-logging check: a git commit happened this turn but "
        f"prompt-logs/{tracked_file} doesn't have a `**Commit:** <hash> — "
        f"<message>` line for it (on its own line, not folded into prose). "
        f"Add it now (per CLAUDE.md's Session logging section), then finish."
    )

print(json.dumps({"decision": "block", "reason": reason}))
