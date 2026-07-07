#!/usr/bin/env python3
"""Runs automatically at the start of every Claude Code session in this project.

1. Deterministically creates this session's own prompt-logs/<timestamp>.md file,
   so it's never left to chance whether Claude remembers to.
2. Records which file belongs to which session_id in .session-log-map.json, so
   user_prompt_submit.py/stop.py can find "this session's" file reliably even
   if something else creates a newer file in prompt-logs/ in between.
3. Checks every earlier calendar day's prompt-log files against docs/.ai-usage-log-state.json
   and, if any grew or were never summarized, prints a reminder Claude Code injects
   directly into context — so this can't be silently forgotten either.
"""
import json
import os
import re
import sys
from datetime import datetime, date

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)

LOG_DIR = "prompt-logs"
STATE_FILE = os.path.join("docs", ".ai-usage-log-state.json")
SESSION_MAP_FILE = os.path.join(".claude", "hooks", ".session-log-map.json")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs("docs", exist_ok=True)

# --- 0. Read session_id from stdin, if provided ---
session_id = None
try:
    raw = sys.stdin.read()
    if raw.strip():
        session_id = json.loads(raw).get("session_id")
except (json.JSONDecodeError, ValueError):
    pass

# --- 1. Create this session's own transcript file ---
now = datetime.now()
timestamp = now.strftime("%Y-%m-%d-%H-%M")
session_file = os.path.join(LOG_DIR, f"{timestamp}.md")
if not os.path.exists(session_file):
    with open(session_file, "w") as f:
        f.write(f"# Session started {now.strftime('%Y-%m-%d %H:%M')}\n")

# --- 2. Record the session_id -> filename mapping ---
if session_id:
    session_map = {}
    if os.path.exists(SESSION_MAP_FILE):
        try:
            with open(SESSION_MAP_FILE) as f:
                session_map = json.load(f)
        except json.JSONDecodeError:
            session_map = {}
    session_map[session_id] = f"{timestamp}.md"
    with open(SESSION_MAP_FILE, "w") as f:
        json.dump(session_map, f)

# --- 3. Find prior days whose files are new or grew since last summarized ---
today_str = date.today().isoformat()
pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})-\d{2}-\d{2}\.md$")

files_by_date = {}
for fname in sorted(os.listdir(LOG_DIR)):
    m = pattern.match(fname)
    if not m:
        continue  # skips EXAMPLE-* files and anything else non-standard
    d = m.group(1)
    if d >= today_str:
        continue  # today's (and any future-dated) session is still in progress
    files_by_date.setdefault(d, []).append(fname)

state = {}
if os.path.exists(STATE_FILE):
    try:
        with open(STATE_FILE) as f:
            state = json.load(f)
    except json.JSONDecodeError:
        state = {}

needs_attention = {}
for d, fnames in files_by_date.items():
    for fname in fnames:
        size = os.path.getsize(os.path.join(LOG_DIR, fname))
        if state.get(fname) != size:
            needs_attention.setdefault(d, []).append(fname)

if needs_attention:
    lines = [
        "SESSION LOGGING: the following prompt-log dates have new or changed content "
        "and need a docs/ai-usage-log.md row added or updated before addressing the "
        "user's first message (see CLAUDE.md's Session logging section):"
    ]
    for d in sorted(needs_attention):
        lines.append(f"- {d}: {', '.join(needs_attention[d])}")
    lines.append(
        "After writing or updating each date's row, record each listed file's current "
        "byte size in docs/.ai-usage-log-state.json (create it if it doesn't exist yet)."
    )
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": "\n".join(lines),
        }
    }))
