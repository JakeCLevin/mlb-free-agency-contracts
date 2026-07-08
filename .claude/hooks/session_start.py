#!/usr/bin/env python3
"""Runs automatically at the start of every Claude Code session in this project.

Checks every earlier calendar day's prompt-logs/YYYY-MM-DD.md file (each one
built automatically by log_commit_transcript.py on every commit) against
docs/.ai-usage-log-state.json and, if any grew or were never summarized,
prints a reminder Claude Code injects directly into context -- so writing
that day's docs/ai-usage-log.md row can't be silently forgotten.
"""
import json
import os
import re
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)

LOG_DIR = "prompt-logs"
STATE_FILE = os.path.join("docs", ".ai-usage-log-state.json")

os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs("docs", exist_ok=True)

today_str = date.today().isoformat()
pattern = re.compile(r"^(\d{4}-\d{2}-\d{2})\.md$")

state = {}
if os.path.exists(STATE_FILE):
    try:
        with open(STATE_FILE) as f:
            state = json.load(f)
    except json.JSONDecodeError:
        state = {}

needs_attention = []
for fname in sorted(os.listdir(LOG_DIR)):
    m = pattern.match(fname)
    if not m:
        continue  # skips EXAMPLE-* files and anything else non-standard
    d = m.group(1)
    if d >= today_str:
        continue  # today's file, if any, is still in progress
    size = os.path.getsize(os.path.join(LOG_DIR, fname))
    if state.get(fname) != size:
        needs_attention.append(d)

if needs_attention:
    lines = [
        "SESSION LOGGING: the following prompt-log dates have new or changed content "
        "and need a docs/ai-usage-log.md row added or updated before addressing the "
        "user's first message (see CLAUDE.md's Session logging section):"
    ]
    for d in sorted(needs_attention):
        lines.append(f"- {d}: prompt-logs/{d}.md")
    lines.append(
        "After writing or updating each date's row, record prompt-logs/<date>.md's current "
        "byte size in docs/.ai-usage-log-state.json (create it if it doesn't exist yet)."
    )
    print(json.dumps({
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": "\n".join(lines),
        }
    }))
