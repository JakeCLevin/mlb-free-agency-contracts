#!/usr/bin/env python3
"""Runs on PostToolUse, matched to the Bash tool only.

Whenever a Bash call actually produces a git commit -- detected from git's
own "[branch hash] subject" success line, which only appears in a commit's
output, never from unrelated commands -- this reads the current session's
own transcript (the JSONL file Claude Code already keeps of every prompt
and response) and appends the verbatim exchanges since the last commit this
session logged to prompt-logs/YYYY-MM-DD.md, closing with a `**Commit:**
<hash> - <message>` line.

This is the entire session-logging mechanism now: there is no per-turn
hand-typed log. Because the log is built by reading the transcript Claude
Code itself already wrote, prompts and responses in it can't drift from
what was actually said (no paraphrasing, no forgotten turns) -- but it also
means a session that never results in a commit leaves no prompt-log trace,
since nothing ever triggers the export. That's an intentional tradeoff, not
a bug: see CLAUDE.md's Session logging section.

Only commits made by Claude running `git commit` through the Bash tool can
ever trigger this -- a commit made by clicking "Commit" in VS Code's GUI
never fires a PostToolUse hook at all, so it is inherently never logged,
without needing a prose rule asking Claude to avoid GUI commits.
"""
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(ROOT)

LOG_DIR = "prompt-logs"
STATE_FILE = os.path.join(".claude", "hooks", ".transcript-log-state.json")

COMMIT_SUCCESS_LINE = re.compile(r"^\[\S+(?:\s+\([^)]*\))?\s+[0-9a-f]{7,40}\]", re.MULTILINE)

# Text blocks that are wholly system-injected (slash-command echoes, IDE
# context, reminders) rather than something Jake actually typed. Each of
# these occupies its own dedicated content block in the transcript, never
# mixed in with real prompt text, so it's safe to drop the whole block.
SKIP_BLOCK_PREFIXES = (
    "<system-reminder>",
    "<local-command-caveat>",
    "<command-name>",
    "<command-message>",
    "<local-command-stdout>",
    "<command-stdout>",
    "<ide_opened_file>",
    "<ide_selection>",
    "<ide_diagnostics>",
)


def load_json(path, default):
    if not os.path.exists(path):
        return default
    try:
        with open(path) as f:
            return json.load(f)
    except json.JSONDecodeError:
        return default


def real_prompt_text(content):
    """Extract the human-typed text from a user message's content, if any."""
    if isinstance(content, str):
        blocks = [content]
    elif isinstance(content, list):
        blocks = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    else:
        return ""
    kept = [b for b in blocks if b.strip() and not b.strip().startswith(SKIP_BLOCK_PREFIXES)]
    return "\n\n".join(kept).strip()


def assistant_text(content):
    """Extract just the visible 'text' blocks (skip thinking/tool_use)."""
    if not isinstance(content, list):
        return ""
    parts = [b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"]
    return "".join(parts).strip()


def local_time(ts_iso):
    try:
        dt = datetime.fromisoformat(ts_iso.replace("Z", "+00:00"))
        return dt.astimezone().strftime("%H:%M")
    except (ValueError, AttributeError):
        return "??:??"


def main():
    raw = sys.stdin.read()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return

    if data.get("tool_name") != "Bash":
        return

    tool_response = data.get("tool_response")
    if isinstance(tool_response, dict):
        output_text = tool_response.get("stdout", "") + tool_response.get("stderr", "")
    else:
        output_text = str(tool_response or "")
    if not COMMIT_SUCCESS_LINE.search(output_text):
        return  # this Bash call wasn't a successful git commit

    session_id = data.get("session_id")
    transcript_path = data.get("transcript_path")
    if not session_id or not transcript_path or not os.path.exists(transcript_path):
        return

    try:
        hash_result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5
        )
        msg_result = subprocess.run(
            ["git", "log", "-1", "--pretty=%s"], cwd=ROOT, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return
    if hash_result.returncode != 0 or msg_result.returncode != 0:
        return
    commit_hash = hash_result.stdout.strip()
    commit_msg = msg_result.stdout.strip()

    state = load_json(STATE_FILE, {})
    session_state = state.get(session_id, {})
    if session_state.get("last_commit_hash") == commit_hash:
        return  # already logged this exact commit

    last_line = session_state.get("last_line", 0)

    with open(transcript_path) as f:
        all_lines = f.readlines()
    new_lines = all_lines[last_line:]

    turns = []
    prompt_text = None
    prompt_time = None
    response_parts = []

    def flush():
        if prompt_text is not None:
            turns.append((prompt_time, prompt_text, "\n\n".join(p for p in response_parts if p).strip()))

    for line in new_lines:
        line = line.strip()
        if not line:
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("isSidechain"):
            continue  # subagent-internal exchange, not a prompt from Jake
        etype = entry.get("type")
        if etype not in ("user", "assistant"):
            continue
        msg = entry.get("message")
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        ts = entry.get("timestamp", "")

        if role == "user":
            if entry.get("isMeta"):
                continue
            text = real_prompt_text(msg.get("content"))
            if not text:
                continue  # tool_result-only entry, or a pure system/IDE block
            flush()
            prompt_text = text
            prompt_time = ts
            response_parts = []
        elif role == "assistant":
            text = assistant_text(msg.get("content"))
            if text:
                response_parts.append(text)

    flush()

    os.makedirs(LOG_DIR, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    day_file = os.path.join(LOG_DIR, f"{today}.md")
    if not os.path.exists(day_file):
        with open(day_file, "w") as f:
            f.write(
                f"# Prompt log -- {today}\n\n"
                "Generated automatically from the Claude Code transcript, triggered on every "
                "commit -- see CLAUDE.md's \"Session logging\" section. Each block below is the "
                "verbatim prompt/response transcript since the previously logged commit, ending "
                "with the commit it produced.\n"
            )

    now_str = datetime.now().strftime("%H:%M")
    chunk = [f"\n## {now_str} -- commit {commit_hash}\n"]
    if turns:
        for ts, p, r in turns:
            chunk.append(f"\n### {local_time(ts)}\n**Prompt:** {p}\n\n**Response:** {r}\n")
    else:
        chunk.append("\n_(no new prompts since the previously logged commit)_\n")
    chunk.append(f"\n**Commit:** {commit_hash} -- {commit_msg}\n\n---\n")

    with open(day_file, "a") as f:
        f.write("".join(chunk))

    state[session_id] = {"last_line": len(all_lines), "last_commit_hash": commit_hash}
    with open(STATE_FILE, "w") as f:
        json.dump(state, f)


if __name__ == "__main__":
    main()
