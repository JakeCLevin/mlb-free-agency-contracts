# Setup Guide

Written for **macOS on an Intel Mac** (not Apple Silicon/M-series). A couple of steps below call that out specifically where the chip actually matters — everywhere else, standard Mac instructions apply either way.

Do these in order — every later step assumes the earlier ones are already done.

## Quick checklist

- [ ] Chose a permanent home for this project folder on your Mac
- [ ] GitHub account + Git installed and configured, repo created, first commit pushed and confirmed
- [ ] Python 3.11 installed
- [ ] VS Code installed, project opened as a workspace, extensions installed
- [ ] Project virtual environment created and packages installed
- [ ] Ran the final check to confirm everything's working
- [ ] Tested that the logging hooks actually work

---

## 1. Choose where this project lives on your computer

Decide now where this whole folder will live permanently. Once Git and VS Code are set up pointing at it, moving it later can confuse both — so pick a spot before going further.

A simple, standard choice: a `Projects` folder in your home folder.

1. Open Finder and go to your home folder — press `Cmd+Shift+H`, or click your username in the Finder sidebar. It's the folder with a little house icon.
2. If you don't already have one, make a new folder here called `Projects`: right-click an empty area → New Folder (or `Cmd+Shift+N`), then name it `Projects`.
3. Move (or copy) this entire folder — the one containing this `SETUP.md` file — into `Projects`. Give it its real, final name now if you renamed it.

From here on, whenever this guide says "in this folder" or "in Terminal here," it means wherever you just put this project.

**Getting Terminal into the right folder** — this trick works every time and doesn't require typing out a path by hand: open Terminal, type `cd ` (that's `cd` followed by one space — don't press Enter yet), then drag the project folder from Finder directly onto the Terminal window. It will automatically fill in the full path for you. Now press Enter. To double check it worked, type `ls` and press Enter — you should see this project's files listed (`CLAUDE.md`, `SETUP.md`, `requirements.txt`, etc.).

---

## 2. GitHub and Git

**Create a GitHub account** at [github.com](https://github.com) if you don't have one.

**Install Git**: in Terminal (already in your project folder from Step 2), type `git --version`. If it's not already installed, macOS will offer to install the Xcode Command Line Tools, which include Git — click Install and accept the license agreement. This can take a few minutes and may open its own small progress window; just wait for it to finish, then run `git --version` again to confirm.

**Tell Git who you are** (one-time setup, run in Terminal):
```
git config --global user.name "Your Name"
git config --global user.email "your-github-email@example.com"
```
Use the same email address you signed up for GitHub with, so your work gets correctly credited to your account.

**Connect Git to your GitHub account** — the easiest way is the GitHub CLI:
- Install it from [cli.github.com](https://cli.github.com/) (the macOS installer package works on Intel).
- Run `gh auth login` and follow the prompts (choose GitHub.com, HTTPS, and log in via browser when asked).

**Turn this folder into a Git repository, make your first commit, and push it to GitHub** — run these one at a time, in Terminal, in this project folder:
```
git init -b main
git add .
git commit -m "Initial commit"
gh repo create your-project-name --private --source=. --remote=origin --push
```
On the last line, replace `your-project-name` with a short name for your repo — letters, numbers, and hyphens only, no spaces (e.g. `baseball-free-agent-predictor`). This one command creates a private repository on your GitHub account, links it to this folder, and pushes your first commit to it, all in one step. (Private is the safer default — you can always make it public later.)

**Confirm it actually worked** — don't just assume it did:
```
gh repo view --web
```
This opens your new repository in your browser. You should see all of this project's files listed there (`CLAUDE.md`, `SETUP.md`, `docs/`, and so on). If you see them, the link between this folder and GitHub is working.

---

## 3. Python

**Install Python 3.11.** This project's main data package, `pybaseball`, is officially tested on Python 3.8–3.11 — newer Python versions (3.12+) aren't guaranteed to work with it yet, so 3.11 is the safe choice rather than whatever the newest version is.

- Download from [python.org/downloads](https://www.python.org/downloads/) — pick a 3.11.x release. Python.org's Mac installer is a single "universal2" package that runs natively on both Intel and Apple Silicon, so there's nothing special to pick for an Intel Mac — just download and run it.
- Verify it worked: open a fresh Terminal window and run `python3 --version`. It should print `Python 3.11.x`. (If it says "command not found," close Terminal completely and reopen it — the installer sometimes needs a fresh window to take effect — then try again.)

**Create a virtual environment** for this project — this keeps its packages separate from anything else Python-related on your computer, so nothing conflicts. Make sure Terminal is inside your project folder (Step 2's `cd` trick) before running this:
```
python3 -m venv venv
```
**Activate it**:
```
source venv/bin/activate
```
You'll know it worked because your terminal prompt will show `(venv)` at the start of the line.

**You won't actually have to type this every time.** Once VS Code is set up in the next section, opening a terminal *inside VS Code* activates this environment for you automatically — the command above is just what's happening behind the scenes. You'd only need to type it yourself if you open a separate, plain Terminal.app window instead of using VS Code's built-in one.

---

## 4. VS Code

**Why VS Code and not Cursor?** Cursor (a popular AI-focused code editor) can technically run the Claude Code extension too, but it comes with its own separate built-in AI assistant already turned on — meaning two different AI systems live in the same window, which gets confusing fast for a first project. There are also documented cases of Cursor's own updates breaking the Claude Code extension (lost panels, needing manual reinstalls). Plain VS Code is Anthropic's officially supported target for the Claude Code extension, it's free, and it only has one AI assistant in it — simpler and more reliable for getting started. If you outgrow it later, Cursor is still there as an option, but there's no reason to start with the added complexity.

**Install VS Code**: go to [code.visualstudio.com/download](https://code.visualstudio.com/download) and download the **Universal** build (the default option) — it runs natively on Intel Macs, no need to pick the Intel-specific build separately. Open the downloaded file and drag VS Code into Applications.

**Open it for the first time**: double-click VS Code in Applications. macOS will likely show a security prompt saying it was downloaded from the internet and asking if you're sure you want to open it — click **Open**. You only need to do this once.

**Install these three extensions** (in VS Code: press `Cmd+Shift+X` to open the Extensions panel, search for each by name, click Install):

1. **Claude Code** (publisher: Anthropic) — puts Claude directly inside VS Code as a chat panel next to your files, so you can prompt Claude and watch it edit code in the same window. Sign in with your Claude account when prompted (Pro, Max, Team, or Console — no separate API key needed).
2. **Python** (publisher: Microsoft) — gives VS Code proper Python support (syntax highlighting, error checking, run buttons).
3. **Jupyter** (publisher: Microsoft) — lets you open and run `.ipynb` notebook files directly in VS Code, which is how you'll do most of the exploratory data/model work.

**Open this project as a workspace**: File → Open Folder → select this project's folder (the one containing this `SETUP.md`, wherever you put it in Step 2). VS Code will notice the `.vscode/extensions.json` file already in this folder and pop up a prompt offering to install all three recommended extensions at once — accept that instead of installing them one by one if you see it.

This folder also already includes a `.vscode/settings.json` that points VS Code at the virtual environment from Step 4 automatically (`venv`), so once that environment exists, VS Code should pick the right Python interpreter without you having to set it manually. If it doesn't: `Cmd+Shift+P` → "Python: Select Interpreter" → choose the one inside `venv`.

**This is also what makes activation automatic.** With that interpreter selected, any terminal you open inside VS Code (Terminal menu → New Terminal, or `` Ctrl+` ``) will already show `(venv)` at the prompt — no need to type `source venv/bin/activate` yourself. Running a script with the Run button, or picking a kernel when you open a Jupyter notebook, uses that same environment directly and doesn't involve "activation" at all. Use VS Code's own terminal for everything in this guide from here on, rather than a separate Terminal.app window, to get this benefit.

---

## 5. Project packages

With your virtual environment activated (you should see `(venv)` in your terminal), install everything this project needs:
```
pip install -r requirements.txt
```
This will take a minute or two and print a lot of text as each package downloads — that's normal, not an error. When it's done, you'll see your terminal prompt return with no red text or the word "error" above it.

Here's what's in `requirements.txt` and why:

| Package | What it's for |
|---|---|
| `pandas`, `numpy` | Loading and cleaning data tables — the basic toolkit almost every data project needs |
| `pybaseball` | Pulls real MLB performance stats (Statcast, Baseball Reference, FanGraphs) without you having to scrape those sites yourself |
| `requests`, `beautifulsoup4`, `lxml` | For scraping contract data (length, AAV) from sites `pybaseball` doesn't cover — pybaseball is stats-only, it doesn't track contracts |
| `scikit-learn` | The machine learning library — builds the baseline prediction models |
| `xgboost` | A stronger, more capable model type (gradient-boosted trees) than scikit-learn's basics — included from the start since it's part of Jake's plan, even though early exploration may still start with the simpler scikit-learn models first |
| `matplotlib`, `seaborn` | Charts and graphs, for exploring the data and for your final write-up |
| `jupyter`, `ipykernel` | Lets you run notebooks — code in small, runnable chunks with visible output, better for learning and exploring than one long script |
| `python-dotenv` | Keeps any passwords/API keys out of your code (in a `.env` file that never gets uploaded to GitHub) — you likely won't need this right away; Claude will walk you through creating that file if and when your project actually needs an API key |

**A note on scraping courtesy**: whatever site you scrape contract data from, do it slowly (a short pause between requests) and check the site's `robots.txt` / terms of use first — Claude should build this in by default when it writes scraping code, but it's worth knowing why.

**Need a package that isn't in this list?** This is just the starting set. If you come across something else your project needs later — from your own plan, a tutorial, or anything else — you don't need to touch `requirements.txt` or run `pip install` yourself. Just tell Claude what you want to add and it'll add it to `requirements.txt` and install it for you (see `CLAUDE.md`'s "Adding new packages" note).

**Confirm everything installed correctly** by running this in the same terminal:
```
python3 -c "import pandas, pybaseball, sklearn, xgboost; print('All good!')"
```
If it prints `All good!` with nothing else, every package is installed and working. If you see red text mentioning "No module named," something didn't install — re-run `pip install -r requirements.txt` and watch for errors this time.

---

## 6. Before your first real session

Read `CLAUDE.md` in this folder — it explains how Claude will work with you on this project (you drive, Claude builds and explains) and how the logging system works. It should already have real content in the "Project plan," "Rules & Ethical Requirements," and "Deliverables" sections from Step 1 — if any of those still have bracketed placeholder text in them, go back and finish Step 1 before starting real work.

The `docs/` and `prompt-logs/` folders have example files showing the format each log uses — once your real project starts, replace the example rows with real ones (they're clearly marked).

There's also a `.claude/settings.json` and three scripts in `.claude/hooks/` already set up in this folder — nothing for you to configure. Together they automatically create each session's log file, remind Claude if a day's summary needs updating, and make sure Claude actually appends every turn (and a `**Commit:**` line whenever it commits) instead of just being reminded to and possibly forgetting. Step 8 below walks through checking that all of this is actually working before you start relying on it.

---

## 7. Test that the logging hooks actually work

Don't skip this — it only takes a few minutes, and it's much easier to fix a logging problem before you've done real work than after. Do these in order, in your first real Claude Code session:

1. **Say anything to Claude** (e.g. "hi"). A new file should appear in `prompt-logs/`, named `YYYY-MM-DD-HH-MM.md` for right now, starting with a line like `# Session started ...`. If you don't see a new file, something's wrong with the setup — don't continue until this works.
2. **See if Claude gets stopped from skipping the log.** This one's a little unusual to test on purpose: ask Claude to do something small, and see what happens when it tries to finish without having added anything to that session's log file. You shouldn't see Claude just stop normally — it should get sent back automatically with a message about the log not having grown, and then go add an entry before actually finishing. If Claude's response just ends normally with nothing added to the log file, the check isn't working.
3. **Make a real commit.** Ask Claude directly: *"Make a small change and commit it."* (Always ask Claude to run the commit — don't use VS Code's Source Control panel yourself for this test; `CLAUDE.md` explains why that distinction matters.) After that turn, open the current file in `prompt-logs/` and confirm it has a line that looks like:
   ```
   **Commit:** a1b2c3d — Some short description
   ```
   on its own line, not folded into the middle of a paragraph. If a commit happened but this line is missing, Claude should have gotten sent back to add it automatically — same as step 2 — before you ever see the turn "finish" without it.
4. **Try `/clear` or `/compact`.** Confirm the current log file still looks complete afterward — nothing should get silently cut off or skipped.
5. **Clean up the example files.** Delete `prompt-logs/EXAMPLE-2026-07-07-14-00.md` and replace the example rows in `docs/decision-log.md` and `docs/ai-usage-log.md` with real ones once you're actually underway — they're clearly marked, just delete the example content when the real thing starts replacing it.

If all five check out, the logging system is doing its job automatically, and you shouldn't have to think about it again unless something changes.
