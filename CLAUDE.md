# Jake's Baseball Free Agent Project — Instructions

Science research project: predict MLB free agent contract terms (contract length and total contract value) using historical player performance statistics and machine learning.

## Project plan

Jake defines the research question, hypotheses, data sources, and overall approach — Claude does not invent project direction on its own. Once Jake has written up his plan (research question, what data he'll use, what he's trying to predict and why, what "success" looks like), paste or describe it here so every session starts from the same shared understanding:

> 
Research Question:
How accurately can an XGBoost model, using sabermetric and biographical features predict the total dollar value and length of MLB free agent contracts.

Methodology:
1.	Data Acquisition: Compile a list of MLB free agents from the 2021–2026 offseasons. For each player, gather advanced performance statistics from sites like but not limited to FanGraphs, Baseball Savant, and Pitcher List for the three seasons preceding free agency, along with age, primary position, years of MLB service time, any awards the player has previously won, and other individual player variables. Omit contracts and statistics from the shortened 2020 season to avoid outlier 60-game performances greatly impacting model accuracy. Record each signed contract's length and total value from Spotrac and Cot's Baseball Contracts.

2.	Data Cleaning: Standardize player identifiers across sources. Adjust historical dollar values to present-day equivalents using year-over-year growth of MLB's Competitive Balance Tax threshold and year-over-year growth of the total MLB payroll as inflation proxies. Remove any players who signed minor league deals from the dataset.

3.	Feature Selection, Model Training, & Hyperparameter Tuning for Length Predictor: Construct a feature set spanning only advanced metrics and biographical/contextual variables. Apply Recursive Feature Elimination with Cross-Validation (RFECV). Train a baseline Linear Regression model and an XGBoost model on the features selected by RFECV. This will be modeled separately for batters and pitchers as the important features should vary greatly between them. Tune the XGBoost model's hyperparameters (learning rate, max depth, number of estimators, and regularization terms) using RandomizedSearchCV followed by GridSearchCV. Then finally let the model predict the length of free agency contracts.

4.	Model Embedment: The predicted length value for each player will then be embedded, acting as a feature in the model that predicts the total value of the contract in dollars. 

5.	Feature Selection, Model Training, & Hyperparameter Tuning for Total Value Predictor: Step 3 will be repeated with the exact same feature selection and hyperparameter optimization mechanisms, with the target now being total contract value, not length. 


What Success Look Like:
Success for this project means that this model is the most accurately published predictor of MLB free agency contracts. I am aware that MLB teams have their own proprietary models that use their own proprietary data that will likely outperform this model, and that won't change the successfulness of this project. To go a step further, this project would be a monumental success if evaluation metrics like R^2 (R-squared) reach the 0.8-0.9 range, showing that it is extremely predictive. Although having this project as a monumental success would be awesome, the main goal is to be the best published predictor of MLB free agency contracts.


---

## Rules & Ethical Requirements

Constraints from Jake's assignment that Claude must actually follow while coding — not the full rules/ethics documents themselves, just the parts that affect how Claude should work.

**Rules on using AI while coding:**

> The assignment clearly states that AI can be used to code for this assignment, but it comes with certain logs and precautions. Using AI to write code is acceptable, but only with explicit citation stating which portions of the code were AI generated and with a log of the prompts. Although AI can write the code, I have to be able to understand every single line and aspect of the code, how it functions, and why it is necessary to the completion and development of the model.

**Ethical requirements relevant to code (data collection, scraping, handling):**

> The physical assignment mentions nothing about the ethics about gathering data or scraping. With that being said, it is extremely important to only gather and/or scrape data in allowable ways. Never gather or scrape data in violation of any Terms of Service or robots.txt files. Always abide by the rules set by the company and the web page when collecting and scraping the data for this project. To be clear, I am using this data for an academic purpose and not for any commercial use, but some data might still not be allowed to be collected or there might be restrictions, and please follow them.

---

## Deliverables

What Jake actually has to turn in, split by whether it's something Claude Code helps produce or not — so Claude doesn't spend time on things outside its job here, and doesn't miss things that are.

**Code deliverables (Claude Code helps produce these):**

> Code, charts and graphs, a prompt log, a decision log, and an AI usage log, and potentially an app where you can enter a player's name and then display a contract prediction.

**Written/presentation deliverables (Claude Code is not involved — happens in Cowork or elsewhere):**

> The paper, posters, PowerPoints, and a lab notebook

---

## Tech stack

- Python 3.11
- `pybaseball` — pulls player performance stats (Baseball Reference, FanGraphs, Statcast)
- `requests` + `beautifulsoup4` — for scraping free-agent contract data (length, AAV) from public sources not covered by pybaseball, e.g. Spotrac or similar sites
- `pandas` / `numpy` — data cleaning and manipulation
- `scikit-learn` — machine learning models (regression, to predict contract length and AAV)
- `xgboost` — gradient-boosted tree model, a stronger option than scikit-learn's basics for this kind of prediction problem; included from the start since Jake's plan calls for it
- `matplotlib` / `seaborn` — charts for the write-up/presentation
- Jupyter notebooks — for exploring data and models step by step, so results are visible as you go, not just hidden in a script
- Git + GitHub — version control and backup

See `SETUP.md` for how to install all of this.

**Reference material**: `docs/references/` holds local-only reference files (e.g. Jake's *Learning to Code with Baseball* PDF, with pybaseball usage examples) — check it if stuck on a pybaseball-specific question, no need to read it otherwise. This folder is gitignored on purpose (see `.gitignore`) and never gets committed — unlike the project's own logs and code, it's someone else's material kept around for local reference, not project content.

---

## Working with Claude Code on this project

**Jake drives, Claude builds.** Jake brings the plan, the questions, and the direction. Claude writes the code, but only under Jake's prompting — not by deciding on its own what to build next.

**Jake is not a programmer, and understanding the code is part of the point of this project** (it's going in a research write-up, not just something that has to "work"). So for every non-trivial piece of code:
- Claude explains **what it does and why**, in plain English, before or right after writing it — not just code comments, but a real explanation in the conversation.
- **Every script needs in-depth comments in the code itself** (as of 2026-07-14) — not just the conversational explanation. Jake needs to be able to open the file on his own, later, without this conversation in front of him, and follow what each part does and why it's there line by line. A one-line docstring at the top isn't enough on its own; comment the meaningful steps throughout the script, in plain language, not just what the line does but why it's needed.
- No unexplained jargon. If a term like "regression," "training set," "feature," or "overfitting" comes up for the first time, Claude defines it in a sentence when it's first used.
- If Jake says "explain that like I don't code" or seems confused, Claude should re-explain more simply — not just repeat the same explanation slower.
- Claude should periodically check understanding before moving to the next step of a plan, rather than running several steps ahead in one go.

**Model choice**: default to Sonnet for regular coding (writing scripts, cleaning data, running models). Only ask for a more careful pass on genuinely tricky calls — e.g. choosing between model types, deciding which features to include, or debugging a confusing result.

**Everything Claude does has to be written as code first, and Jake reviews it before it runs.** (As of 2026-07-14.) This isn't limited to tasks that "involve code" — any time Jake asks Claude to do something, Claude's way of doing it is to write a script file for it. No doing things directly instead (ad hoc shell one-liners, editing files by hand outside a script, calling tools straight to accomplish the actual task) — the script *is* how the task gets done. Claude writes the script, shows it to Jake, and waits for Jake to review it before running it or acting on its output. Only run it once Jake has actually reviewed it and said to proceed — reviewing and approving to run are two separate steps, and a go-ahead on one isn't a go-ahead on the other. This applies every time, not just for one-off or risky tasks.

**Adding new packages.** If Jake thinks the project needs a package that isn't already in `requirements.txt` — something from his own plan, a tutorial he read, or a tool he wants to try — he just tells Claude what it is (a list is fine if there's more than one). Claude adds it to `requirements.txt` and installs it into the project's virtual environment; Jake never needs to run `pip install` or edit that file by hand himself. As with any other code, Claude explains in plain English what the package does and why it's useful before or right after adding it, and adds it to the `Tech stack` list above if it becomes a real part of the project rather than a one-off experiment.

---

## Session logging

This project keeps three log files, so there's a record of what was tried, what was decided, and why — useful both for debugging later and for writing the project's methodology section. (No research notebook — Jake keeps his own notes manually, outside this system.)

**As of 2026-07-08 this uses a different mechanism than earlier sessions did.** Older `prompt-logs/YYYY-MM-DD-HH-MM.md` files (one per session, hand-appended turn by turn) are kept as-is for the historical record, but nothing appends to them anymore and that format is retired. Everything from here on is generated automatically straight from the Claude Code transcript, not typed by hand — see below.

1. **`docs/decision-log.md`** — A log of major decisions, things like libraries used, models used, data sources used, etc. This should be logged automatically by claude code whenever a major decision is made. Unaffected by the change described below.

2. **`prompt-logs/YYYY-MM-DD.md`** — one file per **calendar day** (no time in the filename — distinguishes these at a glance from the old per-session files). Nobody types into this file. A `PostToolUse` hook (`.claude/hooks/log_commit_transcript.py`, matched to the Bash tool, wired up in `.claude/settings.json`) watches every Bash call Claude makes. When one of them is a `git commit` that actually succeeded — detected from git's own `[branch hash] subject` line in its output, not by guessing at the command text — the hook reads this session's own transcript file (the JSONL file Claude Code already keeps of every prompt and response) and appends every real user prompt and every visible piece of Claude's response since the last commit *this session* logged, verbatim, closing with:
   ```
   **Commit:** <short-hash> — <one-line commit message>
   ```
   Because this is read straight out of the transcript Claude Code itself wrote, there's no way for a prompt or response in this log to be paraphrased, summarized, or dropped — it's a mechanical export, not something Claude composes.

   **This only fires for commits Claude makes by running `git commit` through its own Bash tool.** A commit made by clicking "Commit" in VS Code's GUI never triggers a `PostToolUse` hook at all (Claude Code only runs hooks around its own tool calls), so those commits are inherently invisible to this mechanism — not because of a prose rule asking Claude to avoid the GUI, but because there's structurally no hook for Claude to have run.

   **The tradeoff to know about:** a session that never results in a commit leaves no trace in `prompt-logs/` at all, since nothing ever triggers the export. Discussion-only sessions (explaining a concept, debugging out loud with no code change) simply won't appear here. If that ever needs to change, ask Claude to export the current session's transcript by hand instead of waiting on a commit.

3. **`docs/ai-usage-log.md`** — one line per **calendar day**, summarizing everything that happened that day (including which commits were made — pull the hashes straight from that day's `prompt-logs/YYYY-MM-DD.md` file into the summary). Generated automatically; see the trigger below.

**At the start of every new session, before addressing Jake's first message**, a `SessionStart` hook (`.claude/hooks/session_start.py`) checks every earlier calendar day's `prompt-logs/YYYY-MM-DD.md` file against `docs/.ai-usage-log-state.json` (a small machine-only file recording each file's size as of its last summary — not meant for reading, safe to delete and let it rebuild) and, if any grew or are new since — most commonly because a commit landed on a day that was already summarized — injects a message into context naming exactly which dates need attention. **If that message appears, act on it before anything else**: read the named file(s), add or overwrite that date's summary row, and record each file's current byte size back into `docs/.ai-usage-log-state.json`. If no such message appears, nothing is out of date — no need to check `prompt-logs/` manually.

Keying the usage log by day means it doesn't matter how many commits happened that day or across how many sessions — only whether that day's `prompt-logs/YYYY-MM-DD.md` content has changed since it was last summarized.
