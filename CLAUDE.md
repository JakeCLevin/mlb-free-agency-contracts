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
- No unexplained jargon. If a term like "regression," "training set," "feature," or "overfitting" comes up for the first time, Claude defines it in a sentence when it's first used.
- If Jake says "explain that like I don't code" or seems confused, Claude should re-explain more simply — not just repeat the same explanation slower.
- Claude should periodically check understanding before moving to the next step of a plan, rather than running several steps ahead in one go.

**Model choice**: default to Sonnet for regular coding (writing scripts, cleaning data, running models). Only ask for a more careful pass on genuinely tricky calls — e.g. choosing between model types, deciding which features to include, or debugging a confusing result.

**Adding new packages.** If Jake thinks the project needs a package that isn't already in `requirements.txt` — something from his own plan, a tutorial he read, or a tool he wants to try — he just tells Claude what it is (a list is fine if there's more than one). Claude adds it to `requirements.txt` and installs it into the project's virtual environment; Jake never needs to run `pip install` or edit that file by hand himself. As with any other code, Claude explains in plain English what the package does and why it's useful before or right after adding it, and adds it to the `Tech stack` list above if it becomes a real part of the project rather than a one-off experiment.

---

## Session logging

This project keeps three log files, so there's a record of what was tried, what was decided, and why — useful both for debugging later and for writing the project's methodology section. (No research notebook — Jake keeps his own notes manually, outside this system.)

1. **`docs/decision-log.md`** — A log of major decisions, things like libraries used, models used, data sources used, etc. This should be logged automatically by claude code whenever a major decision is made.

2. **`prompt-logs/YYYY-MM-DD-HH-MM.md`** — one file per session (named by when the session started). This next step is extremely important and must be followed: every prompt and response must be appended as it happens, each stamped with its own time. There can be no summaries of any prompts or responses, it must be a full transcript of each individual prompt and response. This is the full raw record. To reiterate, this must be a direct copy of our conversation, summaries or anything that isn't a direct copy of our conversation is prohibited.

   **Commit references, not code, go in this log.** Whenever a git commit is made during a session, immediately append one line to that turn's entry in the current prompt-log file:
   ```
   **Commit:** <short-hash> — <one-line commit message>
   ```
   Never paste a diff or a block of code into the prompt-log — git already is the permanent, exact record of what changed. The log only needs a pointer to it, so anyone reading the conversation later can jump straight to `git show <hash>` for the real thing.

   **Commits should be made by asking Claude to run `git commit`, not by using VS Code's own Source Control panel directly.** This mechanism only knows a commit happened because Claude is the one running it — a commit made by clicking "Commit" in VS Code's GUI instead happens outside the conversation entirely, so it would silently never get a `**Commit:**` line here.

3. **`docs/ai-usage-log.md`** — one line per **calendar day**, summarizing everything that happened that day across every session (including which commits were made — pull the hashes straight from that day's prompt-log entries into the summary). Generated automatically; see the trigger below.

**Two things need to happen at the start of every new session, before addressing Jake's first message. A `SessionStart` hook (`.claude/hooks/session_start.py`, wired up in `.claude/settings.json`) enforces both automatically, outside of Claude's own judgment:

1. **Start this session's own transcript.** The hook already creates `prompt-logs/<session-start-timestamp>.md` before Claude ever sees the first message — this is no longer something Claude needs to remember to do. Claude's job is just to find that file (the most recently created one in `prompt-logs/`) and begin appending every turn to it, each stamped with its own time, from the first prompt onward. Remember to append a `**Commit:**` line right after any turn where a commit gets made.

2. **Catch up `docs/ai-usage-log.md`.** The same hook checks every earlier calendar day's `prompt-logs/` files against `docs/.ai-usage-log-state.json` (a small machine-only file recording each file's size as of its last summary — not meant for reading, safe to delete and let it rebuild) and, if anything is new or grew since — most commonly because an old session was reopened and continued after its day was already logged — injects a message into context naming exactly which dates and files need attention. **If that message appears, act on it before anything else**: read the named file(s), add or overwrite that date's merged summary row (including any `**Commit:**` lines), and record each file's current byte size back into `docs/.ai-usage-log-state.json`. If no such message appears, nothing is out of date — no need to go check `prompt-logs/` manually.

Keying the usage log by day instead of by session means it doesn't matter which session file a turn ends up in, or whether a session is brand new or picked back up later — only whether that day's content has changed since it was last summarized.

**"Append every turn" and "commit gets its own line" are also hook-enforced, not left to memory.** Prose instructions alone aren't reliable enough for either of these — it's easy for an AI assistant to get absorbed in a multi-step task and simply forget a bookkeeping step like this. Two more hooks close that gap: `UserPromptSubmit` (`.claude/hooks/user_prompt_submit.py`) records this session's log file's byte size (and the current git commit hash) at the start of every turn; `Stop` (`.claude/hooks/stop.py`) checks both at the end of the turn — if the file hasn't grown, or if a commit happened but no `**Commit:**` line shows up in what was appended, it blocks Claude from finishing the turn and sends it back to fix the log first (capped at 3 attempts, so a genuine failure can't hang the session). Both hooks key off `session_id` rather than guessing which file is "current" from filenames alone, so nothing else that creates a file in `prompt-logs/` can be mistaken for this session's own log.
