# Worker threads

A local page for every Antigravity and DeepSeek Harness worker on this Mac: what each one and its subagents are doing, and a place to talk to them. Works for any project.

> Written for macOS and for the Antigravity and DeepSeek Harness versions we had in December 2026. It reads files that Antigravity saves for its own use, and those are not a public interface, so an update could break it. Unofficial; not made or endorsed by Google or DeepSeek.

**Open it:** http://localhost:4777, or double-click `Open Dashboard.command`, which also starts it if needed.

    ./dashboard.sh start | stop | status

It does not start by itself after a restart of the Mac. Stopping it cuts off threads that were started from it (they can be continued later); workers started elsewhere are not affected.

## What you can do

| Thread | See it | Message it |
|---|---|---|
| Started here with **New thread** | yes | yes, plus Stop, and Allow/Deny when it asks for permission |
| Started by Claude or a terminal (`agy ...`) | yes | yes; if it is busy the message waits until its current turn ends |
| DeepSeek Harness, started by a job's `coordinator/run.sh` | yes | yes; it goes out when the current turn ends. No Stop or permission buttons |
| A subagent | yes | write to its lead thread |
| Antigravity desktop app | yes | in the app itself |

Threads from the last 14 days are listed, grouped by folder. Threads in temporary folders are listed only while they run.

## For a coordinating Claude session

Nothing to set up: any `agy` run appears by itself, with the subagents it starts. To make a job easier to follow:

- Pass `--add-dir <job folder>`, and save output as `<job>/coordinator/NAME.jsonl` (`--output-format stream-json`), so failures show their reason.
- Notes in `<job>/coordinator/*.md` are shown beside the thread.
- Optional `<job>/coordinator/status.json`: `{"title": "...", "note": "...", "render_totals": {"renders/final": 960}}`. `render_totals` gives a progress bar and time left.
- If `<job>/coordinator/agy-settings.json` exists, messages sent from the page use those permission rules, with file edits allowed.
- **The person may message your worker from here.** Before continuing a conversation, check that it is not already running, and read any new user messages in its transcript.

## DeepSeek Harness jobs

Copy [`run.sh` and `dsh-patch.yml`](../films/forest-to-cell/deepseek/coordinator/) into the job's `coordinator/` folder and start workers with `coordinator/run.sh NAME PROMPTFILE`. The script adds the folder to a list that the dashboard reads, and `harness.py` shows its threads. `run.sh` lets the worker write files in the job folder and run commands without asking, so use it only in a folder you are happy to hand over.

## How it works

`records.py` reads Antigravity's saved conversations (`~/.gemini/antigravity-cli` and `~/.gemini/antigravity`, never written to), `ps`/`lsof` for what is alive, and the job folder for images. `sessions.py` drives threads through `agy acp`, the official Agent Client Protocol. `server.py` serves `web/`. Python standard library only.

States: **Working**, **Needs your answer**, **No activity** (10 minutes without output or CPU use), **Blocked** (a permission was refused and it gave up), **Failed**, **Stopped** (ended without a final message), **Finished** (it answered; send another message to continue).

## Privacy and safety

- Listens on 127.0.0.1 only, answers only to `localhost`, and takes actions only from its own page.
- New threads ask before edits and commands unless you choose otherwise. It never uses the "skip all permissions" option.
- Common key and password formats are replaced by `[hidden]`. That is pattern matching, so an unusual secret could still show.
- Own data: `~/Library/Application Support/worker-dashboard` (names, chosen models) and thumbnails in `~/Library/Caches/worker-dashboard`.
