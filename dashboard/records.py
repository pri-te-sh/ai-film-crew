"""Reads what Antigravity already saves about its conversations. Never writes to it."""
import json
import os
import re
import sqlite3
import subprocess
import time
from urllib.parse import unquote

from common import HOME, arg, clean, epoch, mtime, read_tail, seconds

GEMINI = os.environ.get("WORKER_DASHBOARD_GEMINI_DIR", os.path.join(HOME, ".gemini"))
SOURCES = {"cli": os.path.join(GEMINI, "antigravity-cli"), "app": os.path.join(GEMINI, "antigravity")}
UUID = re.compile(r"^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$")
IMAGES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".exr", ".tif", ".tiff"}
VIDEOS = {".mp4", ".mov", ".webm", ".m4v"}
SKIP_DIRS = {".git", "node_modules", "__pycache__", ".venv", "venv", "env", "Pods", "DerivedData", "site-packages", "build", "dist"}


def conversations():
    """Every saved conversation, main threads and subagents, from the CLI and the desktop app."""
    found = {}
    for source, folder in SOURCES.items():
        path = os.path.join(folder, "conversation_summaries.db")
        if not os.path.exists(path):
            continue
        # Without a -wal file nobody has the database open, and "immutable" reads it without creating one.
        mode = "mode=ro" if os.path.exists(path + "-wal") else "mode=ro&immutable=1"
        db = sqlite3.connect("file:%s?%s" % (path, mode), uri=True, timeout=1)
        try:
            rows = db.execute(
                "select conversation_id, title, last_modified_time, workspace_uris, status, parent_conversation_id, "
                "agent_name, not_fully_idle, step_count from conversation_summaries").fetchall()
        except sqlite3.Error:
            continue
        finally:
            db.close()
        for conv, title, modified, uris, status, parent, agent, unsettled, steps in rows:
            # The app lists the CLI's conversations too, so only take those whose records are in this folder.
            if not UUID.match(conv) or not os.path.isdir(os.path.join(folder, "brain", conv)):
                continue
            try:
                uri = json.loads(uris)[0]
            except (ValueError, IndexError, TypeError):
                uri = ""
            found[conv] = {"id": conv, "title": title, "at": epoch(modified) or 0, "parent": parent or None,
                           "agent": agent, "root": unquote(uri[7:]).rstrip("/") if uri.startswith("file://") else "",
                           "db_running": status.endswith("_RUNNING") or bool(unsettled), "source": source, "steps": steps}
    return found


class Processes:
    """Which agy processes are alive, and which conversation each one is working on."""

    def __init__(self):
        self.conversation = {}
        self.missed = {}

    def scan(self):
        out = subprocess.run(["/bin/ps", "-axo", "pid=,ppid=,%cpu=,etime=,command="],
                             capture_output=True, text=True, errors="replace").stdout
        rows, children, app = {}, {}, False
        for line in out.splitlines():
            parts = line.split(None, 4)
            if len(parts) < 5:
                continue
            pid, ppid = int(parts[0]), int(parts[1])
            rows[pid] = {"pid": pid, "cpu": float(parts[2]), "age": seconds(parts[3]), "command": parts[4]}
            children.setdefault(ppid, []).append(pid)
            app = app or "/Antigravity.app/Contents/MacOS/Antigravity" in parts[4]

        live = {}
        for pid, row in rows.items():
            words = row["command"].split()
            if os.path.basename(words[0]) != "agy":
                continue
            conv = self.conversation.get(pid)
            if not conv and time.time() - self.missed.get(pid, 0) > 4:
                conv = self.find_conversation(pid)
                self.missed[pid] = time.time()
            if not conv:
                continue
            self.conversation[pid] = conv
            busy, queue = [], list(children.get(pid, []))
            while queue:
                child = queue.pop()
                queue += children.get(child, [])
                # Helpers (MCP servers) start together with agy; real work starts later.
                if rows[child]["age"] < row["age"] - 15 and "mcp" not in rows[child]["command"].lower():
                    busy.append(rows[child])
            live[conv] = {"pid": pid, "busy": busy, "cpu": sum(b["cpu"] for b in busy),
                          "headless": any(w in ("-p", "--print", "--prompt") for w in words)}
        self.conversation = {p: c for p, c in self.conversation.items() if p in rows}
        self.missed = {p: t for p, t in self.missed.items() if p in rows}
        return {"cli": live, "app": app}

    @staticmethod
    def find_conversation(pid):
        out = subprocess.run(["/usr/sbin/lsof", "-nP", "-p", str(pid)],
                             capture_output=True, text=True, errors="replace").stdout
        found = re.findall(r"/conversations/([0-9a-f\-]{36})\.db", out)
        return found[0] if found else None


HEADER = re.compile(r"^(?:(?:Created|Completed) At: .*\n?)+")
QUIET_TOOLS = {"update_steps", "update_focus", "read_board", "swarm_wait"}


def tool_label(name, args):
    base = os.path.basename(str(args.get("Path") or ""))
    if name == "run_command":
        return args.get("toolSummary") or "Ran a command"
    if name == "read_file":
        return ("Looked at " if os.path.splitext(base)[1].lower() in IMAGES else "Read ") + base
    if name == "write_file":
        return "Wrote " + base
    if name == "edit_file":
        return "Edited " + base
    if name == "call_mcp_tool":
        return "Used {}: {}".format(args.get("ServerName", "a tool"), str(args.get("ToolName", "")).replace("_", " "))
    if name == "search_web":
        return "Searched the web: " + str(args.get("query", ""))
    if name == "webview_browser":
        return args.get("intention") or "Used the browser"
    if name == "generate_image":
        return "Made an image: " + str(args.get("ImageName", ""))
    if name == "invoke_subagent":
        return "Started a subagent: " + str(args.get("Role") or args.get("TypeName") or "")
    if name == "swarm":
        return " ".join(str(args.get(k)) for k in ("action", "name") if args.get(k)).capitalize() + " (team)"
    if name in ("send_message", "post_message"):
        return "Sent a message to " + ("the team" if name == "post_message" else "another agent")
    if name == "manage_task":
        return "Checked a background task"
    if name == "ask_question":
        return "Asked a question"
    return args.get("toolSummary") or name.replace("_", " ").capitalize()


class Transcript:
    """One conversation. Parsed again only when its file changes."""

    def __init__(self, conv, source):
        base = os.path.join(SOURCES[source], "brain", conv, ".system_generated")
        self.path = os.path.join(base, "logs", "transcript.jsonl")
        self.full_path = os.path.join(base, "logs", "transcript_full.jsonl")
        self.tasks = os.path.join(base, "tasks")
        self.team = os.path.join(base, "swarm")
        self.agents = os.path.join(base, "subagents")
        self.stamp, self.steps, self.whole, self.data = None, {}, {}, None

    def read(self, root):
        try:
            st = os.stat(self.path)
            stamp = (st.st_size, st.st_mtime)
        except OSError:
            stamp = (0, 0)
        if stamp != self.stamp or self.data is None:
            steps = {}
            if stamp[0]:
                with open(self.path, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        try:
                            entry = json.loads(line)
                            steps[int(entry["step_index"])] = entry
                        except (ValueError, KeyError, TypeError):
                            continue    # half-written last line
            self.steps, self.stamp = steps, stamp
            self.data = self.parse(root)
        return self.data

    def full(self, index):
        """The short transcript cuts long texts and arguments; the full one has them."""
        if index not in self.whole:
            self.whole[index] = {}
            try:
                with open(self.full_path, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        if '"step_index":%d,' % index in line[:60]:
                            self.whole[index] = json.loads(line)
            except (OSError, ValueError):
                pass
        return self.whole[index]

    def content(self, index):
        step = self.steps[index]
        if "content" in (step.get("truncated_fields") or []):
            return self.full(index).get("content") or step.get("content") or ""
        return step.get("content") or ""

    def parse(self, root):
        out = {"items": [], "plan": [], "focus": None, "model": None, "tokens": 0, "blocked": 0, "final": None,
               "started": None, "turn_started": None, "first": "", "open": None, "files": {}, "error": None}
        items, order = out["items"], sorted(self.steps)
        for i in order:
            s = self.steps[i]
            at, kind = epoch(s.get("created_at")) or 0, s.get("type")
            out["started"] = out["started"] or at
            if kind == "USER_INPUT":
                text = self.content(i)
                m = re.search(r"<USER_REQUEST>\s*(.*?)\s*(?:</USER_REQUEST>|\Z)", text, re.S)
                raw = (m.group(1) if m else text).strip()
                text = clean(raw, root, 12000)
                out["first"] = out["first"] or text
                out["turn_started"], out["final"], out["error"], out["blocked"] = at, None, None, 0
                items.append({"id": "u%d" % i, "at": at, "kind": "user", "text": text, "raw": raw})
            elif kind == "SYSTEM_MESSAGE":
                m = re.search(r"\[Message\].*?sender=(\S+).*?content=(.*?)\s*(?:</SYSTEM_MESSAGE>|\Z)", self.content(i), re.S)
                if m and UUID.match(m.group(1)):
                    items.append({"id": "m%d" % i, "at": at, "kind": "agent", "from": m.group(1), "text": clean(m.group(2), root, 6000)})
            elif kind == "ERROR_MESSAGE":
                out["error"] = clean(s.get("error") or self.content(i), root, 1500)
                items.append({"id": "e%d" % i, "at": at, "kind": "error", "text": out["error"]})
            elif kind == "PLANNER_RESPONSE":
                self.planner(i, s, at, root, out, order[-1])
        return out

    def planner(self, i, s, at, root, out, last):
        items = out["items"]
        out["model"] = s.get("model") or out["model"]
        out["tokens"] += s.get("output_tokens") or 0
        out["error"] = None
        if s.get("thinking"):
            items.append({"id": "t%d" % i, "at": at, "kind": "thought", "text": clean(s["thinking"], root, 3000)})
        calls = s.get("tool_calls") or []
        if s.get("content"):
            text = clean(self.content(i), root, 16000)
            items.append({"id": "s%d" % i, "at": at, "kind": "say", "text": text})
            out["final"] = None if calls else text
        for n, call in enumerate(calls):
            args = {k: arg(v) for k, v in (call.get("args") or {}).items()}
            name, where = call.get("name", "tool"), i + 1 + n
            if name == "update_steps":
                steps = args.get("steps")
                if not isinstance(steps, list):
                    whole = self.full(i).get("tool_calls") or []
                    steps = arg((whole[n].get("args") or {}).get("steps")) if n < len(whole) else None
                if isinstance(steps, list):
                    out["plan"] = [{"title": clean(p.get("title", ""), root, 200), "status": p.get("status", "pending")}
                                   for p in steps if isinstance(p, dict)]
            if name == "update_focus" and args.get("focus"):
                out["focus"] = clean(args["focus"], root, 200)
            result = self.steps.get(where)
            if result is not None and result.get("type") == "PLANNER_RESPONSE":
                result = None
            item = {"id": "c%d" % where, "at": at, "kind": "tool", "tool": name, "status": "done",
                    "label": clean(tool_label(name, args), root, 220)}
            if name == "run_command":
                item["command"] = clean(args.get("CommandLine", ""), root, 1500)
            if name in ("write_file", "edit_file") and args.get("Path"):
                path = str(args["Path"])
                rel = clean(path, root, 300)
                old = out["files"].get(rel, {"path": rel, "changes": 0})
                out["files"][rel] = dict(old, at=at, changes=old["changes"] + 1)
            if name == "ask_question":
                qs = args.get("questions")
                if isinstance(qs, list):
                    item["note"] = clean("\n".join(str(q.get("question", "")) for q in qs if isinstance(q, dict)), root, 1500)
            if name in ("send_message", "post_message"):
                item["note"] = clean(args.get("Message") or args.get("text") or "", root, 4000)
            if result is None:
                item["status"] = "open" if where > last else "done"
            else:
                body = result.get("content") or ""
                item["at"] = epoch(result.get("created_at")) or at
                done = re.search(r"^Completed At: (\S+)", body, re.M)
                if done:
                    item["took"] = max(0, round((epoch(done.group(1)) or item["at"]) - item["at"]))
                if name == "invoke_subagent":
                    child = re.search(r'"conversationId":\s*"([0-9a-f\-]{36})"', body)
                    item["child"] = child.group(1) if child else None
                if result.get("status") == "ERROR":
                    denied = "permission check failed" in body or "denied permission" in body
                    item["status"] = "blocked" if denied else "failed"
                    out["blocked"] += denied
                elif result.get("status") == "RUNNING":
                    item["status"] = "open"
                    item["log"] = where
                code = re.search(r"^Command exited with code (-?\d+)", HEADER.sub("", body), re.M)
                if code and code.group(1) != "0":
                    item["status"], item["exit"] = "failed", int(code.group(1))
                item["output"] = len(HEADER.sub("", body).strip()) > 3
            if name in QUIET_TOOLS:
                continue
            if item["status"] == "open":
                out["open"] = item
            items.append(item)

    def output(self, item_id, root, limit=20000):
        where = int(item_id[1:])
        step = self.steps.get(where) or {}
        text = ""
        if step.get("status") == "RUNNING":
            text = read_tail(os.path.join(self.tasks, "task-%d.log" % where), 24000)
        text = HEADER.sub("", text or (self.content(where) if step else ""))
        text = re.sub(r"^Command exited with code -?\d+\.\s*(?:Command output:\n)?", "", text)
        return clean(text, root, limit, tail=True)

    def log_path(self, item):
        return os.path.join(self.tasks, "task-%d.log" % item["log"]) if item and item.get("log") else None

    def board(self, root):
        out = []
        for line in read_tail(os.path.join(self.team, "board.jsonl"), 300000).splitlines()[-80:]:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            at = epoch(d.get("time"))
            out.append({"id": d.get("seq"), "agent": d.get("agent", ""), "at": at, "text": clean(d.get("text", ""), root, 5000)})
        return out

    def descriptor(self, child):
        """What the parent wrote down about a subagent: its role and whether it was ended."""
        try:
            with open(os.path.join(self.agents, child + ".json"), encoding="utf-8") as f:
                d = json.load(f)
            return {"role": d.get("subagentDescriptor", {}).get("role", ""), "state": d.get("state", "")}
        except (OSError, ValueError, AttributeError):
            return {}


def media(root, since):
    """Images and videos in the folder changed since the thread began, with hard limits so it stays cheap."""
    images, videos, groups, seen = [], [], {}, 0
    if not root or root == "/" or root == HOME or HOME.startswith(root + "/") or not os.path.isdir(root):
        return {"images": [], "videos": [], "sets": []}
    deadline, stack = time.time() + 0.5, [root]
    while stack and seen < 40000 and time.time() < deadline:
        try:
            entries = list(os.scandir(stack.pop()))
        except OSError:
            continue
        for e in entries:
            seen += 1
            try:
                if e.name.startswith("."):
                    continue
                if e.is_dir(follow_symlinks=False):
                    if e.name not in SKIP_DIRS and not e.name.endswith((".app", ".xcassets", ".framework")):
                        stack.append(e.path)
                    continue
                ext = os.path.splitext(e.name)[1].lower()
                if ext not in IMAGES and ext not in VIDEOS:
                    continue
                st = e.stat(follow_symlinks=False)
                if st.st_mtime < since or not st.st_size:
                    continue
                rel = os.path.relpath(e.path, root)
                (images if ext in IMAGES else videos).append({"path": rel, "at": st.st_mtime})
                if ext in IMAGES:
                    groups.setdefault(os.path.dirname(rel) or ".", []).append(st.st_mtime)
            except OSError:
                continue
    sets, now = [], time.time()
    for folder, times in groups.items():
        times.sort(reverse=True)
        recent = times[:12]
        pace = (recent[0] - recent[-1]) / (len(recent) - 1) if len(recent) > 2 else None
        sets.append({"folder": folder, "count": len(times), "at": recent[0], "pace": pace,
                     "active": now - recent[0] < max(60, (pace or 0) * 4)})
    key = lambda m: -m["at"]
    images = [i for i in images if now - i["at"] > 0.7]
    return {"images": sorted(images, key=key)[:40], "videos": sorted(videos, key=key)[:6],
            "sets": sorted(sets, key=key)[:8]}


def expected_frames(command):
    """Frame count from Blender's own flags: -s START -e END."""
    start, end = re.search(r"\s-s\s+(\d+)", command or ""), re.search(r"\s-e\s+(\d+)", command or "")
    return int(end.group(1)) - (int(start.group(1)) if start else 1) + 1 if end else None


def coordinator_files(root):
    """A coordinating Claude session keeps its notes, and an optional status.json, in <job>/coordinator/."""
    folder, extra, notes = os.path.join(root, "coordinator"), {}, []
    if not root or not os.path.isdir(folder):
        return None
    try:
        with open(os.path.join(folder, "status.json"), encoding="utf-8") as f:
            data = json.load(f)
            extra = data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        pass
    try:
        paths = [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith(".md")]
    except OSError:
        paths = []
    for p in sorted(paths, key=mtime, reverse=True)[:6]:
        notes.append({"name": os.path.basename(p), "at": mtime(p), "text": clean(read_tail(p, 16000), root, 16000, tail=True)})
    return {"title": extra.get("title"), "note": extra.get("note"), "render_totals": extra.get("render_totals"), "notes": notes}


def recorded_result(root, conv, since):
    """The CLI's own closing record, if its output was saved in coordinator/."""
    folder = os.path.join(root, "coordinator")
    try:
        paths = [os.path.join(folder, n) for n in os.listdir(folder) if n.endswith((".json", ".jsonl"))]
    except OSError:
        return {}
    for path in sorted(paths, key=mtime, reverse=True):
        if mtime(path) < since:
            break       # belongs to an earlier message in the same conversation
        for line in reversed(read_tail(path, 200000).splitlines()):
            if conv not in line or '"status"' not in line:
                continue
            try:
                data = json.loads(line)
            except ValueError:
                continue
            for d in [data] + [v for v in data.values() if isinstance(v, dict)]:
                if d.get("conversation_id") == conv and isinstance(d.get("status"), str):
                    return {"status": d["status"], "error": d.get("error"), "denied": len(d.get("denied_actions") or []),
                            "interrupted": d.get("finished_reason") == "interrupted" or d.get("error") == "interrupted"}
    return {}
