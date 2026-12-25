"""DeepSeek Harness workers. Each job has its own folder with coordinator/run.sh, which saves every turn as
coordinator/NAME.jsonl and lists the job folder in RUNS. A message from the page is left in coordinator/inbox/<session>.txt:
run.sh picks it up when the current turn ends, or is started for it when the worker is idle."""
import glob
import json
import os
import re
import subprocess

from common import HOME, clean, mtime

RUNS = os.path.join(HOME, "Library", "Application Support", "worker-dashboard", "harness-roots.txt")
SESSION = re.compile(r"^session-[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$")
LABELS = {"read": "Read ", "write": "Wrote ", "edit": "Edited ", "glob": "Looked for files ", "grep": "Searched "}
_heads = {}


def head(path):
    if path not in _heads:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                first = json.loads(f.readline())
            if first.get("type") == "session" and SESSION.match(first["sessionId"]):
                _heads[path] = first["sessionId"]
        except (OSError, ValueError, KeyError):
            return None
    return _heads.get(path)


def sessions():
    """Every harness worker started through a job's run.sh: session -> its turn files, oldest first."""
    found = {}
    try:
        with open(RUNS, encoding="utf-8") as f:
            roots = sorted({line.strip() for line in f if line.strip()})
    except OSError:
        return found
    for root in roots:
        for path in glob.glob(os.path.join(root, "coordinator", "*.jsonl")):
            conv = head(path)
            if conv:
                found.setdefault(conv, {"root": root, "files": []})["files"].append(path)
    for conv, d in found.items():
        d["files"].sort(key=started)
    return found


def started(path):
    try:
        with open(path[:-6] + ".start", encoding="utf-8") as f:
            return float(f.read())
    except (OSError, ValueError):
        return mtime(path)


def ended(path):
    try:
        with open(path[:-6] + ".err", encoding="utf-8", errors="replace") as f:
            m = re.search(r"^exit (\d+) after", f.read(), re.M)
        return int(m.group(1)) if m else None
    except OSError:
        return None


def rows():
    out = {}
    for conv, d in sessions().items():
        last = d["files"][-1]
        out[conv] = {"id": conv, "title": "", "at": max(mtime(last), started(last)), "parent": None, "agent": "", "root": d["root"],
                     "db_running": ended(last) is None, "source": "harness", "steps": 0, "files": d["files"]}
    return out


class HarnessTranscript:
    def __init__(self, conv, files):
        self.conv, self.files, self.path = conv, files, files[-1]
        self.stamp, self.data, self.outputs = None, None, {}

    def read(self, root):
        self.path = self.files[-1]
        stamp = [(p, mtime(p), os.path.getsize(p)) for p in self.files] + [mtime(self.path[:-6] + ".err")]
        if stamp != self.stamp:
            self.stamp, self.data = stamp, self.parse(root)
        return self.data

    def parse(self, root):
        out = {"items": [], "plan": [], "focus": None, "model": None, "tokens": 0, "blocked": 0, "final": None, "started": None,
               "turn_started": None, "first": "", "open": None, "files": {}, "error": None}
        self.outputs, n = {}, 0
        for path in self.files:
            begin, end = started(path), mtime(path)
            out["started"] = out["started"] or begin
            out.update(turn_started=begin, final=None, error=None, open=None)
            try:
                with open(path[:-6] + ".txt", encoding="utf-8", errors="replace") as f:
                    raw = f.read().strip()
            except OSError:
                raw = ""
            out["first"] = out["first"] or clean(raw, root, 12000)
            n += 1
            out["items"].append({"id": "u%d" % n, "at": begin, "kind": "user", "text": clean(raw, root, 12000), "raw": raw})
            calls = {}
            with open(path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    try:
                        e = json.loads(line)
                    except ValueError:
                        continue    # half-written last line
                    n, at, kind = n + 1, e.get("at") or end, e.get("type")
                    if kind == "thinking":
                        out["items"].append({"id": "t%d" % n, "at": at, "kind": "thought", "text": clean(e.get("text", ""), root, 3000)})
                    elif kind == "text":
                        out["final"] = clean(e.get("text", ""), root, 16000)
                        out["items"].append({"id": "s%d" % n, "at": at, "kind": "say", "text": out["final"]})
                    elif kind == "tool_call":
                        out["final"] = None
                        self.call(e, n, at, root, out, calls)
                    elif kind == "tool_result" and e.get("callId") in calls:
                        item = calls[e["callId"]]
                        text = e.get("result") if isinstance(e.get("result"), str) else json.dumps(e.get("result"))
                        self.outputs[item["id"]] = text or ""
                        item.update(status="done" if e.get("status") == "completed" else "failed", at=at, output=len(text or "") > 3)
                        out["open"] = None
                    elif kind == "status" and e.get("usage"):
                        out["tokens"] += e["usage"].get("outputTokens") or 0
                    elif kind == "final" and (e.get("reason") or {}).get("kind") not in (None, "completed"):
                        out["error"] = clean(json.dumps(e["reason"]), root, 800)
            if ended(path) and not out["final"]:
                out["error"] = out["error"] or "The harness ended early. See the .err file in the coordinator folder."
        try:
            with open(os.path.join(self.files[0].rsplit("/coordinator/", 1)[0], "coordinator", "dsh-patch.yml"), encoding="utf-8") as f:
                m = re.search(r"^\s+model:\s*(\S+)", f.read(), re.M)
            out["model"] = m.group(1) if m else None
        except OSError:
            pass
        return out

    def call(self, e, n, at, root, out, calls):
        name, args = e.get("tool", "tool"), e.get("input") if isinstance(e.get("input"), dict) else {}
        path = str(args.get("file_path") or args.get("path") or "")
        label = LABELS.get(name, "").strip() and LABELS[name] + (os.path.basename(path) or str(args.get("pattern") or ""))
        item = {"id": "c%d" % n, "at": at, "kind": "tool", "tool": name, "status": "open",
                "label": clean(label or args.get("description") or name.replace("_", " ").capitalize(), root, 220)}
        if name == "bash":
            item["command"] = clean(args.get("command", ""), root, 1500)
        if name in ("write", "edit") and path:
            rel = clean(path, root, 300)
            out["files"][rel] = {"path": rel, "at": at, "changes": out["files"].get(rel, {"changes": 0})["changes"] + 1}
        if name == "todo_write" and isinstance(args.get("todos"), list):
            out["plan"] = [{"title": clean(t.get("content", ""), root, 200), "status": t.get("status", "pending")}
                           for t in args["todos"] if isinstance(t, dict)]
            return
        calls[e.get("callId")] = item
        out["items"].append(item)
        out["open"] = item

    def output(self, item_id, root, limit=20000):
        return clean(self.outputs.get(item_id, ""), root, limit, tail=True)

    def log_path(self, item):
        return None

    def board(self, root):
        return []

    def descriptor(self, child):
        return {}


def processes(ps_rows):
    """Sessions whose run.sh is alive. ps_rows: pid -> command line."""
    return [c for c in ps_rows.values() if "coordinator/run.sh" in c]


def inbox(row):
    return os.path.join(row["root"], "coordinator", "inbox", row["id"] + ".txt")


def waiting(row):
    try:
        with open(inbox(row), encoding="utf-8") as f:
            text = f.read().strip()
        return [text] if text else []
    except OSError:
        return []


def send(row, text):
    path = inbox(row)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(text + "\n\n")
    if not row["db_running"]:
        subprocess.Popen([os.path.join(row["root"], "coordinator", "run.sh"), "--inbox", row["id"]], cwd=row["root"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def unqueue(row):
    try:
        os.unlink(inbox(row))
    except OSError:
        pass
