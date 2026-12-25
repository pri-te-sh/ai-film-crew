#!/usr/bin/env python3
"""A local home for worker threads (Antigravity and DeepSeek Harness): see every worker and subagent, and talk to them.

Localhost only, standard library only. See README.md.
"""
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from common import HOME, clean, mtime
from records import (IMAGES, UUID, VIDEOS, Processes, Transcript, conversations, coordinator_files, expected_frames,
                     media, recorded_result)
from sessions import MODES, Hub, Problem
import harness

PORT = int(os.environ.get("WORKER_DASHBOARD_PORT", "4777"))
HERE = os.path.dirname(os.path.abspath(__file__))
THUMBS = os.path.join(HOME, "Library", "Caches", "worker-dashboard")
DAYS_SHOWN = 14
QUIET_AFTER = 10 * 60   # seconds without any sign of life before a thread counts as stalled
TEMPORARY = ("/tmp/", "/private/tmp/", "/private/var/folders/", "/var/folders/")
TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
         ".gif": "image/gif", ".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/quicktime",
         ".webm": "video/webm"}


def digest(data):
    return hashlib.sha1(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


class Watcher:
    def __init__(self):
        self.lock = threading.RLock()
        self.hub = Hub()
        self.hub.busy_elsewhere = self.busy_elsewhere
        self.processes = Processes()
        self.transcripts, self.cache = {}, {}

    def cached(self, key, ttl, make):
        hit = self.cache.get(key)
        if hit and time.time() - hit[0] < ttl:
            return hit[1]
        value = make()
        self.cache[key] = (time.time(), value)
        return value

    # ---- the list of threads

    def scan(self):
        """All recent threads with their state. Cheap: transcripts are only read again when they change."""
        with self.lock:
            return self.cached("scan", 1, self.scan_now)

    def scan_now(self):
        now = time.time()
        live = self.cached("live", 1.5, self.processes.scan)
        rows = dict(conversations())
        rows.update(self.cached("harness", 1.5, harness.rows))
        for conv, session in list(self.hub.sessions.items()):
            if conv not in rows:        # just started, not in Antigravity's own list yet
                rows[conv] = {"id": conv, "title": "", "at": session.started, "parent": None, "agent": "", "steps": 0,
                              "root": session.root, "db_running": True, "source": "cli"}
        for row in rows.values():
            top, hops = row, 0
            while top["parent"] in rows and hops < 8:
                top, hops = rows[top["parent"]], hops + 1
            row["top"] = top["id"]
        active = set(live["cli"]) | set(self.hub.sessions) | set(self.hub.waiting)
        newest = {}
        for row in rows.values():
            newest[row["top"]] = max(newest.get(row["top"], 0), row["at"])
        keep = {}
        for conv, row in rows.items():
            top = rows[row["top"]]
            if top["id"] not in active:
                if now - newest[top["id"]] > DAYS_SHOWN * 86400 or (top["root"] + "/").startswith(TEMPORARY):
                    continue
            keep[conv] = row
        for conv in sorted(keep, key=lambda c: c != keep[c]["top"]):    # parents first: subagents depend on them
            self.judge(keep[conv], keep, live, now)
        for row in keep.values():
            row["kids"] = [k["id"] for k in keep.values() if k["parent"] == row["id"]]
        self.transcripts = {c: t for c, t in self.transcripts.items() if c in keep}
        return keep

    def transcript(self, row):
        if row["id"] not in self.transcripts:
            self.transcripts[row["id"]] = (harness.HarnessTranscript(row["id"], row["files"]) if row["source"] == "harness"
                                           else Transcript(row["id"], row["source"]))
        if row["source"] == "harness":
            self.transcripts[row["id"]].files = row["files"]
        return self.transcripts[row["id"]]

    def judge(self, row, rows, live, now):
        """Fill in state, title and what the thread is doing."""
        tr = self.transcript(row)
        data = tr.read(row["root"])
        row["at"] = max(row["at"], 0) or mtime(tr.path)     # brand new rows have no time yet
        session, process = self.hub.get(row["id"]), live["cli"].get(row["id"])
        saved, top = self.hub.store.get(row["id"]), rows.get(row["top"], row)
        running = self.still_running(data["open"], tr, process)
        cpu = process["cpu"] if process else 0
        last = max(mtime(tr.path), row["at"] if row["db_running"] else 0, mtime(tr.log_path(running) or "") if running else 0,
                   now if cpu > 3 else 0, session.used if session else 0) or row["at"]
        state, reason = "finished", ""
        if session and (session.turn or session.asks):
            working = True
        elif row["parent"]:
            # A subagent that has reported back is done, even if its lead was cut off before noting that.
            reported = data["final"] and not running and now - mtime(tr.path) > 20
            working = row["db_running"] and not reported and top.get("state") in ("working", "stalled", "needs_you")
        elif row["source"] == "harness":
            working = row["db_running"]
        elif row["source"] == "app":
            working = row["db_running"] and live["app"]
        else:
            working = bool(process) and not session and (process["headless"] or row["db_running"] or bool(process["busy"]))
        if working:
            state = "stalled" if now - last > QUIET_AFTER else "working"
            if session and session.asks:
                state = "needs_you"
            elif running and running["tool"] == "ask_question":
                state, reason = "needs_you", "It asked a question. Answer it in the Antigravity app."
        elif session and session.error:
            state, reason = "failed", session.error
        elif data["error"]:
            state, reason = "failed", data["error"]
        elif row["source"] == "cli" and not row["parent"] and not data["final"]:
            result = self.cached(("result", row["id"], row["at"]), 60,
                                 lambda: recorded_result(row["root"], row["id"], data["turn_started"] or 0))
            if not result.get("interrupted") and (result.get("error") or result.get("status", "SUCCESS") != "SUCCESS"):
                state, reason = "failed", clean(result.get("error") or "", row["root"], 500)
            elif data["blocked"] or result.get("denied"):
                state = "blocked"
            else:
                state = "stopped"
        title = saved.get("title") or clean(row["title"], "", 90)
        if row["parent"]:
            role = tr_role(self.transcript(rows[row["parent"]]).descriptor(row["id"]).get("role")) if row["parent"] in rows else ""
            title = saved.get("title") or role or row["agent"].replace("-", " ").capitalize() or title or "Subagent"
        if not title and row["source"] == "cli":
            title = clean((self.cached(("coordinator", row["root"]), 4, lambda: coordinator_files(row["root"])) or {}).get("title") or "", "", 90)
        if not title:
            first = (data["first"].strip().splitlines() or [""])[0]
            title = first[:72] + ("…" if len(first) > 72 else "") or "New thread"
        step = next((p["title"] for p in data["plan"] if p["status"] == "in_progress"), None)
        doing = data["focus"] or step or (running["label"] if running else None)
        row.update(state=state, reason=reason, title=title, last=last, cpu=round(cpu), model=data["model"] or saved.get("model"),
                   doing=doing if state in ("working", "stalled", "needs_you") else None, started=data["started"] or row["at"],
                   hidden=saved.get("hidden", 0) >= row["at"] and state not in ("working", "stalled", "needs_you"),
                   mine=bool(saved.get("mine")), data=data, running=running, busy=process["busy"] if process else [])

    @staticmethod
    def still_running(item, tr, process):
        """A background command keeps its "running" mark in the transcript after it ends, so check for real."""
        if not item or not item.get("log"):
            return item
        alive = bool(process["busy"]) if process else time.time() - mtime(tr.log_path(item)) < 90
        return item if alive else None

    def busy_elsewhere(self, conv):
        with self.lock:
            live = self.cached("live", 1.5, self.processes.scan)
            return conv in live["cli"] and not self.hub.get(conv)

    @staticmethod
    def brief(row):
        return {k: row.get(k) for k in ("hidden", "id", "parent", "title", "root", "state", "doing", "at", "started", "source", "model", "kids", "mine")}

    # ---- one thread

    def detail(self, conv, rows, limit, tab):
        row = rows.get(conv)
        if not row:
            return None
        data, tr, root = row["data"], self.transcripts[conv], row["root"]
        session, wait = self.hub.get(conv), self.hub.waiting.get(conv)
        working = row["state"] in ("working", "stalled", "needs_you")
        coordinator = self.cached(("coordinator", root), 4, lambda: coordinator_files(root)) if row["source"] != "app" else None
        items = []
        for item in data["items"][-limit:]:
            item = dict(item)
            if item.get("status") == "open":
                item["status"] = "running" if working and row["running"] and row["running"]["id"] == item["id"] else "done"
            if item["kind"] == "user":
                mine = row["source"] == "app" and not row["parent"] or self.hub.store.was_sent(conv, item.pop("raw"))
                item["from"] = "you" if mine else "lead" if row["parent"] else "claude" if coordinator else "prompt"
                item.pop("raw", None)
            if item["kind"] == "agent":
                other = rows.get(item["from"])
                item["name"] = other["title"] if other else "Another agent"
            items.append(item)
        out = self.brief(row)
        out.update(reason=row["reason"], items=items, earlier=max(0, len(data["items"]) - limit), plan=data["plan"],
                   tokens=data["tokens"], folder=clean(root), last=row["last"], turn_started=data["turn_started"],
                   parent_title=rows[row["parent"]]["title"] if row["parent"] in rows else None, now=None, asks=[],
                   queued=[], problem=None, files=sorted(data["files"].values(), key=lambda f: -f["at"])[:200],
                   can_reply=row["source"] != "app" and not row["parent"] and os.path.isdir(root), mode=self.hub.store.get(conv).get("mode"),
                   theirs=bool(working and not session), notes=(coordinator or {}).get("notes", []),
                   note=clean((coordinator or {}).get("note") or "", root, 1500), driving=bool(session and session.turn))
        if session:
            out["asks"] = [{k: v for k, v in a.items() if k != "wire"} for a in session.asks]
            out["queued"] = list(session.queue)
        if row["source"] == "harness":
            out["queued"] = harness.waiting(row)
        if wait:
            out["queued"], out["problem"] = list(wait["texts"]), wait["error"]
        if working:
            running = row["running"]
            main = max(row["busy"], key=lambda b: b["cpu"]) if row["busy"] else None
            out["now"] = {"label": running["label"] if running else None, "since": running["at"] if running else
                          max(mtime(tr.path), data["turn_started"] or 0, session.started if session else 0) or row["at"],
                          "program": os.path.basename(main["command"].split(" ")[0]) if main and running else None,
                          "cpu": row["cpu"], "output": tr.output(running["id"], root, 5000) if running and running.get("log") else "",
                          "words": clean(session.words, root, 16000) if session and session.words and not data["final"] else ""}
        found = self.cached(("media", root, int(row["started"])), 5 if working else 30, lambda: media(root, row["started"] - 5))
        totals = (coordinator or {}).get("render_totals") or {}
        command = (row["running"] or {}).get("command")
        out["images"], out["videos"] = found["images"][:40 if tab == "files" else 3], found["videos"]
        out["sets"] = []
        for s in found["sets"]:
            total = totals.get(s["folder"]) if isinstance(totals, dict) else None
            total = total or (expected_frames(command) if s["active"] and working else None)
            total = total if isinstance(total, int) and total >= s["count"] else None
            left = (total - s["count"]) * s["pace"] if total and s["pace"] and s["active"] else None
            out["sets"].append(dict(s, total=total, left=left))
        out["media_count"] = sum(s["count"] for s in found["sets"]) + len(found["videos"])
        out["board"] = tr.board(root) if tab == "agents" else []
        return out

    def state(self, query):
        rows = self.scan()
        with self.lock:
            threads = sorted((self.brief(r) for r in rows.values()), key=lambda r: -r["at"])
            out = {"now": time.time(), "driving": sum(1 for s in list(self.hub.sessions.values()) if s.turn), "list_rev": digest([threads, len(self.hub.model_list)])}
            if query.get("list") != out["list_rev"]:
                roots = {}
                for r in rows.values():
                    if r["root"] and not r["parent"] and os.path.isdir(r["root"]):
                        roots[r["root"]] = max(roots.get(r["root"], 0), r["at"])
                out.update(threads=threads, models=self.hub.model_list, modes=MODES, home=HOME,
                           folders=sorted(roots, key=lambda r: -roots[r]))
            if query.get("thread"):
                limit = min(5000, max(50, int(query.get("limit", 200))))
                detail = self.detail(query["thread"], rows, limit, query.get("tab"))
                out["thread_rev"] = digest(detail)
                if query.get("seen") != out["thread_rev"]:
                    out["thread"] = detail
            return out

    def row(self, conv):
        row = self.scan().get(conv or "")
        if not row:
            raise Problem("That thread is not here any more.")
        return row

    # ---- what the person can do

    def act(self, action, body):
        if action == "new":
            text, folder = str(body.get("text") or "").strip(), os.path.expanduser(str(body.get("folder") or "").strip())
            if not text:
                raise Problem("Write what the worker should do.")
            folder = os.path.realpath(folder)
            if not folder.startswith(HOME + os.sep):
                raise Problem("Choose a folder inside your home folder.")
            if not os.path.isdir(folder):
                if not os.path.isdir(os.path.dirname(folder)):
                    raise Problem("That folder does not exist.")
                os.mkdir(folder)
            models = [m["id"] for m in self.hub.model_list]
            model = body.get("model") if body.get("model") in models else None
            return {"thread": self.hub.new(folder, text, model, body.get("mode"))}
        row = self.row(body.get("thread"))
        conv = row["id"]
        if action == "rename":
            self.hub.store.update(conv, title=clean(body.get("title") or "", "", 90).strip())
        elif action == "hide":      # comes back by itself when something new happens in it
            self.hub.store.update(conv, hidden=time.time() if body.get("hide") else 0)
        elif action == "send":
            text = str(body.get("text") or "").strip()
            if row["source"] == "app" or row["parent"]:
                raise Problem("This thread can only be read here.")
            if not text:
                raise Problem("Write a message first.")
            if row["source"] == "harness":
                self.hub.store.sent(conv, text)
                harness.send(row, text)
                self.cache.clear()
                return {}
            settings = os.path.join(row["root"], "coordinator", "agy-settings.json")
            saved = self.hub.store.get(conv)
            self.hub.send(conv, text, row["root"], row["model"], saved.get("mode") or "accept-edits",
                          settings if os.path.isfile(settings) else None)
        elif action == "unqueue":
            harness.unqueue(row) if row["source"] == "harness" else self.hub.drop(conv, int(body.get("index", -1)))
        else:
            session = self.hub.get(conv)
            if not session:
                raise Problem("This worker is not running from the dashboard.")
            if action == "stop":
                session.stop()
            elif action == "answer":
                session.answer(str(body.get("ask")), body.get("option"))
        self.cache.pop("scan", None)
        return {}

    def media_path(self, conv, rel):
        row = self.scan().get(conv)
        if not row or not row["root"]:
            return None
        base = os.path.realpath(row["root"])
        path = os.path.realpath(os.path.join(base, rel))
        ext = os.path.splitext(path)[1].lower()
        return path if path.startswith(base + os.sep) and ext in IMAGES | VIDEOS and os.path.isfile(path) else None

    def output(self, conv, item):
        row = self.row(conv)
        if not re.match(r"^c\d+$", item):
            raise Problem("Nothing to show.")
        with self.lock:
            return self.transcripts[conv].output(item, row["root"])


def tr_role(role):
    m = re.match(r"^Swarm Worker \((.+)\)$", role or "")
    role = (m.group(1).replace("-", " ") if m else role or "").strip()
    return role[:1].upper() + role[1:]


def thumbnail(path, width):
    st = os.stat(path)
    name = hashlib.sha1("{}|{}|{}|{}".format(path, st.st_mtime, st.st_size, width).encode()).hexdigest() + ".jpg"
    out = os.path.join(THUMBS, name)
    if not os.path.exists(out):
        os.makedirs(THUMBS, mode=0o700, exist_ok=True)
        old = sorted((os.path.join(THUMBS, n) for n in os.listdir(THUMBS)), key=mtime)
        for stale in old[:-400]:
            os.unlink(stale)
        part = out + ".%d.part.jpg" % threading.get_ident()
        done = subprocess.run(["/usr/bin/sips", "-Z", str(width), "-s", "format", "jpeg", path, "--out", part],
                              capture_output=True, timeout=20)
        if done.returncode or not os.path.exists(part):
            return None
        os.replace(part, out)
    return out


STATIC = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8")}
HOSTS = ("localhost:%d" % PORT, "127.0.0.1:%d" % PORT)
WATCHER = None


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, code, kind, body, extra=()):
        self.send_response(code)
        for k, v in [("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                     ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                     ("Cross-Origin-Resource-Policy", "same-origin"),
                     ("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
                      "media-src 'self'; connect-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'none'")] + list(extra):
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def reply(self, data, code=200):
        self.send(code, "application/json", json.dumps(data).encode())

    def guarded(self, work):
        # Only answer to this Mac's own name, so another website cannot reach it through DNS tricks.
        if self.headers.get("Host", "") not in HOSTS:
            return self.send(403, "text/plain", b"This dashboard only answers on localhost.")
        try:
            work()
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Problem as problem:
            self.reply({"error": str(problem)}, 400)
        except Exception as error:      # keep serving; the page says that something failed
            sys.stderr.write("%s %s: %r\n" % (time.strftime("%F %T"), urlparse(self.path).path, error))
            sys.stderr.flush()
            self.reply({"error": "Something went wrong in the dashboard (%s)." % type(error).__name__}, 500)

    def do_GET(self):
        self.guarded(self.get)

    do_HEAD = do_GET

    def do_POST(self):
        self.guarded(self.post)

    def get(self):
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path in STATIC:
            name, kind = STATIC[url.path]
            with open(os.path.join(HERE, "web", name), "rb") as f:
                return self.send(200, kind, f.read())
        if url.path == "/api/state":
            return self.reply(WATCHER.state(query))
        if url.path == "/api/output":
            return self.reply({"text": WATCHER.output(query.get("thread", ""), query.get("item", ""))})
        if url.path == "/media":
            return self.media(query)
        self.send(404, "text/plain", b"Not found")

    def post(self):
        # Messages start real work, so they must come from this page itself, never from another site.
        size = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(min(size, 300000))
        origin = self.headers.get("Origin", "")
        if origin not in ["http://" + h for h in HOSTS] or self.headers.get("Content-Type") != "application/json" or size > 300000:
            return self.reply({"error": "Refused."}, 403)
        action = urlparse(self.path).path.rpartition("/")[2]
        if action not in ("new", "send", "stop", "answer", "unqueue", "rename", "hide"):
            return self.reply({"error": "Unknown action."}, 404)
        body = json.loads(raw)
        if not isinstance(body, dict):
            return self.reply({"error": "Refused."}, 400)
        self.reply(WATCHER.act(action, body))

    def media(self, query):
        path = WATCHER.media_path(query.get("thread", ""), query.get("path", ""))
        if not path:
            return self.send(404, "text/plain", b"Not found")
        ext = os.path.splitext(path)[1].lower()
        width = query.get("w")
        if ext in IMAGES and (width or ext not in TYPES):
            path = thumbnail(path, 480 if width == "480" else 1920)
            if not path:
                return self.send(404, "text/plain", b"Not ready")
            ext = ".jpg"
        size = os.path.getsize(path)
        start, end, code, extra = 0, size - 1, 200, [("Accept-Ranges", "bytes")]
        ranged = re.match(r"bytes=(\d+)-(\d*)$", self.headers.get("Range", ""))
        if ranged and int(ranged.group(1)) < size:
            start = int(ranged.group(1))
            end = min(int(ranged.group(2) or size - 1), size - 1, start + 8 * 1024 * 1024 - 1)
            code = 206
            extra.append(("Content-Range", "bytes %d-%d/%d" % (start, end, size)))
        with open(path, "rb") as f:
            f.seek(start)
            self.send(code, TYPES[ext], f.read(end - start + 1), extra)


def main():
    global WATCHER
    ThreadingHTTPServer.daemon_threads = True
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    WATCHER = Watcher()

    def leave(*_):
        WATCHER.hub.close()
        os._exit(0)
    signal.signal(signal.SIGTERM, leave)
    signal.signal(signal.SIGINT, leave)
    print("Worker dashboard: http://localhost:%d" % PORT, flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
