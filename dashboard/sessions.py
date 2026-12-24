"""Threads driven from the dashboard: starts `agy acp` and talks the Agent Client Protocol to it."""
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time

from common import HOME, clean

IDLE_LIMIT = 10 * 60    # a finished worker process is closed after this long; its conversation stays
STORE = os.environ.get("WORKER_DASHBOARD_STORE",
                       os.path.join(HOME, "Library", "Application Support", "worker-dashboard", "store.json"))
MODES = {"default": "Ask me first", "accept-edits": "Edit files freely, ask before commands", "plan": "Only plan"}


class Problem(Exception):
    """Something to tell the person in plain words."""


def agy_path():
    return shutil.which("agy", path=search_path()) or os.path.join(HOME, ".local", "bin", "agy")


def search_path():
    return ":".join([os.path.join(HOME, ".local", "bin"), "/opt/homebrew/bin", "/usr/local/bin",
                     "/usr/bin", "/bin", "/usr/sbin", "/sbin"])


def environment():
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG") if k in os.environ}
    return dict(env, PATH=search_path(), LANG=env.get("LANG", "en_US.UTF-8"))


class Store:
    """Small private file: thread names, chosen models, and which messages were sent from here."""

    def __init__(self):
        self.lock = threading.Lock()
        try:
            with open(STORE, encoding="utf-8") as f:
                self.data = json.load(f)
        except (OSError, ValueError):
            self.data = {}

    def get(self, conv):
        return self.data.get(conv, {})

    def update(self, conv, **values):
        with self.lock:
            self.data[conv] = dict(self.data.get(conv, {}), **values)
            os.makedirs(os.path.dirname(STORE), mode=0o700, exist_ok=True)
            with open(os.open(STORE + ".new", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as f:
                json.dump(self.data, f)
            os.replace(STORE + ".new", STORE)

    @staticmethod
    def mark(text):
        return hashlib.sha1(text.strip().encode()).hexdigest()[:16]

    def sent(self, conv, text):
        self.update(conv, sent=(self.get(conv).get("sent", []) + [self.mark(text)])[-300:])

    def was_sent(self, conv, text):
        return self.mark(text) in self.get(conv).get("sent", [])


class Session:
    def __init__(self, root, settings=None):
        self.root, self.id = root, None
        self.lock = threading.RLock()
        self.replies, self.waiting, self.count = {}, {}, 0
        self.turn, self.queue, self.asks = False, [], []
        self.words, self.error, self.used = "", None, time.time()
        self.started = time.time()
        command = [agy_path()] + (["--settings", settings] if settings else []) + ["acp"]
        self.process = subprocess.Popen(command, cwd=root, env=environment(), stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)
        threading.Thread(target=self.listen, daemon=True).start()

    # ---- wire

    def write(self, message):
        try:
            with self.lock:
                self.process.stdin.write(json.dumps(dict(message, jsonrpc="2.0")) + "\n")
                self.process.stdin.flush()
        except (OSError, ValueError):
            raise Problem("The worker process has ended.")

    def call(self, method, params, timeout=60):
        with self.lock:
            self.count += 1
            number = self.count
            done = self.waiting[number] = threading.Event()
        self.write({"id": number, "method": method, "params": params})
        if not done.wait(timeout):
            raise Problem("Antigravity did not answer in time.")
        reply = self.replies.pop(number, None)
        if reply is None:
            raise Problem("The worker process ended unexpectedly.")
        if reply.get("error"):
            raise Problem(clean((reply["error"] or {}).get("message") or "Antigravity reported an error.", self.root, 500))
        return reply.get("result") or {}

    def listen(self):
        for line in self.process.stdout:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            method = d.get("method")
            if not method:
                self.replies[d.get("id")] = d
                event = self.waiting.pop(d.get("id"), None)
                if event:
                    event.set()
            elif method == "session/update":
                update = d["params"].get("update", {})
                kind = update.get("sessionUpdate")
                if kind == "agent_message_chunk":
                    self.words += (update.get("content") or {}).get("text", "")
                elif kind == "tool_call":
                    self.words = ""
                self.used = time.time()
            elif method == "session/request_permission":
                self.ask(d)
            elif "id" in d:
                self.write({"id": d["id"], "error": {"code": -32601, "message": "Not supported"}})
        for event in list(self.waiting.values()):
            event.set()

    def ask(self, d):
        call = d["params"].get("toolCall") or {}
        given = call.get("rawInput") or call.get("args") or {}
        what = given.get("CommandLine") or given.get("Path") or call.get("title") or call.get("name") or "an action"
        self.asks.append({"id": str(d["id"]), "wire": d["id"], "at": time.time(), "kind": call.get("kind") or "",
                          "tool": call.get("name") or "", "why": clean(given.get("toolSummary") or "", self.root, 300),
                          "what": clean(what, self.root, 4000), "options": [
                              {"id": o.get("optionId"), "name": o.get("name"), "kind": o.get("kind", "")}
                              for o in d["params"].get("options", [])]})

    # ---- actions

    def open(self, conv, model, mode):
        self.call("initialize", {"protocolVersion": 1, "clientCapabilities": {},
                                 "clientInfo": {"name": "worker-dashboard", "version": "2"}}, 30)
        where = {"cwd": self.root, "mcpServers": []}
        if conv:
            self.call("session/resume", dict(where, sessionId=conv))
            self.id = conv
        else:
            self.id = self.call("session/new", where)["sessionId"]
        if model:
            self.call("session/set_model", {"sessionId": self.id, "modelId": model}, 20)
        self.call("session/set_mode", {"sessionId": self.id, "modeId": mode if mode in MODES else "default"}, 20)

    def send(self, text):
        with self.lock:
            if self.turn:
                self.queue.append(text)
                return
            self.turn = True
        threading.Thread(target=self.run, args=(text,), daemon=True).start()

    def run(self, text):
        while text is not None:
            self.words, self.error, self.started = "", None, time.time()
            try:
                self.call("session/prompt", {"sessionId": self.id, "prompt": [{"type": "text", "text": text}]}, None)
            except Problem as problem:
                self.error = str(problem)
            self.asks, self.used = [], time.time()
            with self.lock:
                text = self.queue.pop(0) if self.queue and self.alive() else None
                if text is None:
                    self.turn = False

    def answer(self, ask_id, option):
        ask = next((a for a in self.asks if a["id"] == ask_id), None)
        if not ask or option not in [o["id"] for o in ask["options"]]:
            raise Problem("That question is no longer open.")
        self.asks.remove(ask)
        self.write({"id": ask["wire"], "result": {"outcome": {"outcome": "selected", "optionId": option}}})

    def stop(self):
        self.queue.clear()
        for ask in self.asks:
            self.write({"id": ask["wire"], "result": {"outcome": {"outcome": "cancelled"}}})
        self.asks = []
        self.write({"method": "session/cancel", "params": {"sessionId": self.id}})

    def alive(self):
        return self.process.poll() is None

    def close(self):
        if self.alive():
            self.process.terminate()


class Hub:
    """All threads this dashboard is driving, plus messages waiting for a worker someone else is running."""

    def __init__(self):
        self.lock = threading.Lock()
        self.store = Store()
        self.sessions = {}
        self.waiting = {}       # conversation -> {"texts", "open"}
        self.busy_elsewhere = lambda conv: False
        self.model_list = []
        threading.Thread(target=self.tend, daemon=True).start()
        threading.Thread(target=self.load_models, daemon=True).start()

    def load_models(self):
        try:
            out = subprocess.run([agy_path(), "models"], capture_output=True, text=True, timeout=60, env=environment(),
                                 stdin=subprocess.DEVNULL).stdout
        except (OSError, subprocess.SubprocessError):
            return
        pairs = [line.split("\t") for line in out.splitlines() if line.count("\t") == 1]
        self.model_list = [{"id": a.strip(), "name": b.strip()} for a, b in pairs]

    def get(self, conv):
        s = self.sessions.get(conv)
        return s if s and s.alive() else None

    def new(self, root, text, model, mode):
        session = Session(root)
        try:
            session.open(None, model, mode)
        except (Problem, KeyError) as problem:
            session.close()
            raise problem if isinstance(problem, Problem) else Problem("Antigravity did not start a thread.")
        self.sessions[session.id] = session
        self.store.update(session.id, model=model, mode=mode, mine=True)
        self.store.sent(session.id, text)
        session.send(text)
        return session.id

    def send(self, conv, text, root, model, mode, settings):
        self.store.sent(conv, text)
        with self.lock:
            session = self.get(conv)
            if session:
                return session.send(text)
            wait = self.waiting.setdefault(conv, {"texts": [], "open": (root, model, mode, settings), "quiet": 0, "error": None})
            wait["texts"].append(text)
            wait["error"] = None
            wait["quiet"] = wait["quiet"] or time.time()

    def tend(self):
        """Hands over waiting messages once a worker is free, and closes processes nobody needs."""
        while True:
            time.sleep(0.5)
            for conv, wait in list(self.waiting.items()):
                if wait["error"]:
                    continue
                if self.busy_elsewhere(conv):
                    wait["quiet"] = time.time() + 5     # give a coordinator a moment to go first
                    continue
                if time.time() < wait["quiet"]:
                    continue
                root, model, mode, settings = wait["open"]
                session = None
                try:
                    session = Session(root, settings)
                    session.open(conv, model, mode)
                except (Problem, OSError) as problem:
                    if session:
                        session.close()
                    wait["error"] = str(problem)
                    continue
                with self.lock:
                    self.sessions[conv] = session
                    self.waiting.pop(conv, None)
                    for text in wait["texts"]:
                        session.send(text)
            for conv, session in list(self.sessions.items()):
                # Someone else's thread is given back at once, so its own coordinator can continue it.
                limit = IDLE_LIMIT if self.store.get(conv).get("mine") else 3
                if not session.alive() or (not session.turn and time.time() - session.used > limit):
                    session.close()
                    if session.error is None or time.time() - session.used > IDLE_LIMIT:
                        self.sessions.pop(conv, None)

    def drop(self, conv, index):
        """Take back a message that has not been handed over yet."""
        with self.lock:
            session, wait = self.get(conv), self.waiting.get(conv)
            texts = wait["texts"] if wait else session.queue if session else []
            if 0 <= index < len(texts):
                texts.pop(index)
            if wait and not texts:
                self.waiting.pop(conv, None)

    def close(self):
        for session in self.sessions.values():
            session.close()
