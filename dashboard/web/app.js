"use strict";
// Everything written by a worker goes in through textContent, never as HTML.
const $ = (id) => document.getElementById(id);
const STATES = { working: "Working", needs_you: "Needs your answer", stalled: "No activity", blocked: "Blocked", failed: "Failed", stopped: "Stopped", finished: "Finished" };
const LIVE = ["working", "needs_you", "stalled"];
let at = { page: "home", thread: null, tab: "talk" };     // where the person is
let all = { threads: [], models: [], folders: [], modes: {}, rev: "" };
let cur = null, seen = "", limit = 200, skew = 0, lastOk = 0, timer, turnNo = 0;
const open = new Set(), closed = new Set(), wide = new Set(), outputs = new Map(), drafts = new Map();

// ---- small helpers

function h(tag, props, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "class") el.className = v;
    else if (k === "value") el.value = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat(3).filter((k) => k !== null && k !== undefined && k !== false && k !== ""));
  return el;
}
const now = () => Date.now() / 1000 + skew;
function span(s) {
  s = Math.max(0, Math.round(s));
  if (s < 60) return s + " s";
  if (s < 3600) return Math.floor(s / 60) + " min" + (s < 600 && s % 60 ? " " + (s % 60) + " s" : "");
  if (s < 86400) return Math.floor(s / 3600) + " h " + Math.floor((s % 3600) / 60) + " min";
  return Math.floor(s / 86400) + (s < 172800 ? " day" : " days");
}
function past(t) {
  const s = Math.max(0, now() - t);
  return s < 60 ? "now" : s < 3600 ? Math.floor(s / 60) + " min" : s < 86400 ? Math.floor(s / 3600) + " h" : Math.floor(s / 86400) + " d";
}
const ago = (t) => h("time", { class: "num", "data-past": t, title: new Date(t * 1000).toLocaleString() }, past(t));
const since = (t) => h("span", { class: "num", "data-since": t }, span(now() - t));
const base = (p) => p.split("/").filter(Boolean).pop() || p;
const short = (p) => p.replace(all.home || "\0", "~");
const plural = (n, one, many) => `${n} ${n === 1 ? one : many || one + "s"}`;
const modelName = (id) => (all.models.find((m) => m.id === id) || {}).name || id || "";
const byId = (id) => all.threads.find((t) => t.id === id);
const dot = (s) => h("span", { class: "dot s-" + s, role: "img", "aria-label": STATES[s] });
const media = (p, w) => "/media?" + new URLSearchParams({ thread: cur.id, path: p.path, v: Math.round(p.at), ...(w ? { w } : {}) });

// A small, safe Markdown reader: headings, lists, tables, code, bold, links.
function inline(text) {
  const out = [], re = /(`[^`\n]+`)|\*\*([^*]+)\*\*|\[([^\]]+)\]\(([^)\s]+)\)|(https?:\/\/[^\s<>()\]]+)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    out.push(text.slice(last, m.index));
    if (m[1]) out.push(h("code", {}, m[1].slice(1, -1)));
    else if (m[2]) out.push(h("strong", {}, inline(m[2])));
    else {
      const url = m[4] || m[5], label = (m[3] || m[5]).replace(/^`|`$/g, "");
      out.push(/^https?:\/\//.test(url) ? h("a", { class: "link", href: url, target: "_blank", rel: "noopener noreferrer", title: url }, label) : h("code", { title: url }, label));
    }
    last = re.lastIndex;
  }
  out.push(text.slice(last));
  return out;
}
function markdown(text) {
  const out = [], lines = text.split("\n");
  const cells = (l) => l.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
  for (let i = 0; i < lines.length;) {
    const l = lines[i];
    if (!l.trim()) { i++; continue; }
    if (/^\s*```/.test(l)) {
      const code = []; i++;
      while (i < lines.length && !/^\s*```/.test(lines[i])) code.push(lines[i++]);
      i++; out.push(h("pre", {}, code.join("\n")));
    } else if (/^#{1,6}\s/.test(l)) { out.push(h("h3", {}, inline(l.replace(/^#+\s*/, "")))); i++; }
    else if (l.includes("|") && /^[\s|:-]+$/.test(lines[i + 1] || "") && (lines[i + 1] || "").includes("-")) {
      const head = cells(l), rows = []; i += 2;
      while (i < lines.length && lines[i].includes("|")) rows.push(cells(lines[i++]));
      out.push(h("table", {}, h("tr", {}, head.map((c) => h("th", {}, inline(c)))), rows.map((r) => h("tr", {}, r.map((c) => h("td", {}, inline(c)))))));
    } else if (/^\s*([-*•]|\d+[.)])\s/.test(l)) {
      const ordered = /^\s*\d/.test(l), items = [], from = parseInt(l, 10) || 1;
      while (i < lines.length && lines[i].trim() && !/^\s*```/.test(lines[i])) {
        if (/^\s*([-*•]|\d+[.)])\s/.test(lines[i])) items.push(lines[i].replace(/^\s*([-*•]|\d+[.)])\s+/, ""));
        else items[items.length - 1] += "\n" + lines[i].trim();
        i++;
      }
      out.push(h(ordered ? "ol" : "ul", ordered ? { start: from } : {}, items.map((x) => h("li", {}, inline(x)))));
    } else {
      const para = [];
      while (i < lines.length && lines[i].trim() && !/^\s*(```|#{1,6}\s|[-*•]\s|\d+[.)]\s)/.test(lines[i])) para.push(lines[i++]);
      if (!para.length) para.push(lines[i++]);
      out.push(h("p", {}, para.flatMap((x, n) => [n ? h("br") : null, inline(x)])));
    }
  }
  return out;
}

async function post(action, body) {
  const res = await fetch("/api/" + action, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await res.json().catch(() => ({ error: "The dashboard did not answer." }));
  if (data.error) throw new Error(data.error);
  return data;
}

// ---- moving around

function go(next, remember = true) {
  const changed = next.thread !== at.thread || next.page !== at.page;
  at = Object.assign({ page: "home", thread: null, tab: "talk" }, next);
  if (changed) { cur = null; limit = 200; $("main").replaceChildren(); }
  seen = "";
  const p = new URLSearchParams(at.page === "thread" ? { thread: at.thread, ...(at.tab !== "talk" ? { tab: at.tab } : {}) } : at.page === "new" ? { new: "1" } : {});
  if (remember) history.pushState(null, "", "#" + p);
  $("app").className = at.page === "home" ? "" : "open";
  drawList();
  if (at.page !== "thread") drawPage(); else if (!changed && cur) drawThread();
  update();
}
function readAddress() {
  const p = new URLSearchParams(location.hash.slice(1));
  go(p.get("thread") ? { page: "thread", thread: p.get("thread"), tab: p.get("tab") || "talk" } : p.get("new") ? { page: "new" } : {}, false);
}

// ---- the list on the left

function threadRow(t, extra) {
  const kids = t.kids.map(byId).filter(Boolean), busy = kids.filter((k) => LIVE.includes(k.state)).length;
  const under = extra || (t.state !== "finished" && t.state !== "working" ? STATES[t.state] : t.doing) ||
    (kids.length ? busy ? `${busy} of ${plural(kids.length, "subagent")} working` : plural(kids.length, "subagent") : "");
  return h("button", { class: "thread", "aria-current": String(at.thread === t.id), onclick: () => go({ page: "thread", thread: t.id }) },
    dot(t.state), h("span", { class: "clip", title: t.title }, t.title), ago(t.at), under && h("span", { class: "under clip" }, under));
}
function branch(t) {
  const kids = t.kids.map(byId).filter(Boolean);
  const inside = at.thread && (at.thread === t.id || kids.some((k) => k.id === at.thread || k.kids.includes(at.thread)));
  const show = kids.filter((k) => inside || LIVE.includes(k.state));
  return [threadRow(t), show.length > 0 && h("div", { class: "kids" }, show.map(branch))];
}
function drawList() {
  const q = $("find").value.trim().toLowerCase();
  const tops = all.threads.filter((t) => (!t.parent || !byId(t.parent)) && (!t.hidden || t.id === at.thread));
  const hit = (t) => (t.title + " " + t.root).toLowerCase().includes(q);
  const list = q ? all.threads.filter(hit) : tops;
  const running = q ? [] : list.filter((t) => LIVE.includes(t.state));
  running.sort((a, b) => a.started - b.started);
  const groups = new Map();
  for (const t of list) if (!running.includes(t)) groups.set(t.root, (groups.get(t.root) || []).concat(t));
  const top = $("list").scrollTop;
  $("list").replaceChildren(...[
    running.length > 0 && [h("h2", {}, "Working now"), running.map(branch)],
    [...groups].map(([root, items]) => {
      const most = q || wide.has(root) ? 200 : 4;
      const chosen = items.filter((t, i) => i < most || t.id === at.thread);
      return [h("h2", { title: short(root) }, root ? base(root) : "No folder"), chosen.map((t) => q ? threadRow(t) : branch(t)),
        items.length > chosen.length && h("button", { class: "more", onclick: () => { wide.add(root); drawList(); } }, `Show ${items.length - chosen.length} more`)];
    }),
    !list.length && h("p", { class: "more" }, q ? "Nothing matches." : "No threads in the last two weeks."),
  ].flat(5).filter(Boolean));
  $("list").scrollTop = top;
}

// ---- home and new thread

function drawPage() {
  if (at.page === "new") return $("newform") ? null : drawNew();
  const tops = all.threads.filter((t) => !t.parent && !t.hidden), kids = all.threads.filter((t) => t.parent);
  const live = (l) => l.filter((t) => LIVE.includes(t.state));
  const needs = all.threads.filter((t) => t.state === "needs_you" || t.state === "stalled");
  const today = tops.filter((t) => !LIVE.includes(t.state) && now() - t.at < 86400);
  const fact = (n, label) => h("div", {}, h("dt", {}, label), h("dd", { class: "num" }, n));
  const rows = (l) => h("div", { class: "agents" }, l.map((t) => h("button", { onclick: () => go({ page: "thread", thread: t.id }) },
    dot(t.state), h("span", { class: "clip" }, h("strong", {}, t.title)), h("span", { class: "soft small" }, STATES[t.state], t.state === "finished" ? [", ", ago(t.at)] : ""),
    h("span", { class: "under" }, [t.doing, t.root && base(t.root), modelName(t.model), t.kids.length && plural(t.kids.length, "subagent")].filter(Boolean).join(" · ")))));
  document.title = "Antigravity threads";
  $("icon").href = icon(live(tops).length ? "#1f7fe0" : "#8a929c");
  $("main").replaceChildren(h("div", { class: "scroll" }, h("div", { class: "page" },
    h("h1", {}, live(tops).length ? `${plural(live(tops).length, "worker")} running` : "Nothing is running"),
    h("dl", { class: "counts" }, fact(live(tops).length, "Workers"), fact(live(kids).length, "Subagents"), fact(needs.length, "Need attention"), fact(tops.length, "Threads in two weeks")),
    needs.length > 0 && [h("h2", {}, "Needs attention"), rows(needs)],
    live(tops).length > 0 && [h("h2", {}, "Working now"), rows([...live(tops), ...live(kids)].filter((t) => !needs.includes(t)))],
    today.length > 0 && [h("h2", {}, "Ended in the last day"), rows(today)])));
}
function drawNew() {
  document.title = "New thread";
  const saved = drafts.get("new") || {};
  const folder = h("input", { list: "folders", value: saved.folder ?? short(all.folders[0] || ""), placeholder: "~/projects/…", autocomplete: "off", spellcheck: "false" });
  const text = h("textarea", { value: saved.text || "", placeholder: "Describe the task" });
  const model = h("select", {}, all.models.map((m) => h("option", { value: m.id }, m.name)));
  const mode = h("select", {}, Object.entries(all.modes).map(([k, v]) => h("option", { value: k }, v)));
  const error = h("p", { class: "error", role: "alert" }), send = h("button", { class: "primary" }, "Start thread");
  const keep = () => drafts.set("new", { folder: folder.value, text: text.value });
  folder.addEventListener("input", keep); text.addEventListener("input", keep);
  send.addEventListener("click", async () => {
    send.disabled = true; send.textContent = "Starting…"; error.textContent = "";
    try {
      const { thread } = await post("new", { folder: folder.value, text: text.value, model: model.value, mode: mode.value });
      drafts.delete("new"); go({ page: "thread", thread });
    } catch (e) { error.textContent = e.message; send.disabled = false; send.textContent = "Start thread"; }
  });
  $("main").replaceChildren(h("div", { class: "scroll" }, h("div", { class: "page", id: "newform" },
    h("button", { class: "back link", onclick: () => go({}) }, "All threads"), h("h1", {}, "New thread"),
    h("div", { class: "form" },
      h("label", {}, "Task", text),
      h("label", {}, "Folder it works in", folder, h("datalist", { id: "folders" }, all.folders.map((f) => h("option", { value: short(f) })))),
      h("div", { class: "pair" }, h("label", {}, "Model", model), h("label", {}, "Permissions", mode)),
      error, h("div", {}, send)))));
  text.focus();
}

// ---- one thread

const icon = (c) => "data:image/svg+xml," + encodeURIComponent(`<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 16 16"><circle cx="8" cy="8" r="7" fill="${c}"/></svg>`);
const drawn = {};
function part(id, data, build) {
  const el = $(id), key = JSON.stringify(data);
  if (!el || (el.dataset.drawn && drawn[id] === key)) return;
  drawn[id] = key; el.dataset.drawn = "1";
  el.replaceChildren(...[build()].flat(4).filter(Boolean));
}

function drawThread() {
  const t = cur;
  if (!$("head")) {
    $("main").replaceChildren(h("div", { id: "head" }), h("div", { id: "body" },
      h("div", { id: "talk" }, h("div", { class: "scroll", id: "scroller" }, h("div", { class: "stream", id: "stream" }), h("div", { id: "other" })), h("div", { id: "write" })),
      h("aside", { id: "info", "aria-label": "Details" })));
    $("scroller").dataset.stick = "1";
    $("scroller").addEventListener("scroll", (e) => { const s = e.target; s.dataset.stick = s.scrollHeight - s.scrollTop - s.clientHeight < 80 ? "1" : ""; });
    drawWrite(t);
  }
  const kids = t.kids.map(byId).filter(Boolean);
  document.title = `${STATES[t.state]}: ${t.title}`;
  $("icon").href = icon({ working: "#1f7fe0", finished: "#2c9350", failed: "#cf3a30", stopped: "#8a929c" }[t.state] || "#d98200");
  const tabs = [["talk", "Conversation"], kids.length > 0 && ["agents", `Subagents ${kids.length}`], (t.files.length > 0 || t.media_count > 0) && ["files", "Files"], ["info", "Details"]].filter(Boolean);
  part("head", [t.title, t.hidden, t.state, t.root, t.model, t.parent_title, tabs, at.tab, t.driving, t.turn_started], () => [
    h("button", { class: "back link small", onclick: () => go({}) }, "All threads"),
    t.parent && h("button", { class: "link small", onclick: () => go({ page: "thread", thread: t.parent }) }, `Subagent of ${t.parent_title || "another thread"}`),
    h("div", { class: "name" }, h("h1", { class: "clip", title: t.title }, t.title), h("button", { class: "soft small", onclick: rename }, "Rename"),
      !t.parent && !LIVE.includes(t.state) && h("button", { class: "soft small", title: t.hidden ? "" : "It comes back when something new happens in it. Search still finds it.", onclick: async () => { const hide = !t.hidden; await act("hide", { hide }); if (hide) go({}); } }, t.hidden ? "Show in list" : "Hide")),
    h("div", { class: "meta" }, h("span", { class: "word s-" + t.state }, STATES[t.state]), LIVE.includes(t.state) && t.turn_started && h("span", {}, "for ", since(t.turn_started)),
      t.folder && h("span", { title: t.folder }, base(t.folder)), h("span", {}, modelName(t.model)), t.source === "app" && h("span", {}, "Antigravity app")),
    h("div", { class: "tabs", role: "tablist" }, tabs.map(([id, name]) => h("button", { role: "tab", class: id === "info" ? "narrow" : "", "aria-selected": String(at.tab === id), onclick: () => go({ page: "thread", thread: t.id, tab: id }) }, name)))]);
  const talking = at.tab === "talk";
  $("body").classList.toggle("wide", !talking);
  $("stream").hidden = !talking; $("write").hidden = !talking; $("other").hidden = talking;
  if (talking) { drawStream(t); drawStatus(t); }
  part("info", [t.plan, kids.map((k) => [k.title, k.state, k.doing]), t.images.slice(0, 3), t.sets, t.notes, t.note, t.tokens, t.folder, t.started], () => details(t, kids));
  if (at.tab === "agents") part("other", ["a", kids, t.board], () => agentsTab(t, kids));
  if (at.tab === "files") part("other", ["f", t.files, t.images, t.videos, t.sets], () => filesTab(t));
  if (at.tab === "info") part("other", ["i", t.plan, t.notes, t.tokens, t.images], () => h("div", { class: "tabpage" }, details(t, kids)));
  if (talking && $("scroller").dataset.stick) $("scroller").scrollTop = $("scroller").scrollHeight;
}
async function rename() {
  const h1 = $("head").querySelector("h1"), box = h("input", { value: cur.title, "aria-label": "Thread name", maxlength: 90 });
  let done = false;
  const save = async (keep) => {
    if (done) return; done = true;
    if (keep && box.value.trim() && box.value !== cur.title) await post("rename", { thread: cur.id, title: box.value }).catch(() => {});
    delete $("head").dataset.drawn; seen = ""; update();
  };
  box.addEventListener("keydown", (e) => { if (e.key === "Enter") save(true); if (e.key === "Escape") save(false); });
  box.addEventListener("blur", () => save(true));
  h1.replaceWith(box); box.select();
}

// Steps between two messages are folded into one line, like "Worked for 3 min, 12 steps".
function blocks(items) {
  const out = [];
  for (const i of items) {
    const quiet = i.kind === "thought" || i.kind === "tool";
    const last = out[out.length - 1];
    if (quiet && last && last.steps) last.steps.push(i);
    else out.push(quiet ? { id: "g" + i.id, steps: [i] } : i);
  }
  return out;
}
const made = new Map();
function drawStream(t) {
  const box = $("stream"), list = blocks(t.items), live = LIVE.includes(t.state), wanted = [];
  if (t.earlier) list.unshift({ id: "earlier", earlier: t.earlier });
  list.forEach((b, n) => {
    const current = live && n === list.length - 1, key = t.id + b.id, json = JSON.stringify([b, current]);
    let m = made.get(key);
    if (!m || m.json !== json) { m = { json, el: block(b, current) }; made.set(key, m); }
    wanted.push(m.el);
  });
  if (made.size > 3000) made.clear();
  let tail = $("tail");
  if (!tail || tail.parentNode !== box) tail = h("div", { id: "tail" });
  wanted.push(tail);
  wanted.forEach((el, n) => { if (box.children[n] !== el) box.insertBefore(el, box.children[n] || null); });
  while (box.children.length > wanted.length) box.lastChild.remove();
}
function block(b, current) {
  if (b.earlier) return h("button", { class: "link small", onclick: () => { limit += 600; seen = ""; $("scroller").dataset.stick = ""; update(); } }, `Show earlier (${b.earlier} more)`);
  if (b.steps) return stepsBlock(b, current);
  if (b.kind === "user") {
    const who = { you: "You", claude: "Claude, coordinating", lead: "From its lead agent", prompt: "Task" }[b.from];
    return h("div", { class: "bubble" }, h("p", { class: "who" }, who, " · ", new Date(b.at * 1000).toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })), folding(b));
  }
  if (b.kind === "agent") return h("div", {}, h("p", { class: "who" }, "From ", byId(b.from) ? h("button", { class: "link", onclick: () => go({ page: "thread", thread: b.from }) }, b.name) : b.name), folding(b));
  if (b.kind === "error") return h("p", { class: "error" }, b.text);
  return h("div", { class: "words" }, markdown(b.text));
}
function folding(b) {
  const long = b.text.length > 700, id = cur.id + b.id, words = h("div", { class: "words" + (long && !open.has(id) ? " folded" : "") }, markdown(b.text));
  return [words, long && h("button", { class: "link small", onclick: (e) => {
    const show = !open.has(id); show ? open.add(id) : open.delete(id);
    words.classList.toggle("folded", !show); e.target.textContent = show ? "Show less" : "Show all";
  } }, open.has(id) ? "Show less" : "Show all")];
}
function stepsBlock(b, current) {
  const tools = b.steps.filter((s) => s.kind === "tool"), id = cur.id + b.id;
  const bad = tools.filter((s) => s.status === "failed" || s.status === "blocked").length;
  const last = b.steps[b.steps.length - 1], took = last.at + (last.took || 0) - b.steps[0].at;
  const shown = current ? !closed.has(id) : open.has(id);
  const label = [tools.length ? plural(tools.length, "step") : "Thinking", took > 2 && !current ? ` in ${span(took)}` : "", bad ? `, ${bad} with problems` : ""];
  const list = h("ul", { class: "plain" });
  const fill = () => {
    if (list.childElementCount) return;
    const from = current ? Math.max(0, b.steps.length - 14) : 0;
    if (from) list.append(h("li", { class: "step soft" }, `${from} earlier in this turn`));
    list.append(...b.steps.slice(from).map(step));
  };
  if (shown) fill();
  return h("details", { class: "steps", open: shown, ontoggle: (e) => {
    if (e.target.open) { fill(); open.add(id); closed.delete(id); } else { open.delete(id); closed.add(id); }
  } }, h("summary", {}, label), list);
}
function step(s) {
  const id = cur.id + s.id, thread = cur.id;
  if (s.kind === "thought") return h("li", { class: "step" }, h("button", { class: "mind" + (open.has(id) ? " open" : ""), onclick: (e) => {
    open.has(id) ? open.delete(id) : open.add(id); e.currentTarget.classList.toggle("open");
  } }, s.text));
  const tag = { running: ["Running", "busy"], failed: [s.exit ? `Failed, exit ${s.exit}` : "Failed", "bad"], blocked: ["Permission refused", "warn"] }[s.status];
  const row = [h("span", { class: "clip", title: s.label }, s.label), h("span", { class: "num small " + (tag ? tag[1] : "soft") }, tag ? tag[0] : s.took > 2 ? span(s.took) : "")];
  if (s.child && byId(s.child)) return h("li", { class: "step" }, h("button", { class: "row link", onclick: () => go({ page: "thread", thread: s.child }) }, row));
  const more = h("div", {}), can = s.output || s.command || s.note;
  const show = async () => {
    more.replaceChildren(...[s.command && h("pre", {}, s.command), s.note && h("div", { class: "words" }, markdown(s.note))].filter(Boolean));
    if (!s.output) return;
    const pre = h("pre", {}, outputs.get(id) || "Loading…"); more.append(pre);
    if (!outputs.has(id) || s.status === "running") {
      const res = await fetch("/api/output?" + new URLSearchParams({ thread, item: s.id })).then((r) => r.json()).catch(() => ({}));
      outputs.set(id, res.text || "No output."); pre.textContent = outputs.get(id);
    }
  };
  if (open.has(id)) show();
  return h("li", { class: "step" }, can ? h("button", { class: "row", onclick: () => { if (open.has(id)) { open.delete(id); more.replaceChildren(); } else { open.add(id); show(); } } }, row) : h("div", { class: "row" }, row),
    s.command && h("p", { class: "cmd clip" }, s.command), more);
}

function drawStatus(t) {
  const n = t.now, live = LIVE.includes(t.state);
  part("tail", [t.state, n, t.asks, t.reason, t.theirs], () => [
    n && n.words && h("div", { class: "words" }, markdown(n.words)),
    ...t.asks.map((a) => h("div", { class: "ask" }, h("p", {}, h("strong", {}, a.tool === "run_command" ? "May it run this command?" : "May it do this?"), a.why && h("span", { class: "soft" }, " ", a.why)),
      h("pre", {}, a.what), h("div", { class: "buttons" }, a.options.map((o) => h("button", { class: o.kind.startsWith("allow") ? "primary" : "plainbtn", onclick: (e) => {
        for (const b of e.target.parentNode.children) b.disabled = true;
        act("answer", { ask: a.id, option: o.id });
      } }, o.name))))),
    live && !t.asks.length && h("div", { class: "live" }, h("p", { class: "row" }, dot(t.state), h("span", {},
      t.reason || [t.state === "stalled" ? ["Nothing has happened for ", since(t.last), t.source === "app" ? ". It may be waiting for you in the Antigravity app." : ". It may be stuck."] :
        [n && n.words ? "Writing" : n && n.label ? n.label : "Thinking", ", ", since(n.since), n.program ? ` (${n.program}${n.cpu > 3 ? `, ${n.cpu}% CPU` : ""})` : ""]])),
      n && n.output && h("pre", { "aria-label": "Live output" }, n.output)),
    !live && t.state !== "finished" && h("p", { class: t.state === "failed" ? "error" : "notice" }, t.reason ||
      { stopped: "This worker was stopped before it finished.", blocked: "It needed a permission that was refused, and gave up.", failed: "It ended with an error." }[t.state]),
  ]);
  const pre = $("tail").querySelector(".live pre"); if (pre) pre.scrollTop = pre.scrollHeight;
  part("above", [t.queued, t.problem], () => [t.problem && h("p", { class: "error" }, t.problem), ...t.queued.map((q, i) => h("div", { class: "queued" }, h("span", { class: "clip" }, "Waiting to send: ", q),
    h("button", { class: "link", onclick: () => act("unqueue", { index: i }) }, "Remove")))]);
  if ($("stop")) $("stop").hidden = !t.driving;
  if ($("hint")) $("hint").textContent = t.theirs ? "Another program is running this worker. Your message goes out when its current turn ends." : LIVE.includes(t.state) ? "Your message goes out when this turn ends." : "";
}
async function act(action, body) {
  $("fault").textContent = "";
  try { await post(action, { thread: cur.id, ...body }); } catch (e) { $("fault").textContent = e.message; }
  seen = ""; delete drawn.tail; update();
}
function drawWrite(t) {
  if (!t.can_reply) return $("write").replaceChildren(h("p", { class: "under" },
    t.parent ? ["To steer this subagent, write to ", h("button", { class: "link", onclick: () => go({ page: "thread", thread: t.parent }) }, t.parent_title || "its lead"), "."] :
      t.source === "app" ? "This thread belongs to the Antigravity app. Reply to it there." : "Its folder is gone, so it can’t be continued."),
  h("p", { id: "fault", class: "error" }), h("div", { id: "above" }));
  const text = h("textarea", { rows: 1, placeholder: "Message this worker", "aria-label": "Message this worker", value: drafts.get(t.id) || "" });
  const send = async () => {
    const words = text.value.trim(); if (!words) return;
    text.value = ""; drafts.delete(t.id); $("scroller").dataset.stick = "1";
    try { await post("send", { thread: t.id, text: words }); $("fault").textContent = ""; } catch (e) { $("fault").textContent = e.message; text.value = words; }
    seen = ""; update();
  };
  text.addEventListener("input", () => drafts.set(t.id, text.value));
  text.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); send(); } });
  $("write").replaceChildren(h("div", { id: "above" }), h("p", { id: "fault", class: "error", role: "alert" }),
    h("div", { class: "box" }, text, h("button", { id: "stop", class: "plainbtn", hidden: true, onclick: () => act("stop", {}) }, "Stop"), h("button", { class: "primary", onclick: send }, "Send")),
    h("p", { id: "hint", class: "under" }));
}

// ---- side panel and other tabs

const planList = (plan) => h("ol", { class: "plan plain" }, plan.map((p) => h("li", { class: p.status }, h("span", { "aria-label": p.status.replace("_", " ") }, { done: "✓", in_progress: "●" }[p.status] || "○"), h("span", {}, p.title))));
const sets = (t) => t.sets.filter((s) => s.total || (s.active && s.count > 2)).slice(0, 3).map((s) => h("div", { class: "set" }, h("p", { class: "row" }, h("span", {}, s.folder), h("span", { class: "soft num" },
  s.total ? `${s.count} of ${s.total}` : plural(s.count, "image"), s.left ? `, ${span(s.left)} left` : "")), s.total && h("progress", { max: s.total, value: s.count, "aria-label": s.folder })));
function picture(i, w) { return h("button", { title: i.path, onclick: () => { $("big").src = media(i, 1920); $("bigname").textContent = i.path; $("viewer").showModal(); } }, h("img", { src: media(i, w), alt: i.path, loading: "lazy" })); }
function details(t, kids) {
  return [
    t.note && h("section", {}, h("h2", {}, "Coordinator’s status"), h("p", { class: "small" }, t.note)),
    t.plan.length > 0 && h("section", {}, h("h2", {}, `Plan, ${t.plan.filter((p) => p.status === "done").length} of ${t.plan.length} done`), planList(t.plan)),
    kids.length > 0 && h("section", {}, h("h2", {}, `Subagents, ${kids.filter((k) => LIVE.includes(k.state)).length} working`), kids.slice(0, 12).map((k) => threadRow(k, k.doing || " "))),
    (t.images.length > 0 || sets(t).length > 0) && h("section", {}, h("h2", {}, "Latest images"), sets(t), h("div", { class: "thumbs" }, t.images.slice(0, 3).map((i) => picture(i, 480)))),
    t.notes.length > 0 && h("section", {}, h("h2", {}, "Coordinator’s notes"), t.notes.map((n) => h("details", { class: "steps" }, h("summary", {}, n.name, " · ", ago(n.at)), h("div", { class: "words small" }, markdown(n.text))))),
    h("section", {}, h("h2", {}, "About"), h("dl", { class: "small" }, h("dt", { class: "soft" }, "Folder"), h("dd", { class: "words" }, t.folder || "None"), h("dt", { class: "soft" }, "Started"), h("dd", {}, new Date(t.started * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })),
      h("dt", { class: "soft" }, "Tokens written"), h("dd", { class: "num" }, t.tokens.toLocaleString()), t.mode && [h("dt", { class: "soft" }, "Permissions"), h("dd", {}, all.modes[t.mode])])),
  ].flat().filter(Boolean);
}
function agentsTab(t, kids) {
  return h("div", { class: "tabpage" }, h("section", {}, h("div", { class: "agents" }, kids.map((k) => h("button", { onclick: () => go({ page: "thread", thread: k.id }) },
    dot(k.state), h("strong", {}, k.title), h("span", { class: "small soft" }, h("span", { class: "word s-" + k.state }, STATES[k.state]), " ", ago(k.at)),
    h("span", { class: "under" }, [k.doing, modelName(k.model), k.kids.length && plural(k.kids.length, "subagent")].filter(Boolean).join(" · ")))))),
  t.board.length > 0 && h("section", {}, h("h2", {}, "Team messages"), h("ul", { class: "plain board" }, t.board.slice().reverse().map((m) => h("li", {},
    h("p", { class: "who" }, h("strong", {}, m.agent), m.at ? [" · ", ago(m.at)] : ""), folding({ id: "b" + m.id, text: m.text }))))));
}
function filesTab(t) {
  return h("div", { class: "tabpage" },
    (t.images.length > 0 || t.videos.length > 0) && h("section", {}, h("h2", {}, "Images and videos"), sets(t), t.videos.slice(0, 2).map((v) => h("div", {}, h("video", { src: media(v), controls: true, preload: "metadata" }))),
      h("ul", { class: "shots plain" }, t.images.map((i) => h("li", {}, picture(i, 480), h("p", { class: "row" }, h("span", { class: "clip", title: i.path }, i.path.split("/").slice(-2).join("/")), h("span", { class: "soft" }, ago(i.at))))))),
    t.files.length > 0 && h("section", {}, h("h2", {}, "Files this worker wrote"), h("ul", { class: "rows plain" }, t.files.map((f) => h("li", {}, h("span", {}, f.path), h("span", { class: "soft small num" }, plural(f.changes, "change"), " · ", ago(f.at)))))));
}

// ---- staying up to date

async function update() {
  clearTimeout(timer);
  const mine = ++turnNo, where = at;
  try {
    const q = new URLSearchParams({ list: all.rev, ...(where.thread ? { thread: where.thread, seen, limit, tab: where.tab } : {}) });
    const res = await fetch("/api/state?" + q);
    if (!res.ok) throw new Error(res.status);
    const s = await res.json();
    if (mine !== turnNo) return;
    skew = s.now - Date.now() / 1000; lastOk = Date.now();
    if (s.threads) { all = { threads: s.threads, models: s.models, modes: s.modes, folders: s.folders, home: s.home, rev: s.list_rev }; drawList(); }
    if (where.thread) {
      seen = s.thread_rev;
      if (s.thread) { cur = s.thread; drawThread(); }
      else if ("thread" in s) $("main").replaceChildren(h("div", { class: "page" }, h("h1", {}, "This thread isn’t here any more"), h("p", { class: "soft" }, "The list shows the last two weeks.")));
      else if (s.threads && cur) drawThread();
    } else if (s.threads) drawPage();
  } catch (e) { if (mine !== turnNo) return; console.warn("update failed", e); }
  tick();
  timer = setTimeout(update, document.hidden ? 15000 : 1500);
}
function tick() {
  for (const n of document.querySelectorAll("[data-past]")) n.textContent = past(+n.dataset.past);
  for (const n of document.querySelectorAll("[data-since]")) n.textContent = span(now() - n.dataset.since);
  const lost = lastOk && Date.now() - lastOk > (document.hidden ? 40000 : 8000);
  $("link").className = lost ? "lost" : "";
  const live = all.threads.filter((t) => LIVE.includes(t.state)), kids = live.filter((t) => t.parent).length;
  $("link").textContent = !lastOk ? "Connecting…" : lost ? "Not updating. Is the dashboard still running?" : live.length ? `Live: ${plural(live.length - kids, "worker")}, ${plural(kids, "subagent")}` : "Live: nothing running";
}
$("home").addEventListener("click", () => go({}));
$("new").addEventListener("click", () => go({ page: "new" }));
$("find").addEventListener("input", drawList);
$("viewer").addEventListener("click", () => $("viewer").close());
window.addEventListener("popstate", readAddress);
document.addEventListener("visibilitychange", () => { if (!document.hidden) update(); });
setInterval(tick, 1000);
readAddress();
