"""Shared helpers: hiding secrets, trimming text, reading files."""
import json
import os
import re
from datetime import datetime

HOME = os.path.expanduser("~")

# ---------------------------------------------------------------- redaction

SECRETS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(-----END [A-Z ]*PRIVATE KEY-----|\Z)", re.S), "[hidden key]"),
    (re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{12,}\b"), "[hidden]"),
    (re.compile(r"\b(?:gh[pousr]_|github_pat_|hf_|sk-|sk_live_|rk_live_|dop_v1_|nfp_|xox[abprs]-|glpat-|pypi-|npm_)[A-Za-z0-9_\-]{10,}"), "[hidden]"),
    (re.compile(r"\bAIza[A-Za-z0-9_\-]{20,}"), "[hidden]"),
    (re.compile(r"\bya29\.[A-Za-z0-9_\-.]{10,}"), "[hidden]"),
    (re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*"), "[hidden]"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9_\-.=+/]{16,}"), r"\1 [hidden]"),
    (re.compile(r"(://[^/\s:@]+:)[^@\s/]+@"), r"\1[hidden]@"),
    (re.compile(r"""(?i)([\w\-]*(?:password|passwd|secret|api[_\-]?key|access[_\-]?key|private[_\-]?key|auth[_\-]?token|access[_\-]?token|refresh[_\-]?token|session[_\-]?token|_token)["']?\s*[=:]\s*["']?)([^\s"',;)}]{6,})"""), r"\1[hidden]"),
]


def redact(text):
    for pattern, repl in SECRETS:
        text = pattern.sub(repl, text)
    return text


def clean(text, root="", limit=4000, tail=False):
    """Make worker text safe and short enough to show."""
    text = redact(str(text)).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", text)
    if root:
        text = text.replace(root + "/", "").replace(root, ".")
    text = text.replace(HOME, "~").strip("\n")
    if len(text) > limit:
        text = "…" + text[-limit:] if tail else text[:limit] + "…"
    return text


# ---------------------------------------------------------------- small helpers

def epoch(value):
    if not value:
        return None
    value = str(value).strip().replace("Z", "+00:00")
    # Python 3.9 only reads fractions of exactly 6 digits.
    value = re.sub(r"\.(\d+)", lambda m: "." + (m.group(1) + "000000")[:6], value)
    try:
        return datetime.fromisoformat(value).timestamp()
    except ValueError:
        return None


def mtime(path):
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0


def read_tail(path, size):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - size))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


def arg(value):
    """Tool arguments arrive as JSON-encoded strings; decode when possible."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value.strip('"')
    return value


def seconds(clock):
    """ps elapsed time, [[dd-]hh:]mm:ss, to seconds."""
    days, _, rest = clock.rpartition("-")
    total = 0
    for part in rest.split(":"):
        total = total * 60 + float(part)
    return total + int(days or 0) * 86400
