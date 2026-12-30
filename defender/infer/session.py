"""Conversation memory for the dry-run pipeline.

The trained model answers one message at a time: it was never trained on conversations. So memory lives in code,
where it is predictable and testable:

  * follow-ups to the last plan: "yes" / "go ahead" / "1" / "steps 1 and 3" approve, "no" / "cancel" cancels,
    "why?" explains, "undo" shows how to reverse. These never reach the model.
  * references to earlier messages: "block that IP", "scan that folder", "lock that user", "quarantine it".
    The reference is replaced by the value from the earlier message before the request goes on, and the report
    says so ("'that IP' = 203.0.113.77, from your message 2"). If more than one value fits, Atlas asks which.
  * history: every turn is appended to defender/infer/sessions/<device>.jsonl. Remembered values are NOT carried
    into a new session, so "that IP" never silently means an address from days ago.

Safety: the resolved request goes through the same rules, guards, validator and policy as any other request.
Nothing here can approve an action that was not in the last plan.
"""
import datetime, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from router import _entities, NOUSER
import agent_schema as A

SESSIONS = os.path.join(HERE, "sessions")

# ---------------------------------------------------------------------------------------- follow-up wording
_END = r"[\s.!?]*$"
CONFIRM = re.compile(r"^(yes|y|yeah|yep|yup|ok|okay|sure|go|go ahead|do it|run it|run them|proceed|approve|approved|confirm|"
                     r"please do|please go ahead|yes please|all|run all|do all|all of them|go for it|sounds good|fine)" + _END, re.I)
STEPS = re.compile(r"^(?:ok(?:ay)?,?\s+)?(?:run|do|approve|go with|just)?\s*(?:only\s+)?(?:step|steps|number|no\.?|#)?\s*"
                   r"(\d{1,2}(?:\s*(?:,|and|&|\+)\s*(?:step\s*)?\d{1,2})*)(?:\s+only)?" + _END, re.I)
CANCEL = re.compile(r"^(no|n|nope|nah|cancel|cancel (?:that|it|all|them|the plan)|stop|stop (?:that|it)|abort|don'?t|do not|"
                    r"never ?mind|hold|hold on|wait|not now|leave it)" + _END, re.I)
WHY = re.compile(r"^(why|why\?|why that|why not|explain|explain (?:that|it|the plan)|what will happen|what happens(?: next)?|"
                 r"what does (?:that|it|the plan) do|what does step (\d{1,2}) do)" + _END, re.I)
UNDO = re.compile(r"^(undo|undo (?:that|it|all|everything)|roll ?back|reverse (?:that|it))" + _END, re.I)

# ---------------------------------------------------------------------------------------- references
NOUN = {"ip": r"ip(?: address)?|address|source(?: ip)?|attacker(?:'s)?(?: ip)?",
        "domain": r"domain|site|website",
        "url": r"link|url",
        "path": r"file|folder|directory|path",
        "user": r"user|account|username",
        "process": r"process|program|miner|binary",
        "cve": r"cve|vulnerability|vuln|bug",
        "hash": r"hash|sha256"}
DET = r"(?:that|this|the same|same|the above|the|those|these)"
REF = re.compile(r"\b" + DET + r"\s+(" + "|".join(f"(?P<{k}>{v})" for k, v in NOUN.items()) + r")s?\b", re.I)
IT_VERB = re.compile(r"\b(block|unblock|quarantine|scan|rescan|check|look up|lookup|investigate|kill|stop|lock|unlock|"
                     r"isolate|enrich|reset|rotate|remove|disable)\s+(it|that|this|them)\b(?!\s*(?:" + "|".join(NOUN.values()) + r")\b)", re.I)
_ACCOUNT_SAID = re.compile(r"\b(?:user|account|username|login)\s+(?:named\s+|called\s+)?['\"]?([A-Za-z][A-Za-z0-9_.\\$-]{0,63})"
                           r"|\b([A-Za-z][A-Za-z0-9_.-]{0,63})'s\s+(?:account|password|login|credentials?|keys?)\b", re.I)
_PROC = re.compile(r"\b(?:process|program|binary|miner)\s+(?:called|named)?\s*['\"]?([A-Za-z0-9_.-]{2,64})['\"]?", re.I)
KIND_NAME = {"ip": "IP", "domain": "domain", "url": "link", "path": "file or folder", "user": "account",
             "process": "process", "cve": "CVE", "hash": "hash", "pid": "process ID", "act": "action ID"}


def waiting(step):
    """Is this step still waiting for the stop window or for a person? (Everything else already ran or never will.)"""
    return step["when"].startswith(("after", "held"))


def remembered_values(text, rec=None):
    """Values worth remembering from one turn: what the user wrote, plus accounts named in the resulting plan."""
    e = _entities(text)
    vals = {k: list(v) for k, v in e.items() if v}
    # accounts: only where the wording says it is an account, or where a checked plan step names one
    other = {str(x).lower() for v in vals.values() for x in v}
    said = [m.group(1) or m.group(2) for m in _ACCOUNT_SAID.finditer(text)]
    users = said + [s["args"].get("user") or s["args"].get("account") for s in (rec or {}).get("steps", [])
                    if s["tool"] in ("lock_account", "rotate_credential", "query_auth_logs")]
    users = [x.strip("'\".") for x in dict.fromkeys(users) if x]
    users = [x for x in users if x.lower() not in NOUSER and x.lower() not in other and not re.fullmatch(r"[\d.:]+", x)
             and x.lower() not in ("the", "this", "that", "my", "our", "their", "his", "her", "a", "an", "account", "user", "accounts", "users", "password")]
    if users: vals["user"] = users
    procs = [m.group(1) for m in _PROC.finditer(text) if m.group(1).lower() not in ("called", "named", "on", "is", "using")]
    if procs: vals["process"] = list(dict.fromkeys(procs))
    return vals


class Session:
    def __init__(self, device, task="chat", paused=False, pipeline=None, save=True, live=False):
        if pipeline is None:
            import pipeline
        self.P = pipeline
        self.device, self.task, self.paused, self.save, self.live = device, task, paused, save, live
        self.turns = []          # [{"n", "user", "resolved", "rec"}]
        self.memory = []         # [(turn number, kind, value)] newest last
        self.pending = None      # the last plan: {"turn": n, "steps": [...], "reasoning": str}
        self.asking = None       # waiting for "which one?": {"text", "span", "kind", "options"}
        self.started = datetime.datetime.now().isoformat(timespec="seconds")

    # ------------------------------------------------------------------ public
    def handle(self, text, answer=None):
        """answer: a fixed plan (JSON) from a menu option; rules still go first, then guards and policy as usual."""
        text = text.strip()
        n = len(self.turns) + 1
        rec = self._answer_choice(text, n) if self.asking else None
        if rec is None and answer is None: rec = self._follow_up(text, n)
        if rec is None:
            resolved, notes, question = self._resolve(text)
            if question:
                rec = self._rec(text, "question back (nothing will run)", answered_by="memory", text=question)
            else:
                rec = self.P.run(resolved, self.device, self.task, answer, {"paused": self.paused, "live": self.live})
                if notes: rec["context"] = notes
                if resolved != text: rec["resolved_request"] = resolved
                self._remember(n, resolved, rec)
                if rec.get("steps"):
                    self.pending = {"turn": n, "steps": rec["steps"], "reasoning": rec.get("reasoning", "")}
        if self.save and str(rec.get("answered_by", "")).startswith("memory"):
            self.P._finish(rec, True)          # approvals, cancellations and questions back go in the audit log too
        self.turns.append({"n": n, "user": text, "resolved": rec.get("resolved_request", text), "rec": rec})
        self._log(n, text, rec)
        return rec

    def context(self):
        """What Atlas remembers right now, as text."""
        out = [f"Device  : {self.device}   ({len(self.turns)} messages this session)"]
        if self.pending:
            out.append(f"Waiting : the plan from message {self.pending['turn']}:")
            out += [f"  {i}. {s['tool']} {self._args(s)}   [{s['when']}]" for i, s in enumerate(self.pending["steps"], 1)]
        else:
            out.append("Waiting : no plan")
        latest = {}
        for t, k, v in self.memory:
            vs = latest.setdefault(k, [])
            vs[:] = [x for x in vs if x[1] != v] + [(t, v)]       # one entry per value, at its latest message
        for k, vs in latest.items():
            out.append(f"{(lambda w: w[0].upper() + w[1:])(KIND_NAME.get(k, k).split()[0]):8.8s}: " + ", ".join(f"{v} (message {t})" for t, v in vs[-4:]))
        return "\n".join(out)

    def forget(self):
        self.memory, self.pending, self.asking = [], None, None

    # ------------------------------------------------------------------ follow-ups to the last plan
    def _follow_up(self, text, n):
        is_confirm, m_steps, is_cancel, m_why, is_undo = CONFIRM.match(text), STEPS.match(text), CANCEL.match(text), WHY.match(text), UNDO.match(text)
        if not (is_confirm or m_steps or is_cancel or m_why or is_undo): return None
        p = self.pending
        if p is None:
            last = self.turns[-1]["rec"] if self.turns else None
            if m_why and last and (last.get("text") or last.get("outcome")):
                why = (f"My last answer: {last['outcome']}. " + (last.get("text") or "")).strip()
                if last.get("guards"):
                    why += " The model proposed " + ", ".join(f"{g['tool']} ({g['why']})" for g in last["guards"]) + \
                           ". Safety checks removed them: a change needs its target (an IP, file, account, process ID) named in your request, and a question cannot change the device."
                return self._rec(text, "explanation (nothing to run)", text=why.strip())
            return self._rec(text, "nothing to approve", text="There is no plan waiting for an answer. Tell me what you would like me to check or do.")
        steps = p["steps"]
        if is_cancel:
            self.pending = None
            ran = [i for i, s in enumerate(steps, 1) if not waiting(s)]
            msg = "Cancelled. The steps that were waiting will not run."
            if ran:
                msg += " Already done when the plan was made: " + "; ".join(f"step {i} {steps[i-1]['tool']} ({steps[i-1]['undo']})" for i in ran) + "."
            return self._rec(text, f"cancelled the plan from message {p['turn']} (dry run: nothing executed)", text=msg,
                             cancelled_changes=sum(1 for s in steps if s["when"].startswith("after")))
        if m_why:
            if m_why.group(2):
                i = int(m_why.group(2))
                if not 1 <= i <= len(steps): return self._rec(text, "nothing to approve", text=f"The plan has {len(steps)} step(s); there is no step {i}.")
                s = steps[i - 1]
                return self._rec(text, "explanation (nothing to run)",
                                 text=f"Step {i}, {s['tool']} {self._args(s)}: {A.TOOLS[s['tool']][3]}. When: {s['when']}. Undo: {s['undo']}.")
            return self._rec(text, "explanation (nothing to run)", text=(p["reasoning"] or "No reason was given.") + " " +
                             " ".join(f"Step {i}: {s['tool']}, {s['when']}." for i, s in enumerate(steps, 1)))
        if is_undo:
            undo = [f"step {i} {s['tool']}: {s['undo']}" for i, s in enumerate(steps, 1) if s["risk"] > 0]
            return self._rec(text, "how to undo (dry run: nothing executed)",
                             text=("To reverse the plan from message %d: " % p["turn"] + "; ".join(undo) + ".") if undo else "Nothing in that plan changes the device, so there is nothing to undo.")
        # approve all, or chosen steps
        if is_confirm:
            chosen = list(range(1, len(steps) + 1))
        else:
            chosen = sorted({int(x) for x in re.findall(r"\d{1,2}", m_steps.group(1))})
            bad = [i for i in chosen if not 1 <= i <= len(steps)]
            if bad: return self._rec(text, "nothing to approve", text=f"The plan from message {p['turn']} has {len(steps)} step(s); there is no step {bad[0]}.")
        rec = self._rec(text, f"approved by you: step(s) {', '.join(map(str, chosen))} of the plan from message {p['turn']} (dry run: nothing executed)")
        for i in chosen:
            s = dict(steps[i - 1])
            s["when"] = ("already ran when the plan was made" if not s["when"].startswith("not run") else s["when"]) if not waiting(s) else "now, approved by you"
            rec["steps"].append(s)
        skipped = [i for i in range(1, len(steps) + 1) if i not in chosen and waiting(steps[i - 1])]
        if skipped:
            rec["text"] = f"Not approved, so cancelled: step(s) {', '.join(map(str, skipped))}."
        self.pending = None
        return rec

    # ------------------------------------------------------------------ "that IP", "it"
    def _candidates(self, kind):
        """Values of this kind from the most recent message that had any."""
        kinds = ("ip",) if kind == "ip" else ("domain", "url") if kind in ("domain", "url") else ("process", "pid") if kind == "process" else (kind,)
        for t in range(len(self.turns), 0, -1):
            vals = [(t, v) for tt, k, v in self.memory if tt == t and k in kinds]
            if vals: return vals
        return []

    def _resolve(self, text):
        notes = []
        out = text
        here = remembered_values(text)
        for m in list(REF.finditer(text)):
            kind = next(k for k in NOUN if m.group(k))
            if kind in here or (kind in ("domain", "url") and ("domain" in here or "url" in here)): continue   # this message names its own
            cands = self._candidates(kind)
            if not cands: continue
            vals = list(dict.fromkeys(str(v) for _, v in cands))
            if len(vals) > 1:
                self.asking = {"text": text, "span": m.group(0), "kind": kind, "options": vals}
                return text, notes, f"Which {KIND_NAME[kind]} do you mean: " + " or ".join(vals) + "? (You can answer with the value, or first / second.)"
            out = out.replace(m.group(0), self._phrase(kind, vals[0]), 1)
            notes.append(f"'{m.group(0)}' = {vals[0]} (from your message {cands[0][0]})")
        m = IT_VERB.search(out)
        if m and not remembered_values(out):
            last = None
            for t in range(len(self.turns), 0, -1):
                vals = [(k, v) for tt, k, v in self.memory if tt == t and k not in ("user",)]
                if vals: last = (t, vals); break
            if last:
                t, vals = last
                uniq = list(dict.fromkeys(str(v) for _, v in vals))
                if len(uniq) > 1:
                    self.asking = {"text": out, "span": m.group(2), "kind": "thing", "options": uniq, "pos": m.start(2)}
                    return out, notes, f"Which one do you mean: " + " or ".join(uniq) + "?"
                out = out[:m.start(2)] + uniq[0] + out[m.end(2):]
                notes.append(f"'{m.group(2)}' = {uniq[0]} (from your message {t})")
        return out, notes, None

    def _answer_choice(self, text, n):
        a, self.asking = self.asking, None
        pick = None
        low = text.lower().strip(" .!?")
        order = {"first": 0, "1": 0, "the first": 0, "the first one": 0, "first one": 0, "second": 1, "2": 1, "the second": 1,
                 "the second one": 1, "second one": 1, "third": 2, "3": 2, "last": -1, "the last one": -1}
        if low in order and abs(order[low]) <= len(a["options"]):
            pick = a["options"][order[low]]
        else:
            pick = next((o for o in a["options"] if o.lower() == low or o.lower() in low), None)
        if pick is None: return None      # not an answer to the question: treat as a new request
        if "pos" in a:
            resolved = a["text"][:a["pos"]] + pick + a["text"][a["pos"] + len(a["span"]):]
        else:
            resolved = a["text"].replace(a["span"], self._phrase(a["kind"], pick), 1)
        rec = self.P.run(resolved, self.device, self.task, None, {"paused": self.paused, "live": self.live})
        rec["context"] = [f"'{a['span']}' = {pick} (your answer)"]; rec["resolved_request"] = resolved
        self._remember(n, resolved, rec)
        if rec.get("steps"): self.pending = {"turn": n, "steps": rec["steps"], "reasoning": rec.get("reasoning", "")}
        return rec

    # ------------------------------------------------------------------ helpers
    def _remember(self, n, text, rec):
        for k, vs in remembered_values(text, rec).items():
            for v in vs: self.memory.append((n, k, v))

    def _rec(self, request, outcome, answered_by="memory", **kw):
        r = {"time": datetime.datetime.now(datetime.timezone.utc).isoformat(), "device": self.device, "task": self.task,
             "request": request, "answered_by": f"{answered_by} (this conversation)", "guards": [], "validator": None,
             "outcome": outcome, "steps": []}
        r.update(kw)
        return r

    @staticmethod
    def _phrase(kind, value):
        """Accounts and processes keep their noun ("the account kchen") so the rules and the model read them right."""
        return f"the account {value}" if kind == "user" else f"the process {value}" if kind == "process" else str(value)

    @staticmethod
    def _args(s):
        return " ".join(f"{k}={v}" for k, v in s["args"].items())

    def _log(self, n, text, rec):
        if not self.save: return
        os.makedirs(SESSIONS, exist_ok=True)
        slug = re.sub(r"[^A-Za-z0-9]+", "-", self.device).strip("-").lower()
        with open(os.path.join(SESSIONS, f"{slug}.jsonl"), "a") as f:
            f.write(json.dumps({"session": self.started, "n": n, "user": text, "outcome": rec.get("outcome"),
                                "context": rec.get("context"), "steps": [{"tool": s["tool"], "args": s["args"], "when": s["when"]} for s in rec.get("steps", [])],
                                "text": rec.get("text")}, ensure_ascii=False) + "\n")


def history(device, last=20):
    slug = re.sub(r"[^A-Za-z0-9]+", "-", device).strip("-").lower()
    p = os.path.join(SESSIONS, f"{slug}.jsonl")
    if not os.path.exists(p): return "No earlier conversations saved for this device."
    rows = [json.loads(l) for l in open(p)][-last:]
    return "\n".join(f"[{r['session']} #{r['n']}] {r['user'][:70]}  ->  {r['outcome']}" for r in rows)


# ---------------------------------------------------------------------------------------- self-test
def selftest():
    import pipeline as P
    P.BACKEND["name"] = "replay"
    import tempfile
    global SESSIONS
    SESSIONS = os.path.join(tempfile.mkdtemp(), "sessions")
    P.AUDIT = os.path.join(tempfile.mkdtemp(), "audit.jsonl")
    L = "Ubuntu 22.04 (linux)"; ok = 0
    def check(name, cond):
        nonlocal ok
        assert cond, name; ok += 1; print("  ok:", name)
    s = Session(L, pipeline=P, save=False)
    r = s.handle("1"); check("'1' with no plan waiting does not reach the model", r["outcome"] == "nothing to approve")
    r = s.handle("Block 203.0.113.77 for 2 days"); check("a plan is remembered", s.pending and s.pending["steps"][0]["tool"] == "block_ip")
    r = s.handle("why?"); check("'why?' explains the plan", r["outcome"].startswith("explanation") and "block_ip" in r["text"])
    r = s.handle("yes"); check("'yes' approves the waiting plan", r["outcome"].startswith("approved") and r["steps"][0]["tool"] == "block_ip" and s.pending is None)
    r = s.handle("look up that IP")
    check("'that IP' means the IP from earlier", r.get("resolved_request") == "look up 203.0.113.77" and r["steps"][0]["tool"] == "enrich_ip"
          and "message 2" in r["context"][0])
    r = s.handle("Reset kchen's password"); check("a disruptive step waits", s.pending["steps"][0]["when"].startswith("after"))
    r = s.handle("no"); check("'no' cancels it", r["outcome"].startswith("cancelled") and s.pending is None)
    r = s.handle("lock that account")
    check("'that account' means kchen", r.get("resolved_request") == "lock the account kchen" and r["steps"][0]["tool"] == "lock_account")
    r = s.handle("step 3"); check("a step that does not exist is refused", r["outcome"] == "nothing to approve" and "no step 3" in r["text"])
    s2 = Session(L, pipeline=P, save=False)
    s2.handle("Is 198.51.100.4 or 198.51.100.9 in our auth logs?")
    r = s2.handle("block that IP for an hour"); check("two candidates: Atlas asks which", r["outcome"].startswith("question back") and s2.asking)
    r = s2.handle("the second one")
    check("the answer picks the second IP", r.get("resolved_request") == "block 198.51.100.9 for an hour" and r["steps"][0]["args"]["ip"] == "198.51.100.9")
    s3 = Session(L, pipeline=P, save=False)
    s3.handle("scan /tmp/upload/invoice.pdf")
    r = s3.handle("quarantine it")
    check("'quarantine it' means the file from earlier", r.get("resolved_request") == "quarantine /tmp/upload/invoice.pdf" and r["steps"][0]["tool"] == "quarantine_file")
    r = s3.handle("block 203.0.113.5 and look up that IP")
    check("a message that names its own IP is not rewritten", "resolved_request" not in r)
    s5 = Session(L, pipeline=P, save=False)
    s5.handle("scan ~/Downloads for malware"); s5.handle("block 203.0.113.77 for 2 days")
    check("words and IPs are never remembered as accounts", not [v for t, k, v in s5.memory if k == "user"])
    r = s5.handle("lock that account"); check("so 'that account' stays unresolved", "resolved_request" not in r)
    s5.handle("Reset jdoe's password"); check("an account named in the wording is remembered", ("user", "jdoe") in [(k, v) for t, k, v in s5.memory])
    s6 = Session("Debian 12 (linux)", pipeline=P, save=True)
    s6.handle("Reset kchen's password"); n1 = P.recent_changes("Debian 12 (linux)")
    s6.handle("no"); n2 = P.recent_changes("Debian 12 (linux)")
    s6.handle("Reset jdoe's password"); s6.handle("yes"); n3 = P.recent_changes("Debian 12 (linux)")
    check("a cancelled change is taken off the rate limit, an approval is not counted twice", (n1, n2, n3) == (1, 0, 1))
    s4 = Session(L, pipeline=P, save=False)
    r = s4.handle("block that IP"); check("with nothing remembered, nothing is invented", "resolved_request" not in r and "context" not in r)
    print(f"session self-test: {ok} checks passed")


if __name__ == "__main__":
    selftest()
