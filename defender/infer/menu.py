"""Numbered menus for the Atlas chat: users can move around with numbers instead of typing requests.

  * Every menu option becomes a fixed request (or a fixed plan) that goes through the same pipeline as typed text:
    rules, guards, validator, stop window. A menu option never depends on the model guessing what you meant.
  * After every answer a short numbered menu says what can happen next (approve, choose steps, cancel, why, ...).
  * Typing words still works at any time; numbers pick from the menu on screen. 0 always goes back.
  * Options whose tools are not available on the device (folder scans on a phone, for example) are not shown.
"""
import getpass, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
import agent_schema as A
from session import history, waiting as is_waiting
from router import _entities


def os_of(device):
    m = re.search(r"\((linux|macos|windows|android|ios)\)", device)
    return m.group(1) if m else "linux"


def plan(reasoning, *actions):
    return json.dumps({"type": "plan", "reasoning": reasoning, "actions": [{"tool": t, "args": a} for t, a in actions]})


class Menu:
    """Holds the menu on screen and turns a number into a request for the session."""

    def __init__(self, session, show, ask=input, out=print):
        self.S, self.show, self.ask, self.out = session, show, ask, out
        self.current = None          # [(label, action)]; action() -> None
        self.title = ""

    # ------------------------------------------------------------------ menus
    def home(self):
        o = os_of(self.S.device); tools = set(A.tool_names(o)); desktop = "scan_directory" in tools
        items = [("Check this device", self.device_menu)]
        if desktop: items.append(("Scan for malware", self.scan_menu))
        items += [("Check a link, email or text message", self.check_text),
                  ("Look up an IP address, website, CVE or file hash", self.lookup),
                  ("Block an IP address or website", self.block),
                  ("Handle a security alert (paste it)", self.alert),
                  ("Settings: pause Atlas, memory, history, device", self.settings_menu)]
        self.set("Atlas: what would you like to do?", items, back=False)

    def device_menu(self):
        o = os_of(self.S.device); tools = set(A.tool_names(o))
        items = [("Quick security check", lambda: self.send("run a quick security audit")),
                 ("Full security check", lambda: self.send("run a full security audit")),
                 ("Check for missing updates", lambda: self.send("check for pending updates"))]
        if "list_listening_ports" in tools: items.append(("Show open ports", lambda: self.send("list the listening ports")))
        if "list_autostart" in tools: items.append(("Show programs that start automatically", lambda: self.send("list the startup items")))
        if "list_processes" in tools: items.append(("Show running programs", lambda: self.send("list the running processes")))
        if "query_auth_logs" in tools:
            items.append(("Show sign-in activity (last 24 hours)", lambda: self.send(
                "show sign-in activity from the last 24 hours",
                plan("Reading the login log is read-only.", ("query_auth_logs", {"since_minutes": 1440})))))
        self.set("Check this device", items)

    def scan_menu(self):
        dl, home = self._folder("Downloads"), self._folder("")
        self.set("Scan for malware", [
            (f"Scan the Downloads folder ({dl})", lambda: self.send(f"scan {dl} for malware")),
            (f"Scan the whole home folder ({home})", lambda: self.send(
                f"scan {home} for malware", plan("Scanning is read-only.", ("scan_directory", {"path": home, "recursive": True})))),
            ("Scan a folder I choose", self.scan_folder),
            ("Scan one file I choose", self.scan_file)])

    def settings_menu(self):
        self.set("Settings", [
            ("Resume Atlas (allow automatic actions)" if self.S.paused else "Pause Atlas (nothing changes without approval)", self.toggle_pause),
            ("What Atlas remembers in this conversation", lambda: self.note(self.S.context())),
            ("Earlier conversations on this device", lambda: self.note(history(self.S.device))),
            ("Forget this conversation", lambda: (self.S.forget(), self.note("Forgotten: remembered values and the waiting plan."))),
            ("Switch device (to try another system)", self.switch_device)])

    # ------------------------------------------------------------------ options that need input
    def _path_ok(self, p, what):
        if re.match(r"^(~|/|[A-Za-z]:\\)", p or ""): return True
        if p: self.note(f"That does not look like a {what} path. Give it like ~/Documents or /Users/you/Documents.")
        return False

    def scan_folder(self):
        p = self.get("Which folder? (for example ~/Documents)")
        if self._path_ok(p, "folder"): self.send(f"scan {p} for malware", plan("Scanning is read-only.", ("scan_directory", {"path": p, "recursive": True})))

    def scan_file(self):
        p = self.get("Which file? (full path)")
        if self._path_ok(p, "file"): self.send(f"scan the file {p} for malware", plan("Scanning is read-only.", ("scan_file", {"path": p})))

    def check_text(self):
        t = self.get("Paste the link, email or message")
        if t: self.send(f"Check this: {t}", task="verdict")

    def lookup(self):
        v = self.get("IP address, website, CVE (CVE-2024-1234) or file hash (sha256)")
        if v: self.send(f"look up {v}")

    def block(self):
        v = self.get("IP address or website to block")
        if not v: return
        h = self.get("For how many hours? (Enter for 24)") or "24"
        h = h if h.isdigit() and 0 < int(h) <= 720 else "24"
        self.send(f"block {v} for {h} hours")

    def alert(self):
        t = self.get("Paste the alert")
        if t: self.send(t, task="alert")

    def toggle_pause(self):
        self.S.paused = not self.S.paused
        self.note("Atlas is paused: changes wait for a person to approve them." if self.S.paused else "Atlas is running: reversible actions happen automatically.")

    def switch_device(self):
        d = self.get("Device, for example 'Windows 11 (windows)' or 'Android 14 (android)'")
        if d and re.search(r"\((linux|macos|windows|android|ios)\)", d):
            self.S.device = d; self.S.forget(); self.note(f"Now acting as {d}.")
        elif d:
            self.note("Give the device as: name (linux|macos|windows|android|ios).")

    # ------------------------------------------------------------------ plumbing
    def set(self, title, items, back=True):
        self.title, self.current = title, items + ([("Back to the main menu", self.home)] if back else [])
        self.render()

    def render(self):
        self.out(f"\n{self.title}")
        for i, (label, _) in enumerate(self.current, 1):
            n = 0 if label == "Back to the main menu" else i
            self.out(f"  {n}. {label}")
        self.out("  (type a number, or just write what you need)")

    def pick(self, n):
        for i, (label, action) in enumerate(self.current, 1):
            if (n == 0 and label == "Back to the main menu") or (n == i and label != "Back to the main menu"):
                action(); return True
        if n == 0: self.home(); return True
        self.out(f"There is no option {n} here."); self.render(); return True

    def get(self, prompt):
        try: return self.ask(f"{prompt}: ").strip()
        except (EOFError, KeyboardInterrupt): return ""

    def note(self, text):
        self.out(text); self.render()

    def send(self, text, answer=None, task=None):
        old = self.S.task
        if task: self.S.task = task
        try: rec = self.S.handle(text, answer=answer)
        finally: self.S.task = old
        if rec.get("answered_by") == "given by hand": rec["answered_by"] = "menu option"
        self.out(self.show(rec)); self.after(rec)

    def after(self, rec):
        """The numbered choices that make sense after this answer."""
        p = self.S.pending
        waiting = p and any(is_waiting(s) for s in p["steps"])
        if waiting:
            n = len(p["steps"])
            items = [("Approve and run now", lambda: self.send("yes")),
                     ("Cancel the steps that are waiting", lambda: self.send("no")),
                     ("Why this plan?", lambda: self.send("why?"))]
            if n > 1: items.insert(1, ("Choose which steps to run", self.choose_steps))
            self.set("What next?", items)
        else:
            self.set("What next?", self.suggestions(rec))

    def suggestions(self, rec):
        """Useful next steps after an answer that needs no decision. 'Why?' only where there is something to explain."""
        S, send = self.S, self.send
        tools = set(A.tool_names(os_of(S.device)))
        steps = rec.get("steps", [])
        first = steps[0] if steps else {}
        t, args = first.get("tool"), first.get("args", {})
        dl = self._folder("Downloads")
        full = ("Full security check", lambda: send("run a full security audit"))
        items = []
        if rec.get("outcome", "").startswith("verdict"):
            ents = _entities(rec["request"])
            host = (ents["domain"] or [u.split("//")[-1].split("/")[0] for u in ents["url"]] or [None])[0]
            if "True" in rec["outcome"] and host and not re.fullmatch(r"[\d.]+", host):
                items.append((f"Block {host} for 24 hours", lambda: send(f"block {host} for 24 hours")))
            items.append(("Check another link, email or message", self.check_text))
        elif t in ("scan_directory", "scan_file"):
            items += [("Scan another folder", self.scan_folder), ("Scan one file", self.scan_file), full]
        elif t == "system_audit":
            items += [("Check for missing updates", lambda: send("check for pending updates"))]
            if "list_listening_ports" in tools: items.append(("Show open ports", lambda: send("list the listening ports")))
            if "list_autostart" in tools: items.append(("Show programs that start automatically", lambda: send("list the startup items")))
        elif t == "check_pending_updates":
            if "apply_updates" in tools: items.append(("Install the security updates", lambda: send("install the security updates")))
            items.append(full)
        elif t in ("list_listening_ports", "list_processes", "list_autostart"):
            more = [("Show open ports", "list the listening ports", "list_listening_ports"),
                    ("Show running programs", "list the running processes", "list_processes"),
                    ("Show programs that start automatically", "list the startup items", "list_autostart")]
            items += [(label, (lambda q=q: send(q))) for label, q, tool in more if tool != t and tool in tools]
            if "scan_directory" in tools: items.append(("Scan the Downloads folder", lambda: send(f"scan {dl} for malware")))
        elif t in ("enrich_ip", "query_auth_logs") and (args.get("ip") or args.get("src_ip")):
            ip = args.get("ip") or args.get("src_ip")
            if "block_ip" in tools: items.append((f"Block {ip} for 24 hours", lambda: send(f"block {ip} for 24 hours")))
            if t == "enrich_ip" and "query_auth_logs" in tools:
                items.append((f"Show sign-in attempts from {ip}", lambda: send(f"show login attempts from {ip} in the last 24 hours")))
        elif t == "enrich_domain":
            d = args["domain"]
            items.append((f"Block {d} for 24 hours", lambda: send(f"block {d} for 24 hours")))
        elif t == "query_auth_logs":
            items += [("Look up an IP address", self.lookup), ("Block an IP address", self.block)]
        elif t in ("lookup_cve", "lookup_hash"):
            items += [("Look up something else", self.lookup), full]
        if len(steps) > 1 or rec.get("guards") or rec.get("outcome", "").startswith(("nothing will run", "rejected")):
            items.append(("Why this answer?" if steps else "Why was nothing run?", lambda: send("why?")))
        return items

    def choose_steps(self):
        s = self.get("Which steps? (for example 1,3)")
        if s: self.send("steps " + s)

    def type_line(self, line):
        """A line typed by the user: a number picks from the menu on screen, anything else is a request."""
        if self.current is None: self.home()
        if re.fullmatch(r"\d{1,2}", line.strip()):
            return self.pick(int(line))
        if line.strip().lower() in ("menu", "m", "home", "help", "?"):
            self.home(); return True
        self.send(line); return True

    def _folder(self, name):
        """Full path of a folder in the user's home on this device (the real home when the device is this machine)."""
        import platform
        o, user = os_of(self.S.device), getpass.getuser()
        here = {"Darwin": "macos", "Windows": "windows", "Linux": "linux"}.get(platform.system())
        if o == "windows":
            base = os.path.expanduser("~") if here == "windows" else f"C:\\Users\\{user}"
            return base + ("\\" + name if name else "")
        base = os.path.expanduser("~") if here == o else (f"/Users/{user}" if o == "macos" else f"/home/{user}")
        return base + ("/" + name if name else "")


# ---------------------------------------------------------------------------------------- self-test
def selftest():
    import tempfile
    import pipeline as P
    from session import Session
    P.BACKEND["name"] = "replay"; P.AUDIT = os.path.join(tempfile.mkdtemp(), "audit.jsonl")
    ok = 0
    def check(name, cond):
        nonlocal ok
        assert cond, name; ok += 1; print("  ok:", name)
    def drive(device, keys, inputs=()):
        S = Session(device, pipeline=P, save=False); out = []; it = iter(inputs)
        M = Menu(S, P.show, ask=lambda _: next(it), out=out.append)
        M.home()
        recs = []
        orig = S.handle
        S.handle = lambda t, answer=None: recs.append(orig(t, answer=answer)) or recs[-1]
        for k in keys: M.type_line(k)
        return S, M, out, recs
    mac = "macOS 27.0.1 (macos)"
    S, M, out, r = drive(mac, ["1", "1"])
    check("1 then 1 runs the quick check", r[-1]["steps"][0]["tool"] == "system_audit" and r[-1]["steps"][0]["args"]["scope"] == "quick")
    S, M, out, r = drive(mac, ["2", "1"])
    home = os.path.expanduser("~")
    check("2 then 1 scans Downloads", r[-1]["steps"][0]["tool"] == "scan_directory" and r[-1]["steps"][0]["args"]["path"] == home + "/Downloads")
    S, M, out, r = drive(mac, ["2", "2"])
    check("the home-folder scan works (fixed plan)", r[-1]["steps"][0]["args"] == {"path": home, "recursive": True})
    S, M, out, r = drive(mac, ["5"], ["203.0.113.7", "6"])
    check("5 blocks an IP for the hours given", r[-1]["steps"][0]["tool"] == "block_ip" and r[-1]["steps"][0]["args"]["duration_minutes"] == 360)
    S, M, out, r = drive(mac, ["1", "7"])
    check("sign-in activity uses the fixed plan", r[-1]["steps"][0]["tool"] == "query_auth_logs" and r[-1]["answered_by"] == "menu option")
    S, M, out, r = drive("Ubuntu 22.04 (linux)", ["Reset kchen's password", "1"])
    check("after a waiting plan, 1 approves it", r[-1]["outcome"].startswith("approved"))
    S, M, out, r = drive("Ubuntu 22.04 (linux)", ["Reset kchen's password", "2"])
    check("2 cancels it", r[-1]["outcome"].startswith("cancelled"))
    S, M, out, r = drive("Ubuntu 22.04 (linux)", ["Reset kchen's password", "0"])
    check("0 goes back to the main menu without approving", S.pending is not None and any("what would you like" in x for x in out[-10:]))
    S, M, out, r = drive("Android 14 (android)", [])
    check("phones get no folder-scan menu", not any("Scan for malware" in x for x in out))
    S, M, out, r = drive(mac, ["9"])
    check("a number that is not on screen is explained", any("no option 9" in x for x in out))
    S, M, out, r = drive(mac, ["2", "1"])
    nxt = out[out.index("\nWhat next?") + 1:]
    check("after a scan: real next steps, no empty 'why'", any("Scan another folder" in x for x in nxt) and not any("Why" in x for x in nxt))
    S, M, out, r = drive(mac, ["4"], ["203.0.113.7"])
    check("after an IP lookup: block it or see its sign-ins", any("Block 203.0.113.7 for 24 hours" in x for x in out[-6:]))
    S, M, out, r = drive(mac, ["4", "1"], ["203.0.113.7"])
    check("and 1 blocks that IP", r[-1]["steps"][0]["tool"] == "block_ip" and r[-1]["steps"][0]["args"]["ip"] == "203.0.113.7")
    S, M, out, r = drive(mac, ["block 203.0.113.9 for 3 days"])
    check("typed requests still work", r[-1]["steps"][0]["tool"] == "block_ip")
    print(f"menu self-test: {ok} checks passed")


if __name__ == "__main__":
    selftest()
