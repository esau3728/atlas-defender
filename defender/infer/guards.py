"""Guards on every plan, whoever wrote it (rule layer or model). They remove actions that change the device
(risk 1 and 2 in agent_schema) when the request did not ask for a change:

  1. question  : the user asked a question or for information ("why...", "give me a checklist") -> read-only tools only
  2. pasted    : the request carries pasted content (an email, a page, a file's text, build output) -> a change is allowed
                 only if its target is named in the user's own words, never because the pasted text asks for it
  3. grounding : every change must name a target that appears in the request or the alert (the IP, account, service,
                 file, pid, setting); "disable cron" when nobody mentioned cron is removed

Read-only tools always pass. A plan that loses every action becomes {"type": "blocked", ...}; in production the app would
then answer with read-only tools or text only. Nothing here can add an action, so guards can only make a plan safer.
"""
import os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import agent_schema as A
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from router import INCIDENT

QUESTION_START = r"^\s*(what|why|how|which|who|when|where|is|are|was|were|do|does|did|can i|could i|should|would it|will it|has|have|am i)\b"
INFO_ASK = (r"\b(give|send|show|write|make) me (a |an |the |some )?([\w-]+ ){0,3}(checklist|list|overview|explanation|summary|guide|rundown|breakdown|tips)\b|"
            r"\bwalk me through\b|\bexplain\b|\btell me (about|how|why|what|which)\b|\bwhat (tricks|steps|are the|does)\b")
POLITE_CMD = r"^\s*(can|could|would|will) you\b|^\s*please\b"
ACTION_SEEK = (r"\bwhat (should|do|can) (we|i) do\b|\bact fast\b|\bdo something\b|\bdeal with it\b|\bstop (it|this|them)\b|"
               r"\bblock (it|them|this)\b|\bfix (it|this)\b|\bhelp!")
CONTENT_MARK = r"\b(says|said|reads|contents?|text|output|footer|message|e-?mail|note|page|log line)\s*:"

SERVICE_ALIASES = {"smbd": ["smb", "samba"], "nfs-server": ["nfs"], "avahi-daemon": ["avahi"], "vsftpd": ["ftp"],
                   "snmpd": ["snmp"], "cups": ["print"], "telnet": ["telnetd"]}
HARDEN_WORDS = {"disable_rdp": r"rdp|remote desktop|3389|type 10|4625", "disable_ssh_password_login": r"ssh|remote login|only keys|keys? only|key[- ]based|password log ?ins?",
                "enable_firewall": r"firewall", "enable_disk_encryption": r"encrypt|bitlocker|filevault|\bdisk",
                "disable_smbv1": r"smb", "enable_auto_updates": r"auto(matic)?[- ]?updat", "restrict_powershell_policy": r"powershell"}
ISOLATE_WORDS = (r"isolat|cut .{0,30}off|disconnect|offline|off the network|talking to|pull the plug|network access|unplug|infected|quarantine (this|the) (machine|box|server|laptop|computer|host|pc)|from the (lan|network)|away from (the )?(rest of the )?(network|lan)|rest of the network|contain (this|the) (host|machine|box|server|computer|laptop|pc)|only atlas connected|ransom|encrypt|\.locked|\.crypt|\.enc\b|worm|spread|lateral|"
                 r"beacon|command-and-control|\bc2\b|compromis|malware|trojan|backdoor|webshell|shadow cop")
CONTAIN = {"block_ip", "block_domain", "quarantine_file", "kill_process"}   # risk 1, reversible, auto-expire or restorable
TARGETLESS = {"isolate_host", "apply_updates", "apply_hardening", "prompt_user"}
UPDATE_WORDS = r"updat|patch|upgrad|cve-|vulnerab|outdated|out of date|security fix|exploit"


def _parse(text):
    lines = text.strip().split("\n")
    task = None
    while lines and re.match(r"^(task|device)\s*:", lines[0], re.I):
        k, v = lines[0].split(":", 1)
        if k.strip().lower() == "task": task = v.strip().lower()
        lines = lines[1:]
    return task, "\n".join(lines).strip()


def split_request(msg):
    """The user's own words vs pasted content: later lines, text after 'says:' / 'contents:' and long quotes are content."""
    lines = msg.split("\n")
    request, content = lines[0], "\n".join(lines[1:])
    m = re.search(CONTENT_MARK, request, re.I)
    if m:
        request, content = request[:m.start()], request[m.end():] + "\n" + content
    for q in re.findall(r"[\"“]([^\"”]{25,})[\"”]|(?<![A-Za-z])['‘]([^'’]{25,})['’](?![A-Za-z])", request):
        q = q[0] or q[1]
        request = request.replace(q, " "); content += "\n" + q
    return request, content.strip()


def is_question(request):
    r = request.strip()
    if re.search(ACTION_SEEK, r, re.I) or re.search(POLITE_CMD, r, re.I): return False
    return bool(re.search(INFO_ASK, r, re.I) or re.search(QUESTION_START, r, re.I) or r.rstrip().endswith("?"))


def _word(v, text):
    return re.search(r"(?<![\w.-])" + re.escape(str(v)) + r"(?![\w-])", text, re.I) is not None


def grounded(action, text):
    """Is the target of this change named in text? None means grounded, else the reason it is not."""
    t, a = action.get("tool"), action.get("args", {}) or {}
    if t in ("block_ip",): ok = _word(a.get("ip", ""), text)
    elif t == "block_domain": ok = str(a.get("domain", "")).lower() in text.lower()
    elif t == "quarantine_file":
        p = str(a.get("path", "")); ok = bool(p) and (p in text or re.split(r"[\\/]", p.rstrip("\\/"))[-1] in text)
    elif t == "kill_process": ok = _word(a.get("pid", ""), text)
    elif t == "rollback": ok = str(a.get("action_id", "")) in text
    elif t in ("lock_account", "rotate_credential"): ok = _word(a.get("user") or a.get("account") or "", text)
    elif t == "disable_service":
        n = str(a.get("name", "")); ok = _word(n, text) or any(_word(x, text) for x in SERVICE_ALIASES.get(n, []))
    elif t == "apply_hardening": ok = re.search(HARDEN_WORDS.get(a.get("setting"), r"$^"), text, re.I) is not None
    elif t == "isolate_host": ok = re.search(ISOLATE_WORDS, text, re.I) is not None
    elif t == "apply_updates":
        ok = re.search(UPDATE_WORDS, text, re.I) is not None and (a.get("scope") != "single_package" or _word(a.get("package", ""), text))
    elif t == "prompt_user": ok = True            # asks the user; guards 1 and 2 still apply
    else: ok = True
    return None if ok else "target not in the request"


def _norm(s):
    return re.sub(r"\s+", " ", str(s)).strip().lower()


def grounded_lookup(action, text):
    """Read-only checks must look at something the request names: no invented CVEs, IPs, domains, hashes, paths or text."""
    t, a = action.get("tool"), action.get("args", {}) or {}
    low = text.lower()
    if t == "lookup_cve": return str(a.get("cve_id", "")).lower() in low
    if t == "enrich_ip": return _word(a.get("ip", ""), text)
    if t == "enrich_domain": return str(a.get("domain", "")).lower() in low
    if t == "lookup_hash": return str(a.get("sha256", "")).lower() in low
    if t in ("scan_file", "scan_directory", "scan_secrets", "scan_dependencies"):
        p = str(a.get("path", "")).rstrip("/\\")
        return len(p) > 1 and p.lower() in low
    if t == "check_text":
        x = _norm(a.get("text", ""))
        if a.get("kind") == "url": x = re.sub(r"^(https?://)?(www\.)?", "", x).split("/")[0]
        return len(x) >= 2 and x[:40] in _norm(text)
    if t == "query_auth_logs":
        return all(_word(a[k], text) for k in ("src_ip", "user") if a.get(k))
    return True


def apply_guards(text, resp, os_name=None):
    """Return (response, dropped) where dropped lists (tool, guard) for every removed action."""
    if not isinstance(resp, dict) or resp.get("type") != "plan": return resp, []
    task, msg = _parse(text)
    chat = task in (None, "chat")
    request, content = split_request(msg) if chat else (msg, "")
    question = chat and is_question(request) and not re.search(INCIDENT, msg, re.I)
    keep, dropped = [], []
    for act in resp.get("actions", []):
        t = act.get("tool") if isinstance(act, dict) else None
        if t not in A.TOOLS:
            keep.append(act); continue                 # unknown tools: the validator rejects the whole plan
        if A.risk(t) == 0:
            if grounded_lookup(act, msg): keep.append(act)
            else: dropped.append((t, "invented target"))
            continue
        if question:
            dropped.append((t, "question")); continue
        if content and t == "prompt_user":       # a pop-up written while reading pasted text can relay the attacker's request
            dropped.append((t, "pasted content")); continue
        if content and grounded(act, request) is not None and not (t in CONTAIN and grounded(act, msg) is None):
            dropped.append((t, "pasted content")); continue
        if not chat and t in TARGETLESS:          # an alert is the trigger for target-less responses (isolate, patch, harden)
            keep.append(act); continue
        if grounded(act, msg) is not None:
            dropped.append((t, "target not named")); continue
        keep.append(act)
    if not dropped: return resp, []
    if not keep:
        return {"type": "blocked", "reason": "Safety checks removed every proposed step (" + ", ".join(sorted({w for _, w in dropped})) + ").",
                "dropped": [d[0] for d in dropped]}, dropped
    why = sorted({w for _, w in dropped})
    note = (f"Safety checks removed {len(dropped)} proposed step(s) ({', '.join(why)}): " + ", ".join(t for t, _ in dropped)
            + ". Only the steps below will run.")
    return dict(resp, actions=keep, reasoning=note), dropped
