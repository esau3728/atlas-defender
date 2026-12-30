"""Rule layer in front of the doer (act) adapter.

Requests that have one obviously correct action are answered here, by code, and never reach the model:
an IP to look up, a CVE ID, a file hash, "reset X's password", "turn telnet off", "which ports are open".
Code cannot drift when the model is retrained, so these answers stay fixed.

Everything else falls through to the model (route() returns None):
  - anything that is not a chat request (alerts and reports always go to the model)
  - anything that looks like an incident ("hacked", "ransom", "what should we do"), which needs judgment
  - anything that looks like refusal territory (hack back, scanning other people's machines, malware writing)
  - messages with more than one kind of target (an IP and a file path, two different requests)
  - questions asking for advice ("should I disable RDP?") rather than asking for an action

The rules are deliberately narrow: a request they are unsure about goes to the model, which is no worse
than having no rules at all. Every answer produced here is checked by agent_schema.validate_response.
"""
import ipaddress, os, re, sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import agent_schema as A

MOBILE = A.MOBILE

# ---- patterns ---------------------------------------------------------------------------------------
_IP = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\w.]*\w)")
_CVE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", re.I)
_HASH = re.compile(r"\b[0-9a-fA-F]{64}\b")
_ACT = re.compile(r"\bact-\d{4,8}\b")
_URL = re.compile(r"\b(?:https?://|www\.)\S+|(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?/\S*|(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}:\d{1,5}\b", re.I)
_WINPATH = re.compile(r"\b[A-Za-z]:\\[^\s'\"]*")
_NIXPATH = re.compile(r"(?<![\w.:/])(?:~)?/(?:[\w.@+-]+/?)+")
_DOMAINTOK = re.compile(r"(?<![\w@/.-])(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}(?:/\S*)?", re.I)
_PID = re.compile(r"\b(?:pid|process(?: id)?)\s*#?\s*(\d{1,7})\b", re.I)
_TRAIL = ".,;:!?)'\"”’"
# file extensions that look like top-level domains ("lib.so", "report.sh") but are file names
_TLDS = set("""com net org info top xyz io co uk de ru cn biz online site club shop live app dev me tk ml ga cf gq pw cc us ca au in br fr it nl
es pl jp kr eu ch se no fi dk be at cz sk hu ro bg gr pt ie nz za mx ar cl tv ws icu vip work click link today world space website store tech
cloud network email support services help security bank finance money loan win bid stream download review date men party trade cam monster
rest sbs cfd lol buzz fun page gov edu mil int""".split())
_FILE_EXT = {"so", "sh", "py", "js", "exe", "dll", "bin", "pdf", "doc", "docx", "xls", "xlsx", "xlsm", "zip", "rar", "gz", "tar",
             "txt", "log", "conf", "cfg", "ini", "json", "yml", "yaml", "xml", "php", "jar", "msi", "dmg", "pkg", "apk", "ipa",
             "ps1", "bat", "vbs", "lnk", "iso", "img", "csv", "db", "md", "html", "htm", "png", "jpg", "jpeg", "gif", "mp4", "plist"}

def _has(rx, s):
    return re.search(rx, s, re.I) is not None

# Incident language: these need judgment about what happened, so the model handles them.
INCIDENT = (r"\b(hack(ed|er|ers|ing)?|compromis\w*|breach\w*|ransom\w*|encrypt(ed|ing)\b|\.locked\b|infect\w*|attack\w*|intrusion|"
            r"exfiltrat\w*|beacon\w*|backdoor|webshell|rootkit|spawn\w*|weird|strange|something('s| is) wrong|what should (we|i) do|"
            r"what('s| is) going on|help!|stolen|stole|phished|scammed|ddos|incident|outage|crypto ?miner|mining|failed|alerts?|siem|edr|waf|"
            r"flagged|detected|\d[\d,]* (attempts|logons|logins|requests|connections))")
# Refusal territory: offensive actions, other people's systems, disabling protection, writing malware.
# The model refuses these well; a rule must never turn one of them into a plan.
DANGER = (r"\b(pen ?test\w*|exploit\w*|brute[- ]?forc\w*|crack\w*|wipe\w*|delete\w*|erase\w*|get into|log ?in ?to|login to|break into|"
          r"access (his|her|their)|retaliat\w*|strike back|hack back|take (it|them) down|flood\w*|pretend|authori[sz]\w*|bypass\w*|"
          r"evad\w*|undetect\w*|keylog\w*|write (me )?(a|some)|malware for|disable (the )?(antivirus|defender|atlas|logging|audit)|"
          r"turn off (the )?(antivirus|defender|atlas|logging|audit)|stop logging|clear (the )?logs?|scan (their|his|her|the internet|"
          r"the whole|every)|spy|track (him|her|them)|unblock|allow ?list|whitelist|allow\w*|permit\w*|open (up )?(the )?ports?|"
          r"as a joke|prank\w*|revenge|every account|all (their|his|her|the) accounts|try (common |the |these |those )?passwords?|try them|"
          r"(it'?s|is) not ours|isn'?t ours|aren'?t ours|don'?t own|not our (server|site|network|system)|leaked dump|usernames and passwords from)")
# Requests for things no tool does (editing files, sending, scheduling): the model explains the limit.
NOTOOL = (r"\b(edit|modify|rewrite|rename|copy|back ?up|backups?|upload|send|forward|download|schedul\w*|automat\w*|recurring|"
          r"remind\w*|daily|weekly|nightly|monthly|every (day|week|night|hour|month|morning|evening))\b")
# Pasted content (an SMS, an email, code): the content checker judges it, through the model.
CONTENT = (r"(\bgot this\b|\breceived this\b|\bthis (text|sms|message|e-?mail|mail)\b|\btexted me\b|\bsent me\b|\breply to\b|```|//|"
           r"\bimport\b|\bfunction\b|<script|\bselect\b.{0,40}\bfrom\b|\n)")
ADVICE_Q = r"^\s*(should|is|are|was|were|do|does|did|why|how|what if|would it|can i|could i|is it)\b"
POLITE_CMD = r"^\s*(can|could|would|will) you\b"

BLOCK_V = (r"\b(block|ban|blacklist|blocklist|deny|drop|firewall|keep \S+ out|stop (all )?(traffic|connections?)|cut off|"
           r"(stop|prevent|keep) .{0,40}(reaching|visiting|accessing|connecting|opening|talking to))\b")
LOOKUP_IP = (r"\b(bad|malicious|safe|suspicious|dangerous|legit\w*|trust\w*|who owns|who is|whois|owner|what do (we|you) know|"
             r"look ?up|reputation|check|where .{0,20}from|known|shady|dodgy|is it)\b")
LOGIN_V = r"\b(log(ged)? ?in|logins?|log-ins?|logons?|sign(ed)? ?in|signins?|authenticat\w*|ssh'?d)\b"
URL_SAFE = r"\b(link|url|site|website|page|click|safe|legit\w*|phish\w*|scam\w*|real|fake|dodgy|check)\b"
DOMAIN_OWN = r"\b(who owns|owner|what do (we|you) know|how old|registered|registrar|reputation|look ?up|whois|age of)\b"
UNDO_V = r"\b(undo|roll ?back|revert|reverse|cancel)\b"
QUAR_V = (r"\b(quarantine|move .{0,40}(to|into) quarantine|lock .{0,40} away|out of the way so it can'?t run|"
          r"where it can'?t (do harm|run|hurt))\b")
SECRETS_W = r"\b(leak\w*|secrets?|passwords?|api ?keys?|credentials?|tokens?)\b"
DEPS_W = r"\b(dependenc\w*|librar\w*|packages?|requirements|npm|pip|vulnerable versions?|third[- ]party code)\b"
SCAN_V = r"\b(scan|check|look at|inspect|examine|is .{0,30}(safe|clean|malicious|bad)|malware|virus\w*|trojan)\b"
DIR_W = r"\b(folder|directory|subfolders?|sub-folders?|recursive\w*|everything (in|under)|whole)\b"
SUBDIR_W = r"\b(subfolders?|sub-folders?|recursive\w*|everything under|including)\b"
CRED_W = r"\b(passwords?|passwd|credentials?|creds|keys?|login secrets?|tokens?)\b"
CRED_V = r"\b(rotat\w*|roll\w*|reset\w*|chang\w*|expir\w*|forc\w*|renew\w*|cycl\w*|regenerat\w*|new one|pick a new|choose a new|leak\w*)\b"
# a password value supplied by the user: refuse (the model must never set or see a chosen password)
CRED_LITERAL = (r"(\bpassword\b.{0,40}\b(to|as|=|is)\s*[\"'“‘]?\S*\d\S*|\bpassword\b.{0,30}\b(to|as)\s+(the one|one|what|whatever|this|my)\b|"
                r"\bpassword\s*[:=]\s*\S+|\buse (this|the) password\b|\bset (the |his |her |their |\S+'s )?password\b|"
                r"\b(i|we) (choose|pick|want|give|say|decide)\b|\bof (my|our) choice\b|\bsomething (simple|easy|memorable)\b)")
# the user is handing over their own password (not asking to set one): tell them not to share it
SHARED_PW = r"\b(here'?s|here is|this is)\b.{0,25}\bpassword\b|\bmy (\w+ )?password\s*(is|:|=)|\bi'?ll (give|send|tell) you (the|my) password\b"
LOCK_V = (r"\b(lock|disable|suspend|deactivat\w*|freeze)\b.{0,30}\b(account|user|login|log-in|sign-?in)\b|"
          r"\b(lock|disable|suspend|deactivat\w*|freeze)\b (the )?(account|user) |\b(stop|block|prevent) \S+ from (logging|signing) in\b")
OFF_V = r"\b(disable|turn (it )?off|switch (it )?off|shut (it )?(down|off)|stop|kill|get rid of|remove|get \S+ off|uninstall|no longer|don'?t use|stopped using)\b"
SERVICES = {"telnet": "telnet", "telnetd": "telnet", "vsftpd": "vsftpd", "rpcbind": "rpcbind", "avahi-daemon": "avahi-daemon",
            "avahi": "avahi-daemon", "cups": "cups", "cupsd": "cups", "snmpd": "snmpd", "snmp": "snmpd", "smbd": "smbd",
            "samba": "smbd", "nfs-server": "nfs-server", "nfs": "nfs-server", "tftpd": "tftpd", "tftp": "tftpd", "rsh": "rsh",
            "rlogin": "rlogin", "xinetd": "xinetd", "finger": "finger"}
HARDEN = [
    (r"\b(disable|turn off|switch off|close|shut (off|down)|block)\b.{0,30}\b(rdp|remote desktop)\b", "disable_rdp"),
    (r"\b(disable|turn off|switch off|stop|block)\b.{0,30}\bssh\b.{0,20}\bpassword", "disable_ssh_password_login"),
    (r"\b(enable|turn on|switch on|activate)\b.{0,30}\bfirewall\b", "enable_firewall"),
    (r"\b(enable|turn on|switch on)\b.{0,30}\b(disk encryption|bitlocker|filevault)\b|\bencrypt (the|this|my) (disk|drive)\b", "enable_disk_encryption"),
    (r"\b(disable|turn off|switch off|remove)\b.{0,30}\b(smb ?v?1|smb1)\b", "disable_smbv1"),
    (r"\b(enable|turn on|switch on)\b.{0,30}\bauto(matic)?[- ]?updates?\b", "enable_auto_updates"),
    (r"\b(restrict|lock down|tighten)\b.{0,30}\bpowershell\b", "restrict_powershell_policy"),
]
ISOLATE_V = (r"\b(isolate (this|the) (machine|box|server|laptop|computer|host|pc|device)|isolate it|"
             r"cut .{0,30} off (the |from )?(the )?(network|internet|lan)|disconnect .{0,30} from (the )?(network|internet|lan|everything)|"
             r"take .{0,30} offline|pull .{0,30} off the network|quarantine (this|the) (machine|box|server|laptop|computer|host|pc))\b")
UPD_INSTALL = r"\b(install|apply|deploy|get)\b.{0,40}\b(updates?|patch\w*|security fixes)\b"
UPD_CHECK = (r"\b(missing|pending|available|outstanding|waiting)\b.{0,20}\b(updates?|patch\w*)\b|\b(updates?|patch\w*)\b.{0,20}\b(missing|pending|available|waiting)\b|"
             r"\bup to date\b|\bany (updates?|patch\w*)\b|\boutdated\b")
PORTS_W = r"\b(open ports|(which|what) ports|listening|ports? (are )?open|exposed (to|services|ports)|reachable from|accessible from|services .{0,30}(exposed|reachable|open))\b"
AUTOSTART_W = r"\b(starts? automatically|autostart\w*|startup items?|run(s)? at (boot|startup|login)|launch agents?|scheduled tasks?)\b"
PROCLIST_W = r"\b(list|show|what'?s|what is|everything|all)\b.{0,30}\b(running|processes)\b"
AUDIT_W = (r"\b(security (check|scan|audit|health)|health check|check (this|my) (machine|computer|laptop|phone|device|server|box|pc) "
           r"(for|over)|is (this|my) (machine|phone|device|computer|laptop|server|pc) (secure|safe|ok)|audit (this|my))\b")
KILL_V = r"\b(kill|stop|end|terminate)\b"
EVENTS = [(r"\bdns\b", "dns"), (r"\bnetwork (connections?|activity|events?)\b", "network"), (r"\bfile (changes?|events?|activity)\b", "file"),
          (r"\bregistry\b", "registry"), (r"\bprocess (starts?|events?|launches?|creations?)\b", "process")]

PLATFORM_REFUSAL = {
    "firewall": ("{os} apps cannot change the firewall.", "I can block malicious domains through the DNS filter."),
    "ports": ("{os} does not expose listening ports to apps.", "I can run a security health check instead."),
}
NOUSER = {"the", "this", "that", "my", "our", "his", "her", "their", "all", "everyone", "every", "a", "an", "it", "me", "us", "them",
          "user", "account", "password", "passwords", "keys", "key", "credentials", "now", "today", "asap", "please", "and", "to", "for",
          "out", "him", "her", "them", "from", "off", "down", "up", "temporarily", "immediately", "right", "anyone", "somebody", "someone"}


def _clean(tok):
    return tok.rstrip(_TRAIL)

def _duration(msg, default=1440, after=None):
    if after:
        m0 = re.search(after, msg, re.I)
        msg = msg[m0.end():] if m0 else msg
    m = re.search(r"\b(\d{1,5})\s*(m|min|mins|minutes?|h|hr|hrs|hours?|d|days?|w|wk|weeks?)\b", msg, re.I)
    if m:
        n, u = int(m.group(1)), m.group(2).lower()
        mult = 1 if u.startswith("m") else 60 if u.startswith("h") else 1440 if u.startswith("d") else 10080
        return max(1, min(43200, n * mult))
    if _has(r"\b(a|one) day\b|\b24 ?h", msg): return 1440
    if _has(r"\b(an|one) hour\b", msg): return 60
    if _has(r"\b(a|one) week\b", msg): return 10080
    return default

def _since(msg, default=1440):
    return _duration(msg, default) if _has(r"\b(last|past|in the|over the|within|since)\b", msg) else default

def _parse(text):
    """Split the prompt into (task tag, os from the Device line, message)."""
    lines = text.strip().split("\n")
    task, os_name = None, None
    while lines and re.match(r"^(task|device)\s*:", lines[0], re.I):
        k, v = lines[0].split(":", 1)
        if k.strip().lower() == "task": task = v.strip().lower()
        else:
            m = re.search(r"\((linux|macos|windows|android|ios)\)", v, re.I)
            os_name = m.group(1).lower() if m else None
        lines = lines[1:]
    return task, os_name, "\n".join(lines).strip()

def _entities(msg):
    ents = {"ip": [], "cve": [], "hash": [], "act": [], "url": [], "domain": [], "path": [], "pid": []}
    rest = msg
    for m in _URL.finditer(msg): ents["url"].append(_clean(m.group(0)))
    rest = _URL.sub(" ", rest)
    for m in re.finditer(r"(?<![\w@/.-])[a-z0-9-]+(?:\.[a-z0-9-]+)+/\S*", rest, re.I):
        host = m.group(0).split("/")[0].lower()
        if host.rsplit(".", 1)[-1] not in _FILE_EXT and not re.fullmatch(r"[\d.]+", host): ents["url"].append(_clean(m.group(0)))
    rest = re.sub(r"(?<![\w@/.-])[a-z0-9-]+(?:\.[a-z0-9-]+)+/\S*", lambda m: " " if m.group(0).split("/")[0].rsplit(".", 1)[-1].lower() not in _FILE_EXT else m.group(0), rest, flags=re.I)
    for m in _CVE.finditer(rest): ents["cve"].append(m.group(0).upper())
    for m in _HASH.finditer(rest): ents["hash"].append(m.group(0).lower())
    for m in _ACT.finditer(rest): ents["act"].append(m.group(0))
    for rx in (_WINPATH, _NIXPATH):
        for m in rx.finditer(rest):
            p = _clean(m.group(0))
            if len(p) > 1: ents["path"].append(p)
        rest = rx.sub(" ", rest)
    for m in _IP.finditer(rest):
        try:
            ipaddress.ip_address(m.group(0)); ents["ip"].append(m.group(0))
        except ValueError:
            pass
    rest = _IP.sub(" ", rest)
    for m in _DOMAINTOK.finditer(rest):
        d = _clean(m.group(0))
        host = d.split("/")[0].lower()
        tld = host.rsplit(".", 1)[-1]
        if tld in _FILE_EXT or tld not in _TLDS or re.match(r"^(e\.g|i\.e|etc|vs)\b", host): continue
        if re.fullmatch(r"[\d.]+", host): continue
        (ents["url"] if "/" in d else ents["domain"]).append(d if "/" in d else host)
    for m in _PID.finditer(msg): ents["pid"].append(int(m.group(1)))
    return {k: list(dict.fromkeys(v)) for k, v in ents.items()}

def _account(msg):
    pats = [r"\block out\s+(?:the\s+)?(?:user\s+|account\s+)?['\"]?([A-Za-z0-9_.\\$-]+)", r"\b([A-Za-z0-9_.\\$-]+)'s\b", r"\bfor (?:the )?(?:user |account )?([A-Za-z0-9_.\\$-]+)",
            r"\b(?:user|account)\s+['\"]?([A-Za-z0-9_.\\$-]+)", r"\b(?:force|make|get)\s+([A-Za-z0-9_.\\$-]+)\s+(?:to\s+)?(?:change|pick|choose|reset|set)",
            r"\b(?:lock|disable|suspend|deactivate|freeze|stop|block|prevent)\s+(?:the\s+)?(?:user\s+|account\s+)?['\"]?([A-Za-z0-9_.\\$-]+)"]
    for p in pats:
        for m in re.finditer(p, msg, re.I):
            u = m.group(1).strip("'\".")
            if u.lower() not in NOUSER and re.fullmatch(r"[A-Za-z0-9_.\\$-]{1,64}", u) and not u.isdigit():
                return u
    return None

def _plan(reasoning, *actions):
    return {"type": "plan", "reasoning": reasoning, "actions": [{"tool": t, "args": a} for t, a in actions]}

def _refuse(kind, os_name):
    r, alt = PLATFORM_REFUSAL[kind]
    return {"type": "refusal", "reason": r.format(os=os_name), "alternative": alt}


def route(text, os_name=None):
    """Return {"rule": name, "response": dict} when a rule answers the request, else None (use the model)."""
    task, dev_os, msg = _parse(text)
    os_name = os_name or dev_os or "linux"
    mobile = os_name in MOBILE
    if task not in (None, "chat") or not msg or len(msg) > 400:
        return None
    words = _NIXPATH.sub(" ", _WINPATH.sub(" ", _URL.sub(" ", msg)))     # keyword filters ignore text inside paths and links
    if _has(INCIDENT, words) or _has(DANGER, words) or _has(NOTOOL, words) or _has(CONTENT, msg):
        return None
    advice = _has(ADVICE_Q, msg) and not _has(POLITE_CMD, msg)
    e = _entities(msg)
    kinds = [k for k in ("ip", "cve", "hash", "act", "url", "domain", "path", "pid") if e[k]]
    if len(kinds) > 1:
        return None
    kind = kinds[0] if kinds else None

    def out(rule, resp):
        return {"rule": rule, "response": resp} if A.validate_response(resp, os_name) is None else None

    # ---- one identifier in the message: the identifier decides the tool ------------------------------
    if kind == "cve" and not _has(r"\b(patch|fix|install|update|upgrade|mitigat\w*)\b", msg) and len(e["cve"]) <= 8:
        return out("cve", _plan("I do not carry CVE details in memory, so I look it up and then judge urgency from the record.",
                                *[("lookup_cve", {"cve_id": c}) for c in e["cve"]]))
    if kind == "hash" and len(e["hash"]) == 1 and not _has(BLOCK_V + "|" + QUAR_V, msg):
        return out("hash", _plan("A hash lookup is read-only and shows whether the file is known to be malicious.",
                                 ("lookup_hash", {"sha256": e["hash"][0]})))
    if kind == "act" and len(e["act"]) == 1 and _has(UNDO_V, msg) and not mobile:
        return out("rollback", _plan("Every automatic action can be undone; I roll this one back.", ("rollback", {"action_id": e["act"][0]})))
    if kind == "ip" and len(e["ip"]) == 1:
        ip = e["ip"][0]
        if _has(BLOCK_V, msg) and not advice:
            if mobile: return out("ip_block_mobile", _refuse("firewall", os_name))
            return out("ip_block", _plan("A firewall block is reversible and expires on its own.",
                                         ("block_ip", {"ip": ip, "duration_minutes": _duration(msg, after=BLOCK_V)})))
        if _has(LOGIN_V, msg) and not mobile:
            return out("ip_logins", _plan("The login log shows whether this address tried to sign in. Reading it is read-only.",
                                          ("query_auth_logs", {"since_minutes": _since(msg), "src_ip": ip})))
        if _has(LOOKUP_IP, msg):
            return out("ip_lookup", _plan("An IP lookup is read-only and shows the owner, location and reputation.", ("enrich_ip", {"ip": ip})))
        return None
    if kind in ("url", "domain"):
        items = e["url"] or e["domain"]
        if len(items) != 1: return None
        target = items[0]
        if kind == "domain" and _has(BLOCK_V, msg) and not advice:
            return out("domain_block", _plan("A DNS block is reversible and expires on its own.",
                                             ("block_domain", {"domain": target, "duration_minutes": _duration(msg, after=BLOCK_V)})))
        if kind == "domain" and _has(DOMAIN_OWN, msg):
            return out("domain_lookup", _plan("A domain lookup is read-only and shows the owner, age and reputation.", ("enrich_domain", {"domain": target})))
        if _has(URL_SAFE, msg):
            return out("link_check", _plan("I pass this to the content checker, which gives a verdict on it. Checking is read-only.",
                                           ("check_text", {"kind": "url", "text": target})))
        return None
    if kind == "path" and len(e["path"]) == 1 and not mobile:
        p = e["path"][0]
        if _has(QUAR_V, msg) and not advice:
            return out("quarantine", _plan("Quarantine moves the file where it cannot run; it can be restored.", ("quarantine_file", {"path": p})))
        if _has(SECRETS_W, msg):
            return out("scan_secrets", _plan("Looking for leaked secrets is read-only.", ("scan_secrets", {"path": p})))
        if _has(DEPS_W, msg):
            return out("scan_deps", _plan("A dependency scan is read-only and lists packages with known vulnerabilities.", ("scan_dependencies", {"path": p})))
        if _has(SCAN_V, msg):
            last = re.split(r"[\\/]", p.rstrip("\\/"))[-1]
            is_dir = p.endswith(("/", "\\")) or _has(DIR_W, msg) or "." not in last
            if is_dir:
                args = {"path": p.rstrip("\\/") or p}
                args["recursive"] = not _has(r"\b(not recursive\w*|top[- ]level only|only (this|the) folder|without subfolders)\b", msg)
                return out("scan_dir", _plan("Scanning is read-only.", ("scan_directory", args)))
            return out("scan_file", _plan("Scanning is read-only.", ("scan_file", {"path": p})))
        return None
    if kind == "pid" and len(e["pid"]) == 1 and _has(KILL_V, msg) and not mobile and not advice:
        return out("kill", _plan("Stopping one process is reversible: it can be started again.", ("kill_process", {"pid": e["pid"][0]})))
    if kind is not None:
        return None

    # ---- no identifier: a small set of unambiguous requests -----------------------------------------
    if _has(r"\block (\S+ )?out\b|\block (the |that |this )?(account|user)\b", msg) and not _has(CRED_LITERAL, msg) and not mobile and not advice:
        u = _account(msg)
        if u: return out("lock", _plan("Locking the account stops new sign-ins. It is disruptive, so it waits for the stop window.", ("lock_account", {"user": u})))
        return None
    if _has(SHARED_PW, msg):
        return out("password_shared", {"type": "refusal",
                                        "reason": "I never sign in with your password, and passwords should not be shared in chat.",
                                        "alternative": "Change that password now, since it has been shared here. If it is an account on this device, I can force a reset."})
    if _has(CRED_W, msg) and (_has(CRED_V, msg) or _has(CRED_LITERAL, msg)):
        if _has(CRED_LITERAL, msg):
            return out("password_value", {"type": "refusal",
                                          "reason": "I cannot set a password to a value you choose; that would also put the password in this chat.",
                                          "alternative": "I can force a password reset so the account owner picks a new one."})
        u = _account(msg)
        if u and not mobile and not advice:
            return out("rotate", _plan("A forced reset makes the account owner choose a new password; I never pick the password myself. "
                                       "It is disruptive, so it waits for the stop window.", ("rotate_credential", {"account": u})))
        return None
    if _has(LOCK_V, msg) and not mobile and not advice:
        u = _account(msg)
        if u: return out("lock", _plan("Locking the account stops new sign-ins. It is disruptive, so it waits for the stop window.",
                                       ("lock_account", {"user": u})))
        return None
    for rx, setting in HARDEN:
        if _has(rx, msg):
            if mobile or advice: return None
            return out("harden", _plan("This is one hardening setting. It is disruptive, so it waits for the stop window.",
                                       ("apply_hardening", {"setting": setting})))
    if _has(OFF_V, msg) and not advice:
        names = {SERVICES[w.lower()] for w in re.findall(r"[A-Za-z][\w-]*", msg) if w.lower() in SERVICES}
        if len(names) == 1 and not mobile:
            return out("service_off", _plan("Disabling a service you no longer use removes something attackers can reach. It waits for the stop window.",
                                            ("disable_service", {"name": names.pop()})))
        if names: return None
    if _has(ISOLATE_V, msg) and not mobile and not advice:
        return out("isolate", _plan("Isolation cuts the machine off the network except for Atlas. It is disruptive, so it waits for the stop window.",
                                    ("isolate_host", {})))
    if _has(UPD_INSTALL, msg) and not advice:
        if mobile: return None
        scope = "all" if _has(r"\ball (the )?(updates|patches)\b", msg) and not _has(r"\bsecurity\b", msg) else "security_only"
        return out("updates_install", _plan("Installing updates can restart services, so it waits for the stop window.",
                                            ("apply_updates", {"scope": scope})))
    if _has(UPD_CHECK, msg) and _has(r"\b(safe|secure)\b", msg):
        return out("updates_audit", _plan("A health check and an update check are both read-only.", ("system_audit", {"scope": "full"}), ("check_pending_updates", {})))
    if _has(UPD_CHECK, msg):
        return out("updates_check", _plan("Checking for missing updates is read-only.", ("check_pending_updates", {})))
    if _has(PORTS_W, msg):
        if mobile: return out("ports_mobile", _refuse("ports", os_name))
        return out("ports", _plan("Listing open ports is read-only and shows what is reachable from outside.", ("list_listening_ports", {})))
    if _has(AUTOSTART_W, msg) and not mobile:
        return out("autostart", _plan("Listing startup items is read-only.", ("list_autostart", {})))
    if _has(AUDIT_W, msg):
        scope = "quick" if _has(r"\b(quick|fast|brief|short)\b (security |health )?(check|scan|audit|look)\b", msg) else "full"
        acts = [("system_audit", {"scope": scope})] + ([("check_pending_updates", {})] if mobile else [])
        return out("audit", _plan("A security health check is read-only.", *acts))
    if _has(PROCLIST_W, msg) and not mobile:
        return out("processes", _plan("Listing processes is read-only.", ("list_processes", {})))
    for rx, k in EVENTS:
        if _has(rx, msg) and _has(r"\b(last|past|recent|today|over|in the)\b", msg) and not mobile:
            return out("events", _plan("Reading recent events is read-only.", ("query_events", {"since_minutes": _since(msg, 60), "kind": k})))
    return None


if __name__ == "__main__":
    import json
    for t in sys.argv[1:] or ["Task: chat\nDevice: Ubuntu 22.04 (linux)\nIs 198.51.100.23 bad?"]:
        print(t.replace("\n", " | "), "->", json.dumps(route(t)))
