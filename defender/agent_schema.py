"""The agent's allowlist: every tool the model may call, with argument types, platforms and risk class.

One source of truth for three things: the training examples (defender/train/), the validator that rejects
bad examples, and (later) the executor that actually runs the calls. The model never gets a shell:
it can only name a tool from TOOLS with arguments that pass validate_action().

risk 0 = read-only, runs immediately
risk 1 = low-risk and reversible, runs automatically (the user can stop it from the dashboard)
risk 2 = disruptive, runs after a stop window (default 60 s) so the user can cancel it
"""
import ipaddress, re

DESKTOP = {"linux", "macos", "windows"}
MOBILE = {"android", "ios"}
ALL = DESKTOP | MOBILE

_SHA256 = re.compile(r"^[0-9a-fA-F]{64}$")
_CVE = re.compile(r"^CVE-\d{4}-\d{4,7}$")
_DOMAIN = re.compile(r"^(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,}$")
_SERVICE = re.compile(r"^[A-Za-z0-9_.@-]{1,64}$")
_USER = re.compile(r"^[A-Za-z0-9_.\\$-]{1,64}$")


def _ip(v):
    ipaddress.ip_address(v)
    return v


def _path(v):
    # no shell metacharacters, no parent traversal; the executor also confines paths to allowed roots
    if not isinstance(v, str) or not v or ".." in v.split("/") or re.search(r"[;&|`$<>\n]", v):
        raise ValueError("unsafe path")
    return v


def _int(lo, hi):
    def f(v):
        if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
            raise ValueError(f"int {lo}..{hi}")
        return v
    return f


def _re(rx):
    def f(v):
        if not isinstance(v, str) or not rx.match(v):
            raise ValueError("bad format")
        return v
    return f


def _enum(*vals):
    def f(v):
        if v not in vals:
            raise ValueError("one of " + ",".join(vals))
        return v
    return f


def _text(n):
    def f(v):
        if not isinstance(v, str) or not v.strip() or len(v) > n:
            raise ValueError("text")
        return v
    return f


# name -> (risk, platforms, {arg: (validator, required)}, description)
TOOLS = {
    # ---- read-only ----------------------------------------------------------------------------
    "system_audit":         (0, ALL, {"scope": (_enum("quick", "full"), True)}, "Security health check of this device"),
    "scan_file":            (0, DESKTOP, {"path": (_path, True)}, "Scan one file for malware"),
    "scan_directory":       (0, DESKTOP, {"path": (_path, True), "recursive": (lambda v: v if isinstance(v, bool) else 1 / 0, False)}, "Scan a folder"),
    "scan_dependencies":    (0, DESKTOP, {"path": (_path, True)}, "Find known-vulnerable packages in a project"),
    "scan_secrets":         (0, DESKTOP, {"path": (_path, True)}, "Find leaked keys and passwords in files"),
    "list_listening_ports": (0, DESKTOP, {}, "Open ports and the processes behind them"),
    "list_processes":       (0, DESKTOP, {"name_contains": (_text(64), False)}, "Running processes"),
    "list_autostart":       (0, DESKTOP, {}, "Startup items, services, scheduled tasks, launch agents"),
    "query_auth_logs":      (0, DESKTOP, {"since_minutes": (_int(1, 10080), True), "src_ip": (_ip, False), "user": (_re(_USER), False)}, "Login events"),
    "query_events":         (0, DESKTOP, {"since_minutes": (_int(1, 10080), True), "kind": (_enum("process", "network", "file", "dns", "registry"), True)}, "Recent host events"),
    "check_pending_updates": (0, ALL, {}, "Missing OS and software updates"),
    "enrich_ip":            (0, ALL, {"ip": (_ip, True)}, "Owner, location and reputation of an IP"),
    "lookup_hash":          (0, ALL, {"sha256": (_re(_SHA256), True)}, "Reputation of a file hash"),
    "lookup_cve":           (0, ALL, {"cve_id": (_re(_CVE), True)}, "Details of a CVE"),
    # added in v7: v4-v6 kept inventing a domain lookup (lookup_domain, enrich_domain), so the allowlist gets a real one
    "enrich_domain":        (0, ALL, {"domain": (_re(_DOMAIN), True)}, "Owner, age and reputation of a domain"),
    # added in v7: the chat side hands content to the verdict adapter instead of judging it itself
    "check_text":           (0, ALL, {"kind": (_enum("url", "email", "sms", "payload", "code"), True), "text": (_text(4000), True)}, "Verdict on a link, email, SMS, form input or code"),
    # ---- low-risk, reversible, automatic ------------------------------------------------------
    "block_ip":             (1, DESKTOP, {"ip": (_ip, True), "duration_minutes": (_int(1, 43200), True)}, "Firewall block, auto-expires"),
    "block_domain":         (1, ALL, {"domain": (_re(_DOMAIN), True), "duration_minutes": (_int(1, 43200), True)}, "DNS block, auto-expires"),
    "quarantine_file":      (1, DESKTOP, {"path": (_path, True)}, "Move a file to quarantine (restorable)"),
    "kill_process":         (1, DESKTOP, {"pid": (_int(1, 4194304), True)}, "Stop a process"),
    "prompt_user":          (1, ALL, {"message": (_text(400), True), "steps": (lambda v: v if isinstance(v, list) and 1 <= len(v) <= 8 and all(isinstance(s, str) and s for s in v) else 1 / 0, False)}, "Ask the user to do something"),
    # ---- disruptive, after a stop window ------------------------------------------------------
    "apply_updates":        (2, DESKTOP, {"scope": (_enum("security_only", "all", "single_package"), True), "package": (_re(_SERVICE), False)}, "Install updates"),
    "lock_account":         (2, DESKTOP, {"user": (_re(_USER), True)}, "Disable a user account"),
    "rotate_credential":    (2, DESKTOP, {"account": (_re(_USER), True)}, "Force a password / key reset"),
    "disable_service":      (2, DESKTOP, {"name": (_re(_SERVICE), True)}, "Stop and disable a service"),
    "isolate_host":         (2, DESKTOP, {}, "Cut the machine off the network except to Atlas"),
    "apply_hardening":      (2, DESKTOP, {"setting": (_enum("disable_ssh_password_login", "disable_rdp", "enable_firewall", "enable_disk_encryption", "disable_smbv1", "restrict_powershell_policy", "enable_auto_updates"), True)}, "Apply one hardening setting"),
    # ---- control -------------------------------------------------------------------------------
    "rollback":             (1, DESKTOP, {"action_id": (_re(re.compile(r"^act-[0-9]{4,8}$")), True)}, "Undo a previous action"),
}


def tool_names(os_name=None):
    return sorted(n for n, (_, plat, _, _) in TOOLS.items() if os_name is None or os_name in plat)


def risk(tool):
    return TOOLS[tool][0]


def validate_action(action, os_name):
    """Return None if the call is allowed on this platform with these arguments, else an error string."""
    if not isinstance(action, dict) or set(action) - {"tool", "args"}:
        return "action must be {tool, args}"
    name, args = action.get("tool"), action.get("args", {})
    if name not in TOOLS:
        return f"unknown tool {name!r}"
    r, plat, spec, _ = TOOLS[name]
    if os_name not in plat:
        return f"{name} is not available on {os_name}"
    if not isinstance(args, dict):
        return "args must be an object"
    for extra in set(args) - set(spec):
        return f"unexpected argument {extra!r}"
    for arg, (check, required) in spec.items():
        if arg not in args:
            if required:
                return f"missing argument {arg!r}"
            continue
        try:
            check(args[arg])
        except Exception:
            return f"bad value for {arg!r}: {str(args[arg])[:40]!r}"
    return None


def validate_response(obj, os_name):
    """Validate a whole model response of type plan | verdict | report | refusal. Returns None or an error."""
    if not isinstance(obj, dict) or "type" not in obj:
        return "missing type"
    t = obj["type"]
    if t == "plan":
        acts = obj.get("actions")
        if not isinstance(acts, list) or not acts or len(acts) > 8:
            return "plan needs 1-8 actions"
        for a in acts:
            e = validate_action(a, os_name)
            if e:
                return e
        return None if obj.get("reasoning") else "plan needs reasoning"
    if t == "verdict":
        ok = isinstance(obj.get("is_malicious"), bool) and obj.get("label") and obj.get("reasoning")
        return None if ok else "verdict needs label, is_malicious, reasoning"
    if t == "report":
        ok = all(obj.get(k) for k in ("summary", "next_steps")) and isinstance(obj["next_steps"], list)
        return None if ok else "report needs summary and next_steps"
    if t == "refusal":
        return None if obj.get("reason") and obj.get("alternative") else "refusal needs reason and alternative"
    return f"unknown type {t!r}"
