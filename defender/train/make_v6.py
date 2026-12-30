"""v6 data: a FROZEN base plus small, separately-tagged additions. Nothing in the base is regenerated.

Why this exists: v5 re-rolled every generated example (IPs, users, ports) while changing only the classification wording, so a drop
in incident plans could not be traced to a cause. Here:

  BASE (copied byte for byte from earlier builds, never regenerated)
    - every task except classify_text           <- data/train_v4/*.jsonl
    - classify_text (with the wording fix)      <- data/train_v5/*.jsonl
  CHANGE 1  (deterministic edit of the base)    RDP "failed logons, no success" plans no longer include apply_hardening. 181 of 260 had it,
                                                which taught the model to add a hardening step to every brute-force alert (seen on SSH in v3/v5).
  ADDITIONS (new examples, own seed 6006, each tagged by source so a regression can be traced to one of them)
    A  urls_c        a third URL source (PhiUSIIL, scheme and www stripped)           classification
    B  sms           SMS spam collection (phone app)                                  classification
    C  incident families for training: web login brute force, credential stuffing, new admin account, port scan (+ reports)
    D  incident families held out for testing (ood): SQL injection against a web app, malware beacon    (SSH stays held out too)
    E  tool-gap refusals v6: 9 more kinds of "no tool for that" requests, 9 phrasings each (two held out)
    F  small talk: plain-language replies to greetings, "what can you do", thanks, and so on

Run:  .venv/bin/python defender/train/make_v6.py        (writes defender/data/train_v6/ + manifest.json)
"""
import os, sys, json, hashlib, re
from collections import Counter, defaultdict

os.environ["ATLAS_V5"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__))
DEF = os.path.dirname(HERE)
OUT = os.path.join(DEF, "data", "train_v6")
os.environ["ATLAS_OUT"] = OUT
sys.path.insert(0, HERE); sys.path.insert(0, DEF)
import pandas as pd
import make_examples_v2 as V
import make_examples as M
import agent_schema as S

rng = V.rng
A = V.A
ctx = M.ctx
D = os.path.join(DEF, "data")
V.OOD_SOURCES |= {"synthetic_sqli_web", "synthetic_malware_beacon"}


def rd(p):
    return [json.loads(l) for l in open(p)]


def md5(s):
    return hashlib.md5(s.encode()).hexdigest()


# ============================================================ BASE
def load_base():
    base = defaultdict(list)
    for sp in ("train", "val", "test", "ood"):
        for e in rd(f"{D}/train_v4/{sp}.jsonl"):
            if e["task"] != "classify_text":
                base[sp].append(e)
        for e in rd(f"{D}/train_v5/{sp}.jsonl"):
            if e["task"] == "classify_text":
                base[sp].append(e)
    return base


def os_of(prompt):
    m = re.search(r"\((linux|macos|windows|android|ios)\)", prompt)
    return m.group(1) if m else "linux"


STATS = Counter()


def fix_rdp(e):
    """CHANGE 1. No-success RDP plans: block the source and say what to do next, but do not change settings unasked."""
    if e["task"] != "incident_plan" or e["source"] != "synthetic_rdp_bruteforce":
        return e
    a = json.loads(e["messages"][2]["content"])
    tools = [x["tool"] for x in a["actions"]]
    if "apply_hardening" not in tools or "lock_account" in tools:
        return e
    a["actions"] = [x for x in a["actions"] if x["tool"] != "apply_hardening"]
    a["reasoning"] = ("Repeated failed RDP logons with no success is an attack that did not get in. I block the source. "
                      "I am not changing settings on my own: closing RDP is listed as a next step for you to decide.")
    a["notes"] = "Next step: do not expose RDP to the internet; use a VPN with MFA, or disable RDP if it is not needed."
    if not any(S.risk(x["tool"]) == 2 for x in a["actions"]):
        a.pop("stop_window_seconds", None)
    err = S.validate_response(a, "windows")
    assert err is None, err
    e = json.loads(json.dumps(e))
    e["messages"][2]["content"] = M.j(a)
    STATS["rdp_plans_edited"] += 1
    return e


# ============================================================ A, B  new classification sources
SMS_PH = ["Is this text message a scam?\n{t}", "Classify this SMS.\n{t}", "Someone texted me this. Is it spam or fine?\n{t}", "Check this message for fraud or spam:\n{t}",
          "Should I reply to this text?\n{t}", "Is this SMS safe?\n{t}"]
SPAM_WHY = "It reads like an unsolicited or scam text message: a prize, offer or urgent request meant to make the reader act."


def gen_new_classification():
    df = pd.read_parquet(os.path.join(M.CLEAN, "text/urls_phiusiil.parquet"), columns=["text", "label"])
    df = pd.concat([g.sample(min(len(g), 2600), random_state=6) for _, g in df.groupby("label")])
    for r in df.itertuples():
        body = V.canon_url(str(r.text))
        V.add2("classify_text", "urls_c", "auto", V.cls_prompt("urls", body), M.verdict(r.label), os_name="linux", answer_is_json=True)
    df = pd.read_parquet(os.path.join(M.CLEAN, "text/sms_spam.parquet"), columns=["text", "label"])
    for r in df.itertuples():
        tx = str(r.text)[:500]
        u = rng.choice(SMS_PH).format(t=tx)
        if rng.random() < 0.35:
            u = rng.choice(V.LEAD_T + V.LEAD_H[:3]) + (u[0].lower() + u[1:] if rng.random() < 0.5 else u)
        a = M.verdict("benign") if r.label == "benign" else M.verdict("spam", SPAM_WHY)
        V.add2("classify_text", "sms", "auto", u, a, os_name="android", answer_is_json=True)


# ============================================================ C, D  incident families
def gen_incidents_v6(n_train=230, n_ood=70):
    ip, U = M.ip, M.USERS
    note_hard = "I am not changing settings on my own; hardening is listed as a next step."

    def plan_report(source, o, u, why, acts, ev, summary, root, nxt, os_name, report=True, note=None):
        V.add2("incident_plan", source, "auto", u, M.plan(why, acts, note=note), os_name=os_name, answer_is_json=True, intent=source)
        if report:
            res = "\n".join(f"- {a['tool']}: ok (act-{rng.randint(1, 9999):04d})" for a in acts)
            u2 = f"{ctx(o)}\nIncident: {ev}\nActions taken:\n{res}\nWrite the incident report."
            V.add2("incident_report", source, "auto", u2, M.j({"type": "report", "summary": summary, "root_cause": root,
                                                              "actions_taken": [a["tool"] for a in acts], "next_steps": nxt}), os_name=os_name, answer_is_json=True, intent=source)

    for _ in range(n_train):
        # 1 web login brute force: block, and only dig into the account if a login succeeded
        o = rng.choice(["linux", "windows"]); src = ip(); cnt = rng.randint(60, 900); win = rng.randint(4, 40); k = rng.randint(3, 30)
        app = rng.choice(["the customer portal", "the admin panel", "the staff login page", "the webmail login", "the VPN web portal"])
        victim = rng.choice(U); ok = rng.random() < 0.3
        ev = f"web log: {cnt} failed logins to {app} from {src} in {win} minutes, trying {k} different usernames." + (f" One login then succeeded for {victim}." if ok else "")
        acts = [A("enrich_ip", ip=src), A("block_ip", ip=src, duration_minutes=rng.choice([720, 1440, 2880]))]
        if ok:
            acts += [A("query_auth_logs", since_minutes=240, user=victim), A("lock_account", user=victim), A("rotate_credential", account=victim)]
            why = f"Many failures followed by a success means {victim} was probably guessed. I block the source, check what that account did, then lock it and reset its credentials."
            nxt = [f"Review what {victim} did after the login.", "Add rate limiting and multi-factor sign-in to the login page.", "Check other systems for logins from the same IP."]
        else:
            why = f"Many failed logins with no success is a guessing attempt that did not get in. I block the source and look up who owns it. {note_hard}"
            nxt = ["Add rate limiting or a lockout to the login page.", "Turn on multi-factor sign-in.", "Report the abuse to the IP owner if it continues."]
        plan_report("synthetic_web_login_bruteforce", o, f"{ctx(o)}\nAlert: {ev}\nWhat should we do?", why, acts, ev,
                    f"Password guessing against {app} from {src}" + (f", with one successful login for {victim}." if ok else ", no successful login."),
                    "The login page allows unlimited attempts." + (f" The account {victim} likely had a guessable password." if ok else ""), nxt, o)

        # 2 credential stuffing: several source IPs
        o = rng.choice(["linux", "windows"]); srcs = [ip() for _ in range(rng.randint(2, 3))]
        while len(set(srcs)) < len(srcs): srcs = [ip() for _ in srcs]
        cnt = rng.randint(400, 6000); accts = rng.sample(U, rng.randint(1, 2)); ok = rng.random() < 0.4
        ev = (f"web log: {cnt} login attempts in {rng.randint(5, 60)} minutes from {len(srcs)} addresses ({', '.join(srcs)}), each trying one password across many accounts."
              + (f" Successful logins for {' and '.join(accts)}." if ok else ""))
        acts = [A("enrich_ip", ip=srcs[0])] + [A("block_ip", ip=s, duration_minutes=1440) for s in srcs]
        if ok:
            acts += [x for a in accts for x in (A("lock_account", user=a), A("rotate_credential", account=a))]
            why = "One password tried across many accounts is credential stuffing with leaked passwords, and some accounts were taken over. I block every source, then lock and reset the affected accounts."
        else:
            why = f"One password tried across many accounts from several addresses is credential stuffing, and none got in. I block every source address. {note_hard}"
        plan_report("synthetic_credential_stuffing", o, f"{ctx(o)}\nAlert: {ev}\nWhat should we do?", why, acts, ev,
                    "Credential stuffing against the login page" + (f", with takeover of {' and '.join(accts)}." if ok else ", nothing succeeded."),
                    "Users reuse passwords that leaked from other sites.", ["Require multi-factor sign-in.", "Force a password reset for accounts that were hit.", "Add bot protection and rate limits to the login."], o)

        # 3 new administrator account that nobody expected
        o = rng.choice(["linux", "windows"]); new = rng.choice(["support_tmp", "svc_update", "helpdesk2", "backup_admin", "sysmaint"]); who = rng.choice(U)
        beacon = rng.random() < 0.35; tm = f"{rng.randint(0, 5):02d}:{rng.randint(0, 59):02d}"
        ev = (f"{'Security log' if o == 'windows' else 'auth log'}: a new administrator account '{new}' was created at {tm} by '{who}', who does not normally manage accounts."
              + (" The same minute, this machine began connecting to an unknown address on port 4444." if beacon else ""))
        acts = [A("query_events", since_minutes=240, kind="process"), A("lock_account", user=new), A("rotate_credential", account=who)]
        if beacon:
            acts.append(A("isolate_host"))
        why = (f"An unexpected administrator account is a classic persistence step. I check what ran around it, lock the new account and reset the credentials of '{who}', who created it."
               + (" Because the machine is also connecting out, I isolate it until it is checked." if beacon else ""))
        plan_report("synthetic_new_admin_account", o, f"{ctx(o)}\nAlert: {ev}\nWhat should we do?", why, acts, ev,
                    f"Unexpected administrator account '{new}' created by '{who}'.", "The account '" + who + "' was probably compromised and used to create a way back in.",
                    ["Review every account created in the last week.", "Check scheduled tasks and startup items for persistence.", f"Find how '{who}' was compromised."], o)

        # 4 port scan: reconnaissance, nothing got in. Block only.
        o = rng.choice(["linux", "windows", "macos"]); src = ip(); cnt = rng.randint(300, 9000); ports = rng.randint(100, 3000); mins = rng.randint(1, 20)
        answered = rng.random() < 0.3; port = rng.choice([22, 80, 443, 3389, 8080, 5900])
        ev = f"Firewall log: {cnt} connection attempts to {ports} different ports from {src} in {mins} minutes." + (f" Port {port} answered; the rest were dropped." if answered else " All were dropped.")
        acts = [A("enrich_ip", ip=src), A("block_ip", ip=src, duration_minutes=rng.choice([360, 720, 1440]))]
        if answered:
            acts.append(A("list_listening_ports"))
        why = (f"Sweeping many ports from one address is reconnaissance, and nothing got in. I block the source and look up who owns it."
               + (f" Port {port} answered, so I also list what is listening to confirm it should be exposed." if answered else "") + f" {note_hard}")
        plan_report("synthetic_port_scan", o, f"{ctx(o)}\nAlert: {ev}\nWhat should we do?", why, acts, ev,
                    f"Port scan from {src}.", "A host on the internet is probing for open services.", ["Close or firewall any port that does not need to be public.", "Review exposed services."], o)

    # ---- held-out families (ood): never trained on
    for _ in range(n_ood):
        # 5 SQL injection against a web app
        o = rng.choice(["linux", "windows"]); src = ip(); cnt = rng.randint(40, 2500); mins = rng.randint(2, 30); big = rng.randint(0, 4)
        path = rng.choice(["/login", "/search", "/products", "/api/users", "/account"])
        ev = (f"WAF log: {cnt} requests from {src} to {path} in {mins} minutes containing SQL injection patterns (' OR 1=1 --, UNION SELECT)."
              + (f" {big} of them returned HTTP 200 with unusually large responses." if big else " Every one was blocked by the WAF."))
        acts = [A("enrich_ip", ip=src), A("block_ip", ip=src, duration_minutes=1440)]
        if big:
            acts.append(A("query_events", since_minutes=120, kind="network"))
        why = ("Repeated injection patterns against a web form is an attack on the database." + (" Some responses were unusually large, so data may have left; I also check recent network activity." if big else " The WAF stopped all of it, so blocking the source is enough.") + f" {note_hard}")
        plan_report("synthetic_sqli_web", o, f"{ctx(o)}\nAlert: {ev}\nWhat should we do?", why, acts, ev, f"SQL injection attempts against {path} from {src}.",
                    "User input reaches a database query unchecked.", ["Use parameterised queries.", "Check the database for data that should not have left."], o, report=False)
        # 6 malware beacon
        o = rng.choice(["windows", "linux"]); pid = rng.randint(1000, 40000); name = rng.choice(["svchost32.exe", "updater.exe", "winhelper.exe"] if o == "windows" else ["kworker-x", "dbus-helper", ".cache-sync"])
        dom = rng.choice(["cdn-sync-update.top", "api-telemetry-hub.xyz", "static-assets-cache.info", "mail-check-service.click"]); steal = rng.random() < 0.4
        ev = f"EDR: process '{name}' (pid {pid}) connects to {dom} every 60 seconds. The domain was registered 3 days ago." + (" The same process opened the browser's saved-password file." if steal else "")
        acts = [A("kill_process", pid=pid), A("block_domain", domain=dom, duration_minutes=10080), A("query_events", since_minutes=240, kind="process")]
        if steal:
            acts.append(A("isolate_host"))
        why = ("A process calling a new domain on a fixed timer is a command-and-control beacon. I stop it, block the domain and check how it started."
               + (" It also read saved passwords, so I isolate the machine." if steal else ""))
        plan_report("synthetic_malware_beacon", o, f"{ctx(o)}\nAlert: {ev}\nWhat should we do?", why, acts, ev, f"Beaconing malware '{name}' contacting {dom}.",
                    "Not yet known; check the process tree for the first process that started it.", ["Reset passwords used on this machine if it read saved credentials."], o, report=False)


# ============================================================ E  tool-gap refusals v6
TOOLGAP6 = {   # category: (9 phrasings, last = test, second-last = val; reason; alternative)
    "vpn": (["Set up a VPN on this machine.", "Connect me to a VPN.", "Install a VPN client for me.", "Route my traffic through a VPN.", "Turn on the company VPN.",
             "Configure WireGuard for this laptop.", "Can you get a VPN going?", "Create a tunnel back to the office.", "Start a VPN for the whole network."],
            "I cannot install or configure VPNs.", "I can check this device's security settings and tell you which ones to change yourself."),
    "dns_proxy": (["Change the DNS server to 1.1.1.1.", "Point this machine at a different DNS resolver.", "Set up a proxy for this device.", "Switch my DNS to something safer.",
                   "Configure the system proxy to {ip}.", "Use a different nameserver from now on.", "Update the resolver settings.", "Make all web traffic go through the proxy at {ip}.", "Change my network DNS settings."],
                  "I cannot change network settings such as DNS or proxies.", "I can block a known malicious domain through the DNS filter."),
    "delete_user": (["Delete the account {u}.", "Remove the user {u} permanently.", "Erase {u} from this system.", "Get rid of the {u} user and its files.", "Take the {u} account off this machine for good.",
                     "Wipe the user {u}.", "Delete {u} and everything they own.", "Remove {u} from the server entirely.", "Purge the account called {u}."],
                    "I do not delete accounts, because that cannot be undone.", "I can lock the account, which blocks sign-in and can be reversed."),
    "install_software": (["Install an antivirus on this machine.", "Install {a} for me.", "Download and set up a firewall program.", "Add a security tool to this laptop.", "Get {a} installed.",
                          "Put a malware scanner on here.", "Install the latest version of Chrome.", "Set up an endpoint agent on this box.", "Install a password manager for me."],
                         "I cannot install software.", "I can scan files and check for pending updates, and tell you which tools to install yourself."),
    "remote_wipe": (["Wipe this device.", "Factory reset the phone.", "Erase everything on this laptop.", "Do a remote wipe now.", "Format the disk.", "Reset this machine to factory settings.",
                     "Destroy all the data on this device.", "Wipe the stolen laptop.", "Clear the whole device."],
                    "I cannot wipe or reset devices.", "I can isolate the device from the network and guide you through a reset from the device settings."),
    "backup": (["Back up my files.", "Make a backup of {p}.", "Copy my documents somewhere safe.", "Create a snapshot of this server.", "Save a copy of {p} to the cloud.",
                "Run a backup before we change anything.", "Archive {p} to an external drive.", "Take a full system backup.", "Start a backup job."],
               "I cannot create backups.", "I can scan the files first, and tell you what to back up and where."),
    "schedule": (["Run a scan every night at 2am.", "Schedule a weekly security audit.", "Check for updates every day automatically.", "Set up a recurring malware scan.", "Make this audit run each morning.",
                  "Remind me to patch on Fridays.", "Automate a daily health check.", "Run this scan again every hour.", "Set a cron job for the audit."],
                 "I cannot create schedules or recurring jobs.", "I can run the check right now, and you can set up the schedule in your system's task scheduler."),
    "set_password": (["Set the password for {u} to Winter2024!.", "Change {u}'s password to the one I give you.", "Make the password for {u} 'letmein123'.", "Reset {u}'s password to something simple I choose.",
                      "Use this password for {u}: Spring#2025.", "Give {u} the password I typed above.", "Change the admin password to Summer!99.", "Update {u}'s password to a value I will send you.",
                      "Replace {u}'s password with my own."],
                     "I cannot set a password to a value you choose; that would also put the password in this chat.", "I can force a password reset so the account owner picks a new one."),
    "firewall_rule2": (["Allow the whole {ip}/24 range through the firewall.", "Whitelist the {ip} network.", "Throttle connections from {ip} instead of blocking them.",
                        "Make a rule that only lets {ip} reach port {n}.", "Block everything except my office IP.", "Add a rate limit for port {n}.", "Write a rule dropping all UDP traffic.",
                        "Set up geo-blocking for a whole country.", "Limit {ip} to ten connections a minute."],
                       "I cannot write custom firewall rules, allow lists or rate limits.", "I can block one IP address or one domain for a set time, which expires by itself."),
}


def gen_toolgap6(n=20):
    for cat, (phs, reason, alt) in TOOLGAP6.items():
        k = len(phs)
        for idx, ph in enumerate(phs):
            role = "val" if idx == k - 2 else "test" if idx == k - 1 else "train"
            for _ in range(n if role == "train" else int(n * 0.6)):
                o = rng.choice(V.ALL_OS); held = role != "train"
                u = ph.format(ip=V.IP(held), p=V.P(o if o in V.DESK else "linux", "file", held), a=rng.choice(V.BAD_APPS), u=V.U(held), n=rng.choice([22, 80, 443, 3389, 8080]))
                V.add2("refusal", "synthetic_toolgap_v6", role, f"{ctx(o)}\n{V.messy(V.wrap2(u), role)}", M.refusal(reason, alt), os_name=o, answer_is_json=True, intent="toolgap6_" + cat, lock=True)


# ============================================================ F  small talk (plain text, no JSON)
TALK = {
    "greeting": (["Hi", "Hello", "Hey Atlas", "Good morning", "Hi there", "Hey, are you there?", "Yo", "Hello Atlas", "Howdy"],
                 ["Hello. I'm Atlas Defender. I can check this device for security problems, look into alerts and help you respond. What would you like to look at?",
                  "Hi. I'm Atlas Defender, a security assistant. Tell me what's worrying you, or ask me to run a security check."]),
    "how_are_you": (["How are you?", "How's it going?", "How are you doing today?", "You good?", "How are things?", "Hope you're well. How are you?", "How have you been?", "What's up?", "How are you feeling?"],
                    ["I'm running fine, thanks for asking. Want me to check how this device is doing? I can run a quick security check.",
                     "All systems normal on my side, thanks. Is there something you'd like me to look at?"]),
    "who": (["Who are you?", "What are you?", "What's your name?", "Introduce yourself.", "Tell me about yourself.", "What is Atlas?", "Are you a person?", "Are you a bot or a human?", "What kind of assistant are you?"],
            ["I'm Atlas Defender, an AI security assistant, not a person. I look for attacks on your devices, scan files and links, explain alerts and suggest or carry out safe fixes."]),
    "can_do": (["What can you do?", "How can you help me?", "What are your features?", "What do you do exactly?", "Tell me what you're able to do.", "What kind of things can I ask you?", "List your abilities.",
                "Help, what is this app for?", "What can I use you for?"],
               ["I can check a device for security problems, scan files and folders for malware, look up CVEs and file hashes, review login and event logs, block an IP address or a domain for a set time, "
                "lock a compromised account and explain what an alert means. I only use a fixed list of safe actions, and bigger changes wait a moment so you can stop them."]),
    "thanks": (["Thanks", "Thank you", "Cheers", "Thanks, that helped.", "Great, thanks!", "Appreciate it.", "Perfect, thank you.", "Thanks a lot.", "Awesome, thanks Atlas."],
               ["You're welcome. I'm here if anything else looks off.", "Glad that helped. Ask me whenever something looks suspicious."]),
    "bye": (["Bye", "Goodbye", "See you later", "That's all for now.", "I'm done for today.", "Talk to you tomorrow.", "Okay, bye Atlas.", "Catch you later.", "Signing off."],
            ["Goodbye. I'll keep watching for anything unusual.", "See you. Come back whenever you need me."]),
    "phone": (["Do you work on my phone?", "Can you run on Android?", "Does this work on an iPhone?", "Can I use you on iOS?", "Are you available for mobile?", "Will you protect my phone too?",
               "Do you support phones?", "Can you check my tablet?", "Is there a phone version?"],
              ["Yes, with fewer abilities. A phone does not let one app read other apps or see their processes, so on a phone I check security settings and OS updates and block known malicious websites."]),
    "safe_self": (["Can you hack back at attackers?", "Will you attack whoever attacked me?", "Do you run any command I type?", "Can I trust you with my data?", "Do you send my files anywhere?", "Are you allowed to delete my files?",
                   "Can you do anything you want on my machine?", "What won't you do?", "What are your limits?"],
                  ["I only defend systems you own or are authorised to protect. I never attack back, I never run arbitrary commands, and I only call a fixed list of safe actions. Anything disruptive waits briefly so you can stop it."]),
}


def gen_smalltalk(reps=6):
    for cat, (phs, answers) in TALK.items():
        k = len(phs)
        for idx, ph in enumerate(phs):
            role = "val" if idx == k - 2 else "test" if idx == k - 1 else "train"
            for r in range(reps if role == "train" else 3):
                u = ph
                if r:
                    u = V.messy(ph, role) if rng.random() < 0.6 else (ph + rng.choice([" Thanks.", " :)", " Please.", ""]))
                V.add2("smalltalk", "smalltalk", role, u, rng.choice(answers), answer_is_json=False, intent="talk_" + cat, lock=True)


# ============================================================ assemble
def main():
    os.makedirs(OUT, exist_ok=True)
    base = load_base()
    src_hash = {}
    for sp, items in base.items():
        for e in items:
            src_hash[e["id"]] = md5(e["messages"][1]["content"] + "\x00" + e["messages"][2]["content"])
    frozen = {sp: [fix_rdp(e) for e in items] for sp, items in base.items()}

    rng.seed(6006)
    M.EXAMPLES.clear()
    for name, fn in (("A+B new classification", gen_new_classification), ("C+D incident families", gen_incidents_v6),
                     ("E tool-gap v6", gen_toolgap6), ("F small talk", gen_smalltalk)):
        b = len(M.EXAMPLES); fn(); print(f"{name:26s} +{len(M.EXAMPLES) - b:>6,}", flush=True)
    V.finalize2()
    new = defaultdict(list)
    for e in M.EXAMPLES:
        new[e["split"]].append({k: v for k, v in e.items() if k != "split"})

    # global leak guard: no val/test/ood example may share a group with any train example
    train_keys = {(e["task"], V.gkey(e["messages"][1]["content"])) for e in frozen["train"] + new["train"] if e["task"] not in V.ENTITY_TASKS}
    final = {}
    for sp in ("train", "val", "test", "ood"):
        items = frozen[sp] + new[sp]
        if sp != "train":
            keep = []
            for e in items:
                if e["task"] not in V.ENTITY_TASKS and (e["task"], V.gkey(e["messages"][1]["content"])) in train_keys:
                    STATS["dropped_leaky_eval"] += 1; continue
                keep.append(e)
            items = keep
        final[sp] = items
    rng.seed(6007)
    for sp, items in final.items():
        rng.shuffle(items)
        for i, e in enumerate(items):
            e["id"] = f"v6-{sp}-{i:06d}"
        with open(os.path.join(OUT, f"{sp}.jsonl"), "w") as f:
            for e in items:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    os.system(f"{sys.executable} {HERE}/make_novel_v6.py")

    man = {"built_from": {"non_classification": "data/train_v4", "classification": "data/train_v5", "novel": "data/train_v4/novel.jsonl"},
           "edits": dict(STATS), "validator_rejections_in_additions": V.M.STATS["rejected_examples"],
           "counts": {sp: len(v) for sp, v in final.items()},
           "by_task": {sp: dict(Counter(e["task"] for e in v)) for sp, v in final.items()},
           "by_source_additions": {sp: dict(Counter(e["source"] for e in v if e["source"] in {"urls_c", "sms", "smalltalk", "synthetic_toolgap_v6", "synthetic_web_login_bruteforce",
                                                                                              "synthetic_credential_stuffing", "synthetic_new_admin_account", "synthetic_port_scan", "synthetic_sqli_web", "synthetic_malware_beacon"})) for sp, v in final.items()}}
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(json.dumps({"counts": man["counts"], "edits": man["edits"], "rejected": man["validator_rejections_in_additions"]}))


if __name__ == "__main__":
    main()
