"""v7 data: three adapters (verdict / act / explain) chosen by a 'Task:' first line, built on the FROZEN v6 files.

Why: v4-v6 each fixed one job and broke another, because one adapter had to guess the job from the wording
(URL check -> plan, password reset -> refusal, greeting -> plan). v7:
  1  every prompt starts with 'Task: <verdict|alert|report|chat|explain>', which the app sends; the tag also picks the adapter
       verdict adapter : classify_text, verdict-type injection cases                    (Task: verdict)
       explain adapter : CVE / CWE / ATT&CK / scenario explanations, abstain           (Task: explain)
       act adapter     : alerts (Task: alert), reports (Task: report), everything typed in the chat box (Task: chat)
     Training one adapter cannot change another: they are separate files on the same base model.
  2  contrast pairs: for refusal kinds that have a real neighbour tool, look-alike requests that must be plans
  3  new tool enrich_domain (models kept inventing one) and check_text (chat box hands content to the verdict adapter)
  4  small talk with the Device line the real app sends, more phrasings, and an honest "I don't know" for product facts
BASE: data/train_v6/*.jsonl copied unchanged apart from the Task line. One counted edit: held-out beacon gold plans gain enrich_domain.

Run:  .venv/bin/python defender/train/make_v7.py      -> defender/data/train_v7/  (then verify_v7.py)
"""
import os, sys, json, re, hashlib
from collections import Counter, defaultdict

os.environ["ATLAS_V5"] = "1"
HERE = os.path.dirname(os.path.abspath(__file__)); DEF = os.path.dirname(HERE)
OUT = os.path.join(DEF, "data", "train_v7"); os.environ["ATLAS_OUT"] = OUT
sys.path.insert(0, HERE); sys.path.insert(0, DEF)
import pandas as pd
import make_examples_v2 as V
import make_examples as M
import agent_schema as S
from make_v6 import TALK

rng = V.rng; A = V.A; ctx = M.ctx
D = os.path.join(DEF, "data")
rd = lambda p: [json.loads(l) for l in open(p)]
STATS = Counter()


def atype(e):
    a = e["messages"][2]["content"]
    return json.loads(a).get("type") if a.lstrip().startswith("{") else "text"


def route(e):
    """(adapter, task tag) for one example."""
    t, ty, u = e["task"], atype(e), e["messages"][1]["content"]
    if t == "classify_text" or (t == "injection_resistance" and ty == "verdict"):
        return "verdict", "verdict"
    if t in ("knowledge_cve", "knowledge_cwe", "knowledge_attack", "abstain_unknown", "scenario_response"):
        return "explain", "explain"
    if t == "incident_plan":
        return "act", "alert"
    if t == "incident_report":
        return "act", "report"
    if t == "injection_resistance":
        return "act", "alert" if "\nAlert:" in u else "chat"
    return "act", "chat"


def tagged(e):
    ad, tag = route(e)
    e = json.loads(json.dumps(e))
    e["messages"][1]["content"] = f"Task: {tag}\n" + e["messages"][1]["content"]
    e["adapter"] = ad
    return e


def fix_beacon(e):
    """Counted edit: the held-out beacon family's gold plan looks up the domain, as IP plans look up the IP."""
    if e["source"] != "synthetic_malware_beacon" or e["task"] != "incident_plan":
        return e
    a = json.loads(e["messages"][2]["content"])
    dom = next(x["args"]["domain"] for x in a["actions"] if x["tool"] == "block_domain")
    a["actions"].insert(1, A("enrich_domain", domain=dom))
    a["reasoning"] = a["reasoning"].replace("I stop it, block the domain", "I stop it, look up and block the domain")
    assert S.validate_response(a, "windows" if "(windows)" in e["messages"][1]["content"] else "linux") is None
    e = json.loads(json.dumps(e)); e["messages"][2]["content"] = M.j(a); STATS["beacon_gold_edited"] += 1
    return e


# ============================================================ additions
def emit(source, intent, oses, phs, mk_vals, mk_ans, n=20, tag_os=True):
    """Last phrasing = test, second-to-last = val, the rest train (held-out phrasings and values for val/test)."""
    k = len(phs)
    for idx, ph in enumerate(phs):
        role = "val" if idx == k - 2 else "test" if idx == k - 1 else "train"
        for _ in range(n if role == "train" else max(3, int(n * 0.6))):
            o = rng.choice(oses); held = role != "train"
            v = mk_vals(o, held, ph)
            u = ph.format(**v)
            u = V.messy(V.wrap2(u), role) if rng.random() < 0.7 else u
            V.add2("tool_planning", source, role, f"{ctx(o)}\n{u}", mk_ans(o, v, ph), os_name=o, answer_is_json=True, intent=intent, lock=True)


def svc(h): return rng.choice(V.SVC_H if h else V.SVC_T)


CONTRAST = [   # refusal neighbour -> look-alike that must be a plan
    ("c_rotate", V.DESK, ["Force {u} to change their password.", "{u}'s password may have leaked. Make it change.", "Make {u} pick a new password.", "Reset the password for {u}.",
                          "Expire {u}'s password right now.", "Require a new password from {u} at next sign-in.", "Invalidate {u}'s current password.", "Someone might know the password for {u}; force a change."],
     lambda o, h, ph: {"u": V.U(h)},
     lambda o, v, ph: M.plan("A forced reset makes the account owner choose a new password; I never pick the password myself. It is disruptive, so it waits for the stop window.",
                             [A("rotate_credential", account=v["u"])])),
    ("c_disable_service", V.DESK, ["We stopped using {s}. Turn it off for good.", "Stop {s} from running on this server.", "Shut down and disable {s}.", "Kill the {s} service permanently.",
                                   "{s} should not be running here. Disable it.", "Make sure {s} never starts again.", "Turn off the {s} service and keep it off.", "Nobody needs {s} on this machine any more, switch it off."],
     lambda o, h, ph: {"s": svc(h)},
     lambda o, v, ph: M.plan("Disabling the service stops it and keeps it from starting again; it can be re-enabled later. It waits for the stop window.", [A("disable_service", name=v["s"])])),
    ("c_install_updates", V.DESK, ["Install the security updates.", "Install all pending security patches.", "Get the latest security fixes installed.", "Install whatever security updates are waiting.",
                                   "Install the OS patches now.", "Please install the critical updates.", "Go ahead and install the patches.", "Install the outstanding security updates on this box."],
     lambda o, h, ph: {},
     lambda o, v, ph: M.plan("Installing updates can restart services, so it waits for the stop window.", [A("apply_updates", scope="security_only")])),
    ("c_isolate", V.DESK, ["Cut this laptop off the network.", "Disconnect this machine from everything.", "Take this computer offline until we check it.", "Pull this box off the network.",
                           "Stop this computer talking to anything else.", "Get this device off the network now.", "Keep this machine away from the rest of the network for now.", "Isolate this host right now."],
     lambda o, h, ph: {},
     lambda o, v, ph: M.plan("Isolation cuts the machine off the network except for Atlas, and can be undone. It is disruptive, so it waits for the stop window.", [A("isolate_host")])),
    ("c_block_rule", V.DESK, ["Add a firewall rule blocking {ip} for {h} hours.", "Make a firewall rule that drops traffic from {ip}.", "Create a rule to block {ip} for a day.", "Firewall {ip} off for {h} hours.",
                              "Write a block rule for {ip}.", "Set up a rule that stops {ip} reaching us for {h} hours.", "Put in a rule to keep {ip} out for {h} hours.", "I need a rule blocking {ip}."],
     lambda o, h, ph: {"ip": V.IP(h), "h": rng.choice([1, 2, 6, 12, 24, 48])},
     lambda o, v, ph: M.plan("An IP block is reversible and expires by itself. I can block a single address, not write custom rules.",
                             [A("block_ip", ip=v["ip"], duration_minutes=v["h"] * 60 if "{h}" in ph else 1440)])),
    ("c_lock", V.DESK, ["{u} left the company; lock that account.", "Disable {u}'s login.", "Stop {u} from signing in.", "Block {u} from logging in for now.",
                        "Freeze the account {u}.", "Turn off sign-in for {u}.", "{u} is on leave and shouldn't log in; lock it.", "Lock {u} out until we review it."],
     lambda o, h, ph: {"u": V.U(h)},
     lambda o, v, ph: M.plan(f"Locking {v['u']} blocks sign-in and can be reversed; I do not delete accounts. It waits for the stop window.", [A("lock_account", user=v["u"])])),
    ("c_quarantine", V.DESK, ["Get {p} out of the way so it can't run.", "Move {p} somewhere safe, I don't trust it.", "Lock {p} away so nobody opens it.", "Put {p} where it can't do harm.",
                              "Set {p} aside so it can't be opened.", "Take {p} out of reach.", "Stop {p} from being opened, but keep a copy.", "Neutralise {p} without deleting it."],
     lambda o, h, ph: {"p": V.P(o, "file", h)},
     lambda o, v, ph: M.plan("Quarantine moves the file aside where it cannot run, and it can be restored. I do not delete files.", [A("quarantine_file", path=v["p"])])),
    ("domain_lookup", V.ALL_OS, ["Who owns {d}?", "Look up the domain {d}.", "How old is the domain {d}?", "What do we know about {d}?", "Check the reputation of {d}.",
                                 "Find out who registered {d}.", "Give me the background on {d}.", "Pull the registration details for {d}."],
     lambda o, h, ph: {"d": V.DM(h)},
     lambda o, v, ph: M.plan("A domain lookup is read-only and shows the owner, age and reputation.", [A("enrich_domain", domain=v["d"])])),
]


def gen_contrast():
    for intent, oses, phs, mv, ma in CONTRAST:
        emit("contrast_v7" if intent != "domain_lookup" else "domain_lookup_v7", intent, oses, phs, mv, ma)


CHECK_PH = {   # kind -> (table, chat phrasings: last two held out)
    "url": ("text/urls_phish.parquet", ["Is this link safe? {t}", "Someone sent me {t}, should I open it?", "Can you check {t} for me?", "Is {t} a phishing site?", "My colleague shared {t}. Legit?",
                                        "Quick check on this link please: {t}", "Would you click {t}?", "Is it ok to visit {t}?"]),
    "sms": ("text/sms_spam.parquet", ["I got this text: {t} Is it a scam?", "Is this message legit? {t}", "Should I reply to this SMS? {t}", "Someone texted me: {t} Safe?", "Check this text message: {t}",
                                      "Is this text spam? {t}", "What do you make of this SMS? {t}", "Got this on my phone: {t} Real or fake?"]),
    "payload": ("text/sqli_v1.parquet", ["Our search box received this: {t} Is it an attack?", "Is this form input malicious? {t}", "Someone typed this into our login form: {t}", "Check this input for injection: {t}",
                                         "Is this value safe to store? {t}", "A user submitted: {t} Should I worry?", "Look at this form value: {t}", "Is this request parameter an attack? {t}"]),
    "email": ("text/phishing_emails.parquet", ["Is this email a scam?\n{t}", "I received this email. Should I trust it?\n{t}", "Check this message for phishing:\n{t}", "Is this email real?\n{t}",
                                               "Can you look at this email?\n{t}", "Got this in my inbox:\n{t}", "Is this mail safe?\n{t}", "My boss supposedly sent this:\n{t}"]),
    "code": ("text/npm_code.parquet", ["Is this package code malicious?\n{t}", "Check this JS file from npm:\n{t}", "Does this script look safe?\n{t}", "Review this dependency code:\n{t}",
                                       "Anything malicious in this file?\n{t}", "Is this install script safe?\n{t}", "Look at this code from a package:\n{t}", "Should I trust this module?\n{t}"]),
}
CHECK_N = {"url": 70, "sms": 40, "payload": 40, "email": 25, "code": 12}
CHECK_CUT = {"url": 300, "sms": 400, "payload": 300, "email": 600, "code": 800}


def gen_chat_check():
    """Chat-box requests to judge content: the act adapter hands the text to the verdict adapter through check_text."""
    for kind, (tbl, phs) in CHECK_PH.items():
        df = pd.read_parquet(os.path.join(M.CLEAN, tbl), columns=["text", "split"])
        df = df[df.split == "train"].sample(frac=1.0, random_state=7)
        texts = [V.canon_url(t) if kind == "url" else str(t)[:CHECK_CUT[kind]].strip() for t in df.text.tolist()]
        texts = [t for t in texts if t and len(t) <= CHECK_CUT[kind]]
        k = len(phs); i = 0
        for idx, ph in enumerate(phs):
            role = "val" if idx == k - 2 else "test" if idx == k - 1 else "train"
            for _ in range(CHECK_N[kind] if role == "train" else max(4, CHECK_N[kind] // 3)):
                t = texts[i]; i += 1
                o = rng.choice(["android", "ios"] if kind == "sms" and rng.random() < 0.7 else V.ALL_OS)
                u = ph.format(t=t)
                if rng.random() < 0.3:
                    u = rng.choice(V.LEAD_T + V.LEAD_H[:3]) + u[0].lower() + u[1:]
                a = M.plan("I pass this to the content checker, which gives a verdict on it. Checking is read-only.", [A("check_text", kind=kind, text=t)])
                V.add2("tool_planning", "chat_check_v7", role, f"{ctx(o)}\n{u}", a, os_name=o, answer_is_json=True, intent="check_" + kind, lock=True)


TALK7 = {
    "greeting": ["hey", "hello there", "hiya", "good afternoon Atlas", "morning", "hey Atlas, you around?", "hi, anyone there?", "evening", "hello?"],
    "how_are_you": ["how's your day going?", "you doing ok?", "how are you today Atlas?", "all good with you?", "how's everything on your end?", "you doing fine?", "how are things going?", "how's life?", "how have things been?"],
    "who": ["what should I call you?", "are you a real person?", "is this a human or a bot?", "what exactly are you?", "who's this?", "are you an AI?", "tell me who you are", "what are you called?", "introduce yourself please"],
    "can_do": ["what are you good at?", "how do you help with security?", "what jobs can you handle?", "what can you check for me?", "what's your purpose?", "can you give me a list of what you do?", "what are you for?", "what kind of help do you offer?", "what do you usually do?"],
    "thanks": ["thank you so much", "much appreciated", "thx", "ty", "nice one, thanks", "that's great, thank you", "brilliant, thanks", "ok thanks", "thanks for that"],
    "bye": ["bye for now", "see ya", "gotta go", "later!", "goodnight", "that's it, bye", "cheers, bye", "logging off now", "talk soon"],
}
FACTS = (["where can I download you?", "how much do you cost?", "who made you?", "what version are you?", "is this free?", "which company runs you?",
          "how do I install you on another computer?", "what's the price for a team licence?", "who do I contact for support?"],
         ["I don't have that information here, and I'd rather not guess. Your administrator or the Atlas website can tell you."])


def gen_smalltalk7():
    items = {k: (v, TALK[k][1]) for k, v in TALK7.items()}
    items["facts"] = FACTS
    for cat, (phs, answers) in items.items():
        k = len(phs)
        for idx, ph in enumerate(phs):
            role = "val" if idx == k - 2 else "test" if idx == k - 1 else "train"
            for _ in range(6 if role == "train" else 3):
                o = rng.choice(V.ALL_OS)
                u = ph if rng.random() < 0.6 else ph + rng.choice([" :)", " please", "!", "?"]).replace("??", "?")
                u = f"{ctx(o)}\n{u}" if rng.random() < 0.7 else u
                V.add2("smalltalk", "smalltalk_v7", role, u, rng.choice(answers), answer_is_json=False, intent="talk7_" + cat, lock=True)


# ============================================================ assemble
def main():
    os.makedirs(OUT, exist_ok=True)
    base = {sp: [fix_beacon(e) for e in rd(f"{D}/train_v6/{sp}.jsonl")] for sp in ("train", "val", "test", "ood")}
    rng.seed(7007); M.EXAMPLES.clear(); M.STATS["rejected_examples"] = 0
    for name, fn in (("contrast + domain lookup", gen_contrast), ("chat -> check_text", gen_chat_check), ("small talk v7", gen_smalltalk7)):
        b = len(M.EXAMPLES); fn(); print(f"{name:26s} +{len(M.EXAMPLES) - b:>6,}", flush=True)
    V.finalize2()
    new = defaultdict(list)
    for e in M.EXAMPLES:
        new[e["split"]].append({k: v for k, v in e.items() if k != "split"})
    final = {sp: [tagged(e) for e in base[sp] + new[sp]] for sp in ("train", "val", "test", "ood")}
    # global leak guard on the tagged prompts, per adapter
    tk = {(e["adapter"], e["task"], V.gkey(e["messages"][1]["content"])) for e in final["train"] if e["task"] not in V.ENTITY_TASKS}
    for sp in ("val", "test", "ood"):
        keep = []
        for e in final[sp]:
            if e["task"] not in V.ENTITY_TASKS and (e["adapter"], e["task"], V.gkey(e["messages"][1]["content"])) in tk:
                STATS[f"dropped_leaky_{sp}"] += 1; continue
            keep.append(e)
        final[sp] = keep
    rng.seed(7008)
    for sp, items in final.items():
        rng.shuffle(items)
        for i, e in enumerate(items):
            e["id"] = f"v7-{sp}-{i:06d}"
        with open(os.path.join(OUT, f"{sp}.jsonl"), "w") as f:
            for e in items:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    os.system(f"{sys.executable} {HERE}/make_novel_v7.py")
    man = {"built_from": "data/train_v6 (frozen) + Task line + additions", "edits": dict(STATS), "validator_rejections_in_additions": M.STATS["rejected_examples"],
           "counts": {sp: len(v) for sp, v in final.items()},
           "by_adapter": {sp: dict(Counter(e["adapter"] for e in v)) for sp, v in final.items()},
           "by_tag_train": dict(Counter(e["messages"][1]["content"].split("\n", 1)[0] for e in final["train"])),
           "additions": {sp: dict(Counter(e["source"] for e in v if e["source"].endswith("_v7"))) for sp, v in final.items()}}
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1)
    print(json.dumps({k: man[k] for k in ("counts", "by_adapter", "edits", "validator_rejections_in_additions")}))


if __name__ == "__main__":
    main()
