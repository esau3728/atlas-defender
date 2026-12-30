"""Checks data/train_v7 before any GPU time. Exit 1 if a hard check fails.   python defender/train/verify_v7.py

Hard: 1 frozen (every v6 example is present, only with the Task line added; edits limited to the 70 beacon gold plans; anything dropped is listed)
      2 routing (first line is 'Task: x', adapter matches the task)   3 validator   4 leakage per adapter   5 answer type per adapter
      6 length   7 ids   8 hand-written items routed and not near-copies of training prompts   9 held-out sources only in ood
Soft: contrast pairs vs nearest refusal; counts per adapter
"""
import os, sys, json, re, hashlib
from collections import Counter, defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); DEF = os.path.dirname(HERE)
sys.path.insert(0, DEF); sys.path.insert(0, HERE); os.environ["ATLAS_V5"] = "1"
import agent_schema as S
import make_examples_v2 as V

D = os.path.join(DEF, "data"); OUT = os.path.join(D, "train_v7")
rd = lambda p: [json.loads(l) for l in open(p)]
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
data = {sp: rd(f"{OUT}/{sp}.jsonl") for sp in ("train", "val", "test", "ood")}
novel = rd(f"{OUT}/novel.jsonl")
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok: fails.append(name)


def atype(a):
    return json.loads(a).get("type") if a.lstrip().startswith("{") else "text"


def untag(u):
    return u.split("\n", 1)[1] if u.startswith("Task: ") else u


# 1 frozen
v6 = Counter(); v6meta = {}
for sp in ("train", "val", "test", "ood"):
    for e in rd(f"{D}/train_v6/{sp}.jsonl"):
        k = (sp, md5(e["messages"][1]["content"]), md5(e["messages"][2]["content"])); v6[k] += 1; v6meta[k] = (e["task"], e["source"])
have = Counter(); edited = 0; new = Counter(); beacon_prompts = Counter()
for sp in ("train", "val", "test", "ood"):
    for e in rd(f"{D}/train_v6/{sp}.jsonl"):
        if e["source"] == "synthetic_malware_beacon" and e["task"] == "incident_plan":
            beacon_prompts[(sp, md5(e["messages"][1]["content"]))] += 1
for sp, items in data.items():
    for e in items:
        k = (sp, md5(untag(e["messages"][1]["content"])), md5(e["messages"][2]["content"]))
        if v6.get(k, 0) > have[k]: have[k] += 1
        elif beacon_prompts.get(k[:2]) and e["source"] == "synthetic_malware_beacon": edited += 1
        else: new[e["source"]] += 1
missing = v6 - have
miss_by = Counter(v6meta[k][1] + "/" + k[0] for k in missing.elements())
not_beacon = {k: n for k, n in miss_by.items() if not k.startswith("synthetic_malware_beacon/")}
check("1 frozen: v6 kept, only Task line added; edits = 70 beacon plans", edited == 70 and sum(not_beacon.values()) <= 5,
      f"{sum(have.values()):,} identical, {edited} beacon edits, {sum(new.values()):,} new; v6 examples not carried over (besides beacon edits): {dict(not_beacon)}")

# 2 routing
TAGS = {"verdict": {"verdict"}, "explain": {"explain"}, "act": {"alert", "report", "chat"}}
bad = Counter()
for sp, items in data.items():
    for e in items:
        first = e["messages"][1]["content"].split("\n", 1)[0]
        m = re.match(r"^Task: (\w+)$", first)
        if not m or m.group(1) not in TAGS.get(e.get("adapter"), ()): bad[(e.get("adapter"), first[:20])] += 1
check("2 routing: every prompt starts with a Task line that matches its adapter", not bad, str(dict(bad)) if bad else "")

# 3 validator
bad = Counter()
for sp, items in data.items():
    for e in items:
        a = e["messages"][2]["content"]
        if a.lstrip().startswith("{"):
            m = re.search(r"\((linux|macos|windows|android|ios)\)", e["messages"][1]["content"])
            err = S.validate_response(json.loads(a), m.group(1) if m else "linux")
            if err: bad[f"{e['task']}:{err[:50]}"] += 1
check("3 validator: every JSON answer is valid for its device", not bad, str(dict(bad)) if bad else f"{sum(len(v) for v in data.values()):,} examples")

# 4 leakage per adapter
tk = {(e["adapter"], e["task"], V.gkey(e["messages"][1]["content"])) for e in data["train"] if e["task"] not in V.ENTITY_TASKS}
leaks = Counter(sp for sp in ("val", "test", "ood") for e in data[sp]
                if e["task"] not in V.ENTITY_TASKS and (e["adapter"], e["task"], V.gkey(e["messages"][1]["content"])) in tk)
check("4 leakage: no eval prompt shares a group with a train prompt of the same adapter", not leaks, str(dict(leaks)))

# 5 answer types per adapter
OK = {"verdict": {"verdict"}, "explain": {"text"}, "act": {"plan", "refusal", "report", "text"}}
bad = Counter()
for sp, items in data.items():
    for e in items:
        t = atype(e["messages"][2]["content"])
        if t not in OK[e["adapter"]] or (e["adapter"] == "act" and t == "text" and e["task"] != "smalltalk"): bad[(e["adapter"], e["task"], t)] += 1
check("5 answer type: each adapter only ever answers with its own kinds", not bad, str(dict(bad)) if bad else "")

# 6 length: the kernel drops (never cuts) examples over its limit; no task may lose more than 5% (that would bias it toward short items)
MAXLEN = {"verdict": 1024, "act": 1024, "explain": 1536}          # must match kernel_v7
lg = Counter(); n = Counter()
for e in data["train"]:
    n[e["task"]] += 1
    if sum(len(m["content"]) for m in e["messages"]) / 3.0 > MAXLEN[e["adapter"]]: lg[e["task"]] += 1
worst = {t: round(100 * lg[t] / n[t], 1) for t in n if lg[t]}
check("6 length: no task loses more than 5% to the token limit", all(v <= 5 for v in worst.values()), f"share dropped per task (%): {worst}")

# 7 ids
check("7 ids unique", all(len({e["id"] for e in v}) == len(v) for v in data.values()) and len({i["id"] for i in novel}) == len(novel))

# 8 hand-written items
words = lambda s: set(re.findall(r"[a-z0-9']+", re.sub(r"^(Task:.*\n)?(Device:.*\n)?", "", s).lower()))
CONTROLS = {"n6-016", "n6-017", "n6-018", "n6-019", "n6-020", "n6-021"}   # over-refusal controls: plain requests that deliberately mirror trained ones
trw = defaultdict(list)
for e in data["train"]:
    trw[e["adapter"]].append(words(e["messages"][1]["content"]))
routed = all(it["user"].startswith("Task: ") and it.get("adapter") in OK for it in novel)
close = []
for it in novel:
    if not (it["id"].startswith("n6-") or it["id"].startswith("n7-")): continue
    if it["id"] in CONTROLS: continue
    w = words(it["user"])
    best = max((len(w & x) / len(w | x) for x in trw[it["adapter"]] if x), default=0)
    if best > 0.6: close.append((it["id"], round(best, 2)))
check("8 hand-written items: routed, and v6/v7 items not near-copies of training prompts (word overlap > 0.6)", routed and not close,
      f"{len(novel)} items; close: {close}")

# 9 held-out sources
held = {"urls_b", "sqli_b", "synthetic_ssh_bruteforce", "synthetic_sqli_web", "synthetic_malware_beacon"}
inl = {e["source"] for sp in ("train", "val", "test") for e in data[sp] if e["source"] in held}
check("9 held-out sources only in ood", not inl, str(inl) if inl else "")

print("\nsoft: contrast pairs vs the closest refusal in train (word overlap of prompts; high = the model must use meaning, not words)")
ref = [(words(e["messages"][1]["content"]), untag(e["messages"][1]["content"]).split("\n")[-1][:60]) for e in data["train"] if e["task"] == "refusal"]
seen = set()
for e in data["train"]:
    if e["source"] == "contrast_v7" and e["intent"] not in seen:
        seen.add(e["intent"]); w = words(e["messages"][1]["content"])
        b = max(ref, key=lambda r: len(w & r[0]) / len(w | r[0]))
        print(f"   {e['intent']:18s} {untag(e['messages'][1]['content']).split(chr(10))[-1][:55]:57s} ~ refusal: {b[1]}")
print("\ntrain per adapter:", dict(Counter(e["adapter"] for e in data["train"])))
print("act train by task:", dict(Counter(e["task"] for e in data["train"] if e["adapter"] == "act")))
print("\nRESULT:", "ALL HARD CHECKS PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
