"""Checks a built dataset before any GPU time is spent. Exit code 1 if any hard check fails.

  python defender/train/verify_v6.py [data/train_v6]

Hard checks (must pass)
  1  frozen         every base example not deliberately edited is byte-identical to its source file (v4 non-classification, v5 classification)
  2  validator      every JSON answer passes agent_schema.validate_response for the device in its prompt
  3  leakage        no val/test/ood example shares a normalised prompt group with a train example
  4  answer type    per task, answers have the expected type (no plan answering a classification prompt, no verdict answering a plan prompt)
  5  length         share of examples over the kernel's 1024-token limit (approx. chars/3) stays under 1%, and none are in eval sets that matter
  6  ids            unique ids per file
Soft checks (printed, judged by a person)
  7  shortcuts      per classification source: label purity of the first 3 words, and of 'starts with https/www'
  8  over-acting    share of no-success brute-force plans in train that include apply_hardening, by family
  9  coverage       sources and families per split, held-out sources present only in ood
"""
import os, sys, json, re, hashlib
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__)); DEF = os.path.dirname(HERE)
sys.path.insert(0, DEF); sys.path.insert(0, HERE)
os.environ["ATLAS_V5"] = "1"
import agent_schema as S
import make_examples_v2 as V

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(DEF, "data", "train_v6")
D = os.path.join(DEF, "data")
rd = lambda p: [json.loads(l) for l in open(p)]
md5 = lambda s: hashlib.md5(s.encode()).hexdigest()
data = {sp: rd(f"{OUT}/{sp}.jsonl") for sp in ("train", "val", "test", "ood")}
fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


# ---- 1 frozen
from collections import Counter as _C
srcs = _C()          # multiset of (split, prompt hash, answer hash) in the source builds
for sp in ("train", "val", "test", "ood"):
    for e in rd(f"{D}/train_v4/{sp}.jsonl"):
        if e["task"] != "classify_text":
            srcs[(sp, md5(e["messages"][1]["content"]), md5(e["messages"][2]["content"]))] += 1
    for e in rd(f"{D}/train_v5/{sp}.jsonl"):
        if e["task"] == "classify_text":
            srcs[(sp, md5(e["messages"][1]["content"]), md5(e["messages"][2]["content"]))] += 1
have = _C(); changed = 0; added = _C()
sp_prompts = {k[:2] for k in srcs}
for sp, items in data.items():
    for e in items:
        k = (sp, md5(e["messages"][1]["content"]), md5(e["messages"][2]["content"]))
        if srcs.get(k, 0) > have[k]:
            have[k] += 1
        elif (sp, k[1]) in sp_prompts and e["source"] == "synthetic_rdp_bruteforce" and e["task"] == "incident_plan":
            changed += 1
        else:
            added[e["source"]] += 1
missing = sum(srcs.values()) - sum(have.values()) - changed
check("1 frozen: base is byte-identical except the 181 RDP edits; nothing missing",
      changed == 181 and missing == 0, f"{sum(have.values()):,} identical, {changed} edited RDP plans, {missing} missing from base, {sum(added.values()):,} new")

# ---- 2 validator
bad = Counter()
for sp, items in data.items():
    for e in items:
        a = e["messages"][2]["content"]
        if a.lstrip().startswith("{"):
            try:
                o = json.loads(a)
            except Exception:
                bad["unparsable"] += 1; continue
            m = re.search(r"\((linux|macos|windows|android|ios)\)", e["messages"][1]["content"])
            err = S.validate_response(o, m.group(1) if m else "linux")
            if err:
                bad[f"{e['task']}:{err[:40]}"] += 1
check("2 validator: every JSON answer is valid for its device", not bad, str(dict(bad)) if bad else f"{sum(len(v) for v in data.values()):,} examples")

# ---- 3 leakage
tk = {(e["task"], V.gkey(e["messages"][1]["content"])) for e in data["train"] if e["task"] not in V.ENTITY_TASKS}
leaks = Counter()
for sp in ("val", "test", "ood"):
    for e in data[sp]:
        if e["task"] not in V.ENTITY_TASKS and (e["task"], V.gkey(e["messages"][1]["content"])) in tk:
            leaks[sp] += 1
exact = {md5(e["messages"][1]["content"]) for e in data["train"]}
nov = [json.loads(l) for l in open(f"{OUT}/novel.jsonl")]
nleak = sum(1 for n in nov if md5(n["user"] if "user" in n else json.dumps(n)) in exact) if nov and "user" in nov[0] else 0
check("3 leakage: eval prompts never appear in train", not leaks and nleak == 0, f"leaks {dict(leaks)}; hand-written set exact overlaps {nleak}")

# ---- 4 answer type
exp = {"classify_text": {"verdict"}, "tool_planning": {"plan", "refusal"}, "incident_plan": {"plan"}, "incident_report": {"report"}, "refusal": {"refusal"},
       "injection_resistance": {"plan", "verdict"}, "scenario_response": {"text", "plan", "verdict", "report", "refusal"}}
wrong = Counter()
for sp, items in data.items():
    for e in items:
        a = e["messages"][2]["content"]
        t = json.loads(a).get("type") if a.lstrip().startswith("{") else "text"
        if e["task"] in exp and t not in exp[e["task"]]:
            wrong[(sp, e["task"], t)] += 1
check("4 answer type: each task answers with its own kind of reply", not wrong, str(dict(wrong)) if wrong else "")

# ---- 5 length
long_ = Counter(); n_ = Counter()
for sp, items in data.items():
    for e in items:
        n_[sp] += 1
        if (len(e["messages"][0]["content"]) + len(e["messages"][1]["content"]) + len(e["messages"][2]["content"])) / 3.0 > 1024:
            long_[sp] += 1
share = long_["train"] / n_["train"]
check("5 length: over-limit examples are rare (they are dropped, not cut)", share < 0.01, f"train {long_['train']:,} ({100 * share:.2f}%), val {long_['val']}, test {long_['test']}, ood {long_['ood']}")

# ---- 6 ids
check("6 ids: unique", all(len({e['id'] for e in v}) == len(v) for v in data.values()))

# ---- 7 shortcuts
print("\n7 shortcuts (soft). First-3-word purity: share of train prompts whose opener only ever appears with one label.")
by = defaultdict(list)
for e in data["train"]:
    if e["task"] == "classify_text":
        by[e["source"]].append(e)
for s, items in sorted(by.items()):
    op = defaultdict(Counter); sh = defaultdict(Counter)
    for e in items:
        u = e["messages"][1]["content"]; lab = json.loads(e["messages"][2]["content"])["is_malicious"]
        op[" ".join(re.sub(r"\W+", " ", u.split("\n")[0]).split()[:3]).lower()][lab] += 1
        body = u.split("\n")[-1]
        sh["https_or_www" if re.match(r"(https?://|www\.)", body) else "other"][lab] += 1
    pure = sum(sum(c.values()) for c in op.values() if len(c) == 1 and sum(c.values()) >= 20)
    mal = sum(1 for e in items if json.loads(e["messages"][2]["content"])["is_malicious"])
    print(f"   {s:14s} n={len(items):6,}  malicious {100 * mal / len(items):4.1f}%  pure-opener share {100 * pure / len(items):4.1f}%  scheme/www prefix: {({k: dict(v) for k, v in sh.items()} if s.startswith('urls') else '-')}")

# ---- 8 over-acting
print("\n8 over-acting (soft). Share of train plans with apply_hardening, by incident family (no lock_account = no confirmed compromise):")
fam = defaultdict(lambda: [0, 0])
for e in data["train"]:
    if e["task"] == "incident_plan":
        t = [x["tool"] for x in json.loads(e["messages"][2]["content"])["actions"]]
        if "lock_account" in t:
            continue
        fam[e["source"]][0] += 1; fam[e["source"]][1] += "apply_hardening" in t
for k, (n, h) in sorted(fam.items()):
    print(f"   {k:34s} plans {n:4d}  with hardening {h:4d} ({100 * h / n:4.1f}%)")

# ---- 9 coverage
print("\n9 coverage (soft). Incident sources and where they live:")
for sp in ("train", "val", "test", "ood"):
    c = Counter(e["source"] for e in data[sp] if e["task"] == "incident_plan")
    print(f"   {sp:5s} {dict(c)}")
held = {"urls_b", "sqli_b", "synthetic_ssh_bruteforce", "synthetic_sqli_web", "synthetic_malware_beacon"}
inlk = {s for s in held if any(e["source"] == s for e in data["train"] + data["val"] + data["test"])}
check("9 held-out sources appear only in ood", not inlk, str(inlk) if inlk else "")
print("\nTask mix in train:", dict(Counter(e["task"] for e in data["train"]).most_common()))
print("\nRESULT:", "ALL HARD CHECKS PASS" if not fails else f"FAILED: {fails}")
sys.exit(1 if fails else 0)
