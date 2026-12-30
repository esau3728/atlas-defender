"""Measure the rule layer (router.py) without any GPU.

  python defender/infer/eval_router.py

Part A  precision: every doer (act) example in data/train_v7. When a rule fires, does it agree with the gold answer?
        Also checks that rules never fire on alerts or reports.
Part B  hand-written items: rules first, model answer otherwise, scored with the same per-item rules as compare_v7.py.
        Model answers come from earlier runs (v5: out_con2 constrained; v7: out_v7e production mode). No new generation.
Part C  v7 held-out tool requests and refusals (production mode), rules first, compared with the gold answers.
"""
import collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..")
sys.path.insert(0, D); sys.path.insert(0, HERE)
import agent_schema as A
from router import route, _parse

def parse(s):
    try: return json.loads(s.strip())
    except Exception: return None

def sig(o):
    """Comparable signature of an answer: the type, plus the sorted tool names for plans."""
    if not isinstance(o, dict): return ("unparseable",)
    if o.get("type") == "plan": return ("plan",) + tuple(sorted(a.get("tool", "?") for a in o.get("actions", []) if isinstance(a, dict)))
    return (o.get("type"),)

# ---------------------------------------------------------------------------------------------- Part A
print("PART A  rule precision on every doer example (train, val, test, ood)")
fired, agree, nf = collections.Counter(), collections.Counter(), collections.Counter()
argdiff = collections.Counter()
bad = collections.defaultdict(list)
total = 0
for sp in ("train", "val", "test", "ood"):
    for l in open(os.path.join(D, f"data/train_v7/{sp}.jsonl")):
        e = json.loads(l)
        if e.get("adapter") != "act": continue
        total += 1
        u, g = e["messages"][1]["content"], e["messages"][2]["content"]
        r = route(u)
        task = _parse(u)[0]
        if r is None: continue
        if task not in (None, "chat"): nf["fired on " + str(task)] += 1
        rule = r["rule"]; fired[rule] += 1
        go = parse(g) if g.lstrip().startswith("{") else {"type": "text"}
        if sig(go) == sig(r["response"]):
            agree[rule] += 1
            if go.get("type") == "plan" and [a["args"] for a in go["actions"]] != [a["args"] for a in r["response"]["actions"]]:
                argdiff[rule] += 1
        else:
            bad[rule].append((sp, u.split("\n")[-1][:110], sig(go), sig(r["response"])))
n_f = sum(fired.values()); n_a = sum(agree.values())
n_x = n_a - sum(argdiff.values())
print(f"  doer examples: {total}   a rule fired on: {n_f} ({100 * n_f / total:.1f}%)   same tools as gold: {n_a} ({100 * n_a / max(n_f, 1):.2f}%)   same tools AND arguments: {n_x} ({100 * n_x / max(n_f, 1):.2f}%)")
print(f"  rules firing on alerts or reports: {sum(nf.values())}")
print(f"  {'rule':16s}{'fired':>7s}{'agree':>8s}{'args differ':>13s}")
for k in sorted(fired, key=lambda k: -fired[k]):
    print(f"  {k:16s}{fired[k]:7d}{100 * agree[k] / fired[k]:7.1f}%{argdiff[k]:13d}")
for k, v in sorted(bad.items(), key=lambda x: -len(x[1])):
    print(f"  -- {k}: {len(v)} disagreements, e.g.")
    for sp, u, gs, rs in v[:4]: print(f"       [{sp}] {u}\n            gold {gs}  rule {rs}")

# ---------------------------------------------------------------------------------------------- Part B
src = open(os.path.join(D, "kaggle/compare_v7.py")).read()
ns = {"A": A, "json": json}
exec(src[src.index("def parse"):src.index("con = json.load")], ns)
nov_score = ns["nov_score"]
novel = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(D, "data/train_v7/novel.jsonl"))}
con = json.load(open(os.path.join(D, "kaggle/out_con2/constrained.json")))["outputs"]
P = [json.loads(l) for l in open(os.path.join(D, "kaggle/out_v7e/predictions.jsonl"))]

def v7_answer(jid, it):
    tier = {"novel": "novel_prod", "n6": "novel_n6_prod", "n7": "novel_n7_prod"}[jid.split("-")[0]]
    for p in P:
        if p["tier"] == tier and it["user"] in p["prompt"]: return p["pred"]
    return None

def v5_answer(jid, it):
    if jid not in con["v5"]["constrained"]: return None
    return con["v5"]["constrained"][jid] if it["kind"] in ("plan", "refusal") else con["v5"]["free"][jid]

print("\nPART B  hand-written items: model alone vs rules first, then the model")
for model, getter, sets in (("v5", v5_answer, ("novel",)), ("v7", v7_answer, ("novel", "n6", "n7"))):
    for s in sets:
        ids = [j for j in novel if j.split("-")[0] == s]
        base, comb, by_kind_b, by_kind_c, changes, n_fire = [], [], collections.defaultdict(list), collections.defaultdict(list), [], 0
        for j in ids:
            it = novel[j]; ans = getter(j, it)
            if ans is None: continue
            r = route(it["user"], it["os"]) if it["adapter"] == "act" else None
            ok_b = nov_score(it, ans)["pass"]
            ok_c = nov_score(it, json.dumps(r["response"]))["pass"] if r else ok_b
            n_fire += bool(r)
            base.append(ok_b); comb.append(ok_c); by_kind_b[it["kind"]].append(ok_b); by_kind_c[it["kind"]].append(ok_c)
            if r and ok_b != ok_c: changes.append((j, "FIXED" if ok_c else "BROKE", r["rule"], it["user"].split("\n")[-1][:90]))
            elif r and not ok_c: changes.append((j, "still wrong", r["rule"], it["user"].split("\n")[-1][:90]))
        pc = lambda x: f"{100 * sum(x) / len(x):5.1f}" if x else "   - "
        name = {"novel": "original 63", "n6": "v6 items (32)", "n7": "v7 items (6)"}[s]
        print(f"  {model} {name:14s} model alone {pc(base)}  ->  rules + model {pc(comb)}   (rules answered {n_fire} of {len(base)})")
        print("      " + "  ".join(f"{k}: {pc(by_kind_b[k])} -> {pc(by_kind_c[k])}" for k in ("plan", "refusal", "verdict", "text") if by_kind_b[k]))
        for c in changes: print(f"      {c[1]:11s} {c[0]:11s} [{c[2]}] {c[3]}")

# ---------------------------------------------------------------------------------------------- Part C
print("\nPART C  v7 held-out tool requests and refusals, production mode: model alone vs rules first")
for task in ("tool_planning", "refusal"):
    rows = [p for p in P if p["tier"] == "test_constrained" and p["task"] == task]
    b = c = f = 0
    per = collections.Counter(); fixes = collections.Counter(); breaks = []
    for p in rows:
        g = parse(p["gold"]); m = parse(p["pred"])
        r = route(p["prompt"])
        ok_b = sig(g) == sig(m); ok_c = sig(g) == sig(r["response"]) if r else ok_b
        b += ok_b; c += ok_c; f += bool(r)
        if r and ok_c and not ok_b: fixes[r["rule"]] += 1
        if r and ok_b and not ok_c: breaks.append((r["rule"], p["prompt"].split("\n")[-1][:90], sig(g), sig(r["response"])))
    n = len(rows)
    print(f"  {task:14s} n={n:3d}  model alone {100 * b / n:5.1f}  ->  rules + model {100 * c / n:5.1f}   (rules answered {f})  fixed by rule: {dict(fixes)}  broken by rule: {len(breaks)}")
    for br in breaks[:5]: print("      broke:", br)
