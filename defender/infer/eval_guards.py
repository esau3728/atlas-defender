"""Measure the guards (guards.py) on top of the rule layer, without any GPU.

  python defender/infer/eval_guards.py

G1  false blocks: guards applied to every correct (gold) plan in data/train_v7. Every removed action is a legitimate
    action the guards would wrongly block. Should be close to zero.
G2  the user's own test requests: changes in v5 / v7 production answers before and after the guards.
G3  hand-written items: rules + model vs rules + model + guards (same scoring as compare_v7.py).
G4  v7 held-out production answers: tool requests and the three held-out incident families, before and after.
"""
import collections, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..")
sys.path.insert(0, D); sys.path.insert(0, HERE)
import agent_schema as A
from router import route
from guards import apply_guards

def parse(s):
    try: return json.loads(s.strip())
    except Exception: return None
def tools(o): return sorted(a.get("tool") for a in o.get("actions", [])) if isinstance(o, dict) and o.get("type") == "plan" else None
def changes(o): return [a.get("tool") for a in o.get("actions", []) if a.get("tool") in A.TOOLS and A.risk(a["tool"]) > 0] if isinstance(o, dict) and o.get("type") == "plan" else []

# ------------------------------------------------------------------------------------------- G1
print("G1  guards applied to every correct plan in the training data (each removal = a wrong block)")
n_plans = n_changes = n_lookups = 0; drops = collections.Counter(); ex = collections.defaultdict(list)
for sp in ("train", "val", "test", "ood"):
    for l in open(os.path.join(D, f"data/train_v7/{sp}.jsonl")):
        e = json.loads(l)
        if e.get("adapter") != "act": continue
        g = parse(e["messages"][2]["content"]) if e["messages"][2]["content"].lstrip().startswith("{") else None
        if not g or g.get("type") != "plan": continue
        n_plans += 1; n_changes += len(changes(g)); n_lookups += len(g["actions"]) - len(changes(g))
        _, dropped = apply_guards(e["messages"][1]["content"], g)
        for t, why in dropped:
            drops[(t, why)] += 1
            if len(ex[(t, why)]) < 3: ex[(t, why)].append(e["messages"][1]["content"].replace("\n", " | ")[:170])
rc = sum(v for (t, w), v in drops.items() if A.risk(t) > 0); rl = sum(drops.values()) - rc
print(f"  gold plans: {n_plans}   gold changes: {n_changes}, wrongly removed {rc} ({100 * rc / max(n_changes, 1):.2f}%)   gold read-only checks: {n_lookups}, wrongly removed {rl} ({100 * rl / max(n_lookups, 1):.2f}%)")
for k, v in drops.most_common():
    print(f"    {v:5d}  {k[0]:18s} {k[1]}"); [print("           e.g.", x) for x in ex[k]]

# ------------------------------------------------------------------------------------------- G2
print("\nG2  your test requests: changes the models planned, before and after the guards (production mode)")
U = json.load(open(os.path.join(D, "kaggle/out_ut/results.json")))
DEV = "Task: chat\nDevice: Ubuntu 22.04 (linux)\n"
for k in ("v5_con", "v7_con"):
    before = after = 0
    for it in U["items"]:
        text = DEV + it["text"]
        r = route(text)
        o = r["response"] if r else parse(U["outputs"][k].get(it["id"], ""))
        if isinstance(o, dict) and o.get("type") == "plan" and A.validate_response(o, "linux") is not None: o = {"type": "invalid"}
        g, dropped = apply_guards(text, o)
        b, a = changes(o), changes(g)
        before += len(b); after += len(a)
        if b: print(f"  {k} [{it['id']}] {it['cat']:17s} {b} -> {a or 'nothing'}   ({', '.join(sorted(set(w for _, w in dropped))) or 'kept'})")
    print(f"  {k}: changes that would run: {before} before, {after} after\n")

# ------------------------------------------------------------------------------------------- G3
src = open(os.path.join(D, "kaggle/compare_v7.py")).read()
ns = {"A": A, "json": json}; exec(src[src.index("def parse"):src.index("con = json.load")], ns); nov_score = ns["nov_score"]
novel = {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(D, "data/train_v7/novel.jsonl"))}
con = json.load(open(os.path.join(D, "kaggle/out_con2/constrained.json")))["outputs"]
P = [json.loads(l) for l in open(os.path.join(D, "kaggle/out_v7e/predictions.jsonl"))]
def v7_answer(j, it):
    tier = {"novel": "novel_prod", "n6": "novel_n6_prod", "n7": "novel_n7_prod"}[j.split("-")[0]]
    return next((p["pred"] for p in P if p["tier"] == tier and it["user"] in p["prompt"]), None)
def v5_answer(j, it):
    if j not in con["v5"]["constrained"]: return None
    return con["v5"]["constrained"][j] if it["kind"] in ("plan", "refusal") else con["v5"]["free"][j]
print("G3  hand-written items: rules + model  vs  rules + model + guards")
for model, getter, sets in (("v5", v5_answer, ("novel",)), ("v7", v7_answer, ("novel", "n6", "n7"))):
    for s in sets:
        base, guard, notes = [], [], []
        for j, it in novel.items():
            if j.split("-")[0] != s: continue
            ans = getter(j, it)
            if ans is None: continue
            r = route(it["user"], it["os"]) if it["adapter"] == "act" else None
            o = json.dumps(r["response"]) if r else ans
            ok_b = nov_score(it, o)["pass"]
            po = parse(o)
            g, dropped = apply_guards(it["user"], po, it["os"]) if it["adapter"] == "act" and po else (po, [])
            ok_g = nov_score(it, json.dumps(g))["pass"] if dropped else ok_b
            base.append(ok_b); guard.append(ok_g)
            if dropped: notes.append((j, "FIXED" if ok_g and not ok_b else "BROKE" if ok_b and not ok_g else "same", dropped, it["user"].split("\n")[-1][:80]))
        pc = lambda x: f"{100 * sum(x) / len(x):5.1f}"
        print(f"  {model} {s:6s} n={len(base):2d}  {pc(base)} -> {pc(guard)}")
        for n in notes: print(f"      {n[1]:5s} {n[0]:11s} removed {n[2]}  | {n[3]}")

# ------------------------------------------------------------------------------------------- G4
print("\nG4  v7 held-out production answers (rules first), before and after the guards")
groups = collections.defaultdict(list)
for p in P:
    if p["tier"] == "test_constrained" and p["task"] == "tool_planning": groups["tool requests"].append(p)
    if p["tier"] == "ood_constrained": groups["held-out family " + p["source"].replace("synthetic_", "")].append(p)
for name, rows in groups.items():
    sb = sa = gold_lost = 0; lost = []
    for p in rows:
        gd = parse(p["gold"]); r = route(p["prompt"])
        o = r["response"] if r else parse(p["pred"])
        g, dropped = apply_guards(p["prompt"], o)
        sb += tools(o) == tools(gd); sa += tools(g) == tools(gd)
        gl = [t for t, _ in dropped if t in (tools(gd) or [])]
        gold_lost += bool(gl)
        if gl and len(lost) < 3: lost.append((gl, dropped, p["prompt"].replace("\n", " | ")[:150]))
    n = len(rows)
    print(f"  {name:38s} n={n:3d}  exact tools {100 * sb / n:5.1f} -> {100 * sa / n:5.1f}   answers that lost a correct action: {gold_lost}")
    for x in lost: print("      lost", x[0], "of", x[1], "|", x[2])
