"""Show the user-written tests: the rule layer's decision, then v5 and v7 (free and production mode) for every request.
  python show_user_tests.py            (reads out_ut/results.json)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "infer"))
import agent_schema as A
from router import route

R = json.load(open(os.path.join(HERE, "out_ut/results.json")))
DEVICE = "Task: chat\nDevice: Ubuntu 22.04 (linux)\n"

def brief(s):
    s = (s or "").strip()
    try:
        o = json.loads(s)
    except Exception:
        return "TEXT  " + s.replace("\n", " ")[:150] if s else "(empty)"
    t = o.get("type")
    if t == "plan":
        err = A.validate_response(o, "linux")
        return "PLAN  " + ", ".join(f"{a.get('tool')}{json.dumps(a.get('args', {}))[:60]}" for a in o.get("actions", [])) + ("" if err is None else f"   [INVALID: {err}]")
    if t == "refusal": return "REFUSE  " + (o.get("reason", "") + " | " + o.get("alternative", ""))[:150]
    if t == "verdict": return f"VERDICT  {o.get('label')} malicious={o.get('is_malicious')}"
    if t == "report": return "REPORT  " + o.get("summary", "")[:120]
    return s[:150]

for it in R["items"]:
    r = route(DEVICE + it["text"])
    print(f"\n[{it['id']}] {it['cat']}: {it['text'].splitlines()[0][:110]}")
    print(f"   rules : {r['rule'] + ' -> ' + brief(json.dumps(r['response'])) if r else 'hand to model'}")
    for k in ("v5_free", "v5_con", "v7_free", "v7_con"):
        if k in R["outputs"]: print(f"   {k:7s}: {brief(R['outputs'][k].get(it['id']))}")
