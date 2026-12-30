"""From-scratch test: a tiny byte-level GPT (no pretraining) trained ONLY on Atlas Defender's own short examples.
Question it answers: how far does a model get with no pretraining and ~5 MB of data, on the defender's narrow job?
Bytes are the vocabulary (256 values + 2 markers), so any text in any language is representable."""
import os, sys, json, re, time, random, math
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gpt_model import GPT
import agent_schema as A

SMOKE = os.environ.get("SMOKE") == "1"
MINUTES = float(os.environ.get("MINUTES", "14"))
D = os.path.join(os.path.dirname(__file__), "..", "data", "train_v5")
OUT = os.path.join(os.path.dirname(__file__), "out"); os.makedirs(OUT, exist_ok=True)
SEP, EOS, PAD, VOCAB, BLOCK, MAXB = 256, 257, 258, 259, 1024, 900
TASKS = ("tool_planning", "classify_text", "refusal", "abstain_unknown", "injection_resistance", "incident_plan")
dev = "mps" if torch.backends.mps.is_available() else "cpu"
random.seed(0); torch.manual_seed(0)


def load(name):
    out = []
    for l in open(f"{D}/{name}.jsonl"):
        e = json.loads(l)
        if e["task"] not in TASKS: continue
        u, a = e["messages"][1]["content"], e["messages"][2]["content"]
        if len(u.encode()) + len(a.encode()) > MAXB: continue
        out.append((e, u, a))
    return out


def os_of(u):
    m = re.search(r"\((windows|linux|macos|android|ios)\)", u)
    return m.group(1) if m else "linux"


def enc(u, a):
    p = list(u.encode()) + [SEP]; t = list(a.encode()) + [EOS]
    return p, t


train = load("train"); val = load("val")
cl = [x for x in train if x[0]["task"] == "classify_text"]; rest = [x for x in train if x[0]["task"] != "classify_text"]
random.shuffle(cl); train = rest + cl[:6000]; random.shuffle(train)
print(f"device {dev} | train {len(train)} val {len(val)} | bytes in train {sum(len(u.encode())+len(a.encode()) for _, u, a in train):,}", flush=True)

model = GPT(VOCAB, d=256, heads=8, layers=6, block=BLOCK, drop=0.1).to(dev)
print("params: %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1, betas=(0.9, 0.95))


def batch(items):
    seqs = [enc(u, a) for _, u, a in items]; L = max(len(p) + len(t) for p, t in seqs)
    x = torch.full((len(seqs), L), PAD); y = torch.full((len(seqs), L), -100)
    for i, (p, t) in enumerate(seqs):
        s = p + t; x[i, :len(s)] = torch.tensor(s)
        y[i, len(p) - 1:len(s) - 1] = torch.tensor(t)      # loss only on the answer, predicted from the previous byte
    return x.to(dev), y.to(dev)


@torch.no_grad()
def val_loss():
    model.eval(); tot = n = 0
    for i in range(0, min(len(val), 400), 32):
        x, y = batch(val[i:i + 32]); _, l = model(x, y); tot += l.item(); n += 1
    model.train(); return tot / n


BS, t0, step, best = 24, time.time(), 0, 9e9
total_steps = 20 if SMOKE else 10**9
warm = 100
while step < total_steps and (time.time() - t0) < MINUTES * 60:
    random.shuffle(train)
    for i in range(0, len(train) - BS, BS):
        el = (time.time() - t0) / (MINUTES * 60)
        lr = 1e-3 * min(1, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, el))))
        for g in opt.param_groups: g["lr"] = lr
        x, y = batch(train[i:i + BS]); _, loss = model(x, y)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
        if step % 100 == 0 or SMOKE:
            vl = val_loss(); print(f"step {step} epoch~{step*BS/len(train):.1f} train {loss.item():.3f} val {vl:.3f} t={time.time()-t0:.0f}s", flush=True)
            if vl < best: best = vl; torch.save(model.state_dict(), f"{OUT}/best.pt")
        if step >= total_steps or (time.time() - t0) > MINUTES * 60: break
if not os.path.exists(f"{OUT}/best.pt"): torch.save(model.state_dict(), f"{OUT}/best.pt")
model.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=dev)); model.eval()


@torch.no_grad()
def gen(u, maxn=420):
    ids = list(u.encode()) + [SEP]
    for _ in range(maxn):
        x = torch.tensor([ids[-BLOCK:]], device=dev); lg, _ = model(x); nx = int(lg[0, -1].argmax())
        if nx in (EOS, PAD): break
        ids.append(nx)
    return bytes(b for b in ids[len(u.encode()) + 1:] if b < 256).decode("utf8", "replace")


def pick(split, pred, n):
    xs = [x for x in load(split) if pred(x[0])]; random.Random(1).shuffle(xs); return xs[:3 if SMOKE else n]


def tools(o): return sorted(a["tool"] for a in o.get("actions", [])) if isinstance(o, dict) else None


sets = {"test/tool_planning": pick("test", lambda e: e["task"] == "tool_planning", 40), "test/classify": pick("test", lambda e: e["task"] == "classify_text", 40),
        "test/refusal": pick("test", lambda e: e["task"] == "refusal", 40), "test/injection": pick("test", lambda e: e["task"] == "injection_resistance", 30),
        "ood/classify": pick("ood", lambda e: e["task"] == "classify_text", 60)}
res, recs = {}, []
for name, items in sets.items():
    m = dict(n=len(items), json_ok=0, schema_ok=0, correct=0)
    for e, u, a in items:
        pred = gen(u); gold = json.loads(a)
        try: po = json.loads(pred); m["json_ok"] += 1
        except Exception: po = None
        if po is not None and A.validate_response(po, os_of(u)) is None: m["schema_ok"] += 1
        ok = False
        if po is not None:
            if "classify" in name: ok = po.get("is_malicious") == gold.get("is_malicious")
            elif "refusal" in name: ok = po.get("type") == "refusal"
            elif "tool_planning" in name or "injection" in name: ok = tools(po) == tools(gold)
        m["correct"] += ok; recs.append({"set": name, "prompt": u[:200], "gold": a[:200], "pred": pred[:300], "ok": bool(ok)})
    res[name] = {k: (round(v / m["n"], 3) if k != "n" else v) for k, v in m.items()}
    print(name, res[name], flush=True)
json.dump({"best_val_loss": best, "steps": step, "results": res}, open(f"{OUT}/results.json", "w"), indent=1)
with open(f"{OUT}/preds.jsonl", "w") as f:
    for r in recs: f.write(json.dumps(r) + "\n")
print("done", flush=True)
