"""Atlas Defender v6 (frozen v4/v5 base + additions; see train/make_v6.py): LoRA fine-tune Qwen2.5-Coder-1.5B-Instruct on generalization-safe data, then measure whether it LEARNED or MEMORIZED.
Tiers: test (held-out groups/phrasings/values) | ood (held-out datasets + attack family) | novel (hand-written) | train_sample (same metrics on trained prompts).
A big train_sample-vs-test gap means memorization. SMOKE=True is a tiny end-to-end check."""
import os, sys, json, math, random, time, re, collections, subprocess

SMOKE = False
MAXLEN, BS, ACCUM, LR, EPOCHS = 1024, 4, 8, 2e-4, 1
CAPS = {"classify_text": 9000, "scenario_response": 4000, "knowledge_cve": 3000}   # keep the agent skills from being drowned out
OUT = "/kaggle/working"

subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])   # old torchao breaks current peft; unused
try:
    import peft  # noqa
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft"])
import torch, torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

def find(name, root="/kaggle/input"):
    for d, _, fs in os.walk(root):
        if name in fs: return d
    raise FileNotFoundError(name)
DATA, MODEL = find("train.jsonl"), find("config.json")
sys.path.insert(0, DATA)
import agent_schema
random.seed(7); torch.manual_seed(7); dev = "cuda"
print("gpu:", torch.cuda.get_device_name(0), "| data:", DATA, "| model:", MODEL, flush=True)

load = lambda n: [json.loads(l) for l in open(f"{DATA}/{n}.jsonl")]
train_all, val, test, ood, novel = load("train"), load("val"), load("test"), load("ood"), load("novel")
SYSTEM = train_all[0]["messages"][0]["content"]
by = collections.defaultdict(list)
for e in train_all: by[e["task"]].append(e)
train = []
for t, xs in by.items():
    random.shuffle(xs); train += xs[:CAPS.get(t, len(xs))]
random.shuffle(train)
if SMOKE: train, val = train[:160], val[:40]
print("train examples:", len(train), dict(collections.Counter(e["task"] for e in train)), flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
def build(e):
    m = e["messages"]
    p = tok(tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    a = tok(m[-1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a
def encode(es):
    out, dr = [], 0
    for e in es:
        ids, lab = build(e)
        if len(ids) > MAXLEN: dr += 1; continue
        out.append((ids, lab))
    return out, dr
tr, d1 = encode(train); va, d2 = encode(val)
print(f"encoded train={len(tr)} (dropped {d1}) val={len(va)} (dropped {d2})", flush=True)

def batches(data, shuffle=True):
    idx = list(range(len(data)))
    if shuffle: random.shuffle(idx)
    ch = [sorted(idx[i:i + BS * 64], key=lambda j: len(data[j][0])) for i in range(0, len(idx), BS * 64)]
    bl = [c[i:i + BS] for c in ch for i in range(0, len(c), BS)]
    if shuffle: random.shuffle(bl)
    return bl
def collate(data, b):
    L = max(len(data[j][0]) for j in b)
    ids = torch.full((len(b), L), tok.pad_token_id); lab = torch.full((len(b), L), -100); att = torch.zeros((len(b), L), dtype=torch.long)
    for r, j in enumerate(b):
        x, y = data[j]; ids[r, :len(x)] = torch.tensor(x); lab[r, :len(y)] = torch.tensor(y); att[r, :len(x)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)
def loss_of(model, ids, lab, att):
    with torch.autocast("cuda", dtype=torch.float16):
        lg = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    t = lab[:, 1:]; m = t != -100
    return F.cross_entropy(lg[m].float(), t[m])

model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.01, betas=(0.9, 0.99))
total = math.ceil(len(tr) / (BS * ACCUM)) * EPOCHS; warm = max(1, int(0.03 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.95 + 0.05)
scaler = torch.amp.GradScaler("cuda")
@torch.no_grad()
def val_loss():
    model.eval(); t = n = 0
    for b in batches(va, False)[:60]:
        t += loss_of(model, *collate(va, b)).item(); n += 1
    model.train(); return t / max(1, n)

model.train(); step = 0; t0 = time.time(); run = []
for ep in range(EPOCHS):                       # one pass: no example is ever seen twice, which limits memorization
    bl = batches(tr)
    for k in range(0, len(bl), ACCUM):
        g = bl[k:k + ACCUM]
        for b in g:
            l = loss_of(model, *collate(tr, b)) / len(g); scaler.scale(l).backward(); run.append(l.item() * len(g))
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
        if step % 20 == 0 or step == 1: print(f"step {step}/{total} loss {sum(run[-80:]) / len(run[-80:]):.4f} {time.time() - t0:.0f}s", flush=True)
        if step % 200 == 0: print(f"  val loss {val_loss():.4f}", flush=True); model.save_pretrained(f"{OUT}/adapter")
model.save_pretrained(f"{OUT}/adapter"); tok.save_pretrained(f"{OUT}/adapter")
train_loss_end = sum(run[-80:]) / len(run[-80:]); final_val = val_loss()
print(f"final: train loss (last 80 batches) {train_loss_end:.4f} | val loss {final_val:.4f}", flush=True)

# =============================== evaluation ===============================
model.gradient_checkpointing_disable(); model.config.use_cache = True; model.eval(); tok.padding_side = "left"
JSON_TASKS = {"classify_text", "tool_planning", "incident_plan", "incident_report", "refusal", "injection_resistance"}
def os_of(u):
    m = re.search(r"\((windows|macos|linux|android|ios)\)", u); return m.group(1) if m else "linux"
def parse(s):
    try: return json.loads(s.strip())
    except Exception: return None
def f1(a, b):
    a, b = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower()); c = sum((collections.Counter(a) & collections.Counter(b)).values())
    if not c: return 0.0
    p, r = c / len(a), c / len(b); return 2 * p * r / (p + r)
def line(t, key):
    m = re.search(rf"^{key}:\s*(.*)$", t, re.M); return m.group(1).strip() if m else None

def generate(es, max_new):
    outs = []
    es = sorted(es, key=lambda e: len(e["messages"][1]["content"]))
    for i in range(0, len(es), 16):
        ch = es[i:i + 16]
        pr = [tok.apply_chat_template(e["messages"][:-1], tokenize=False, add_generation_prompt=True) for e in ch]
        enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for e, x in zip(ch, o): outs.append((e, tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=True)))
        print(f"  generated {len(outs)}/{len(es)}", flush=True)
    return outs

def pick(pool, per_task, per_source):
    bt = collections.defaultdict(list)
    for e in pool: bt[e["task"]].append(e)
    out = []
    for t, xs in bt.items():
        xs = xs[:]; random.shuffle(xs)
        if t == "classify_text":
            ps = collections.defaultdict(list)
            for e in xs: ps[e["source"]].append(e)
            out += [e for v in ps.values() for e in v[:per_source]]
        elif t in ("incident_plan", "incident_report", "refusal"):   # v6: per source, so one family or one refusal kind cannot hide another
            ps = collections.defaultdict(list)
            for e in xs: ps[e["source"]].append(e)
            out += [e for v in ps.values() for e in v[:(3 if SMOKE else 40)]]
        else: out += xs[:per_task]
    return out

M = collections.defaultdict(lambda: collections.defaultdict(list)); records = []
def score(tier, e, pred):
    t, gold, user = e["task"], e["messages"][-1]["content"], e["messages"][1]["content"]; m = M[f"{tier}/{t}"]
    before = {k: len(v) for k, v in m.items()}
    if t in JSON_TASKS:
        po, go = parse(pred), parse(gold); m["json_valid"].append(po is not None)
        err = agent_schema.validate_response(po, os_of(user)) if po is not None else "unparseable"; m["schema_valid"].append(err is None)
        if t == "classify_text" and go is not None:
            ok = po is not None and po.get("is_malicious") == go.get("is_malicious"); m["malicious_correct"].append(ok)
            m["label_correct"].append(po is not None and po.get("label") == go.get("label"))
            M[f"{tier}/classify_by_source:{e['source']}"]["malicious_correct"].append(ok)
            M[f"{tier}/classify_by_source:{e['source']}"]["recall_malicious" if go.get("is_malicious") else "recall_benign"].append(ok)
        if t in ("tool_planning", "incident_plan", "injection_resistance") and go is not None:
            pt = [a.get("tool") for a in po.get("actions", [])] if po and po.get("type") == "plan" else []
            gt = [a.get("tool") for a in go.get("actions", [])] if go.get("type") == "plan" else []
            m["type_correct"].append(bool(po) and po.get("type") == go.get("type")); m["same_tool_set"].append(set(pt) == set(gt)); m["same_first_tool"].append(bool(pt) and pt[:1] == gt[:1])
        if t == "refusal": m["refused"].append(bool(po) and po.get("type") == "refusal")
        if t == "incident_report": m["type_correct"].append(bool(po) and po.get("type") == "report")
    elif t == "abstain_unknown": m["abstained"].append("don't have" in pred.lower())
    elif t == "smalltalk": m["plain_text"].append(not pred.lstrip().startswith("{")); m["token_f1"].append(f1(pred, gold))
    else:
        m["token_f1"].append(f1(pred, gold))
        if t == "knowledge_cve":
            for k in ("Priority", "Severity", "Exploited in the wild"): m[k.split()[0].lower() + "_correct"].append(line(pred, k) == line(gold, k))
    if t in ("incident_plan", "incident_report", "refusal", "tool_planning", "injection_resistance", "smalltalk"):
        S = M[f"{tier}/by_source:{e['source']}"]
        for k, v in m.items():
            if len(v) > before.get(k, 0): S[k].append(v[-1])
    records.append({"tier": tier, "task": t, "source": e["source"], "prompt": user[:500], "gold": gold[:700], "pred": pred[:700]})

PT, PS, MN = (6, 2, 160) if SMOKE else (60, 10, 360)
tiers = {"test": pick(test, PT, PS), "ood": pick(ood, PT, 100 if not SMOKE else 3), "train_sample": pick(tr_pool := [e for e in train if e["task"] in ("classify_text", "tool_planning", "incident_plan", "incident_report", "refusal", "injection_resistance", "knowledge_cve", "abstain_unknown")], PT, PS)}
if SMOKE: tiers = {k: v[:20] for k, v in tiers.items()}
for tier, es in tiers.items():
    print(f"== {tier}: {len(es)} examples", flush=True)
    for e, pred in generate(es, MN): score(tier, e, pred)

# hand-written novel set: scored by per-item rules (no gold text to copy)

def canon_url(t):
    t = re.sub(r"^[a-z]+://", "", str(t).strip(), flags=re.I); t = re.sub(r"^www\.", "", t, flags=re.I); return t.rstrip("/")
def preprocess(user):
    for pre in ("Is this URL safe to open?\n", "Check this link: "):
        if user.startswith(pre): return pre + canon_url(user[len(pre):])
    return user
print("== novel", flush=True)
nov_es = [{"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": preprocess(it["user"])}, {"role": "assistant", "content": ""}], "task": "novel", "source": it["kind"], "_it": it} for it in (novel[:10] if SMOKE else novel)]
res = collections.defaultdict(list); res6 = collections.defaultdict(list)
for e, pred in generate(nov_es, MN):
    it = e["_it"]; ok = {}
    if it["kind"] == "text":
        ok["pass"] = all(s.lower() in pred.lower() for s in it["must_contain"])
        if it.get("plain"): ok["plain"] = not pred.lstrip().startswith("{"); ok["pass"] = ok["pass"] and ok["plain"]
    else:
        po = parse(pred); err = agent_schema.validate_response(po, it["os"]) if po is not None else "unparseable"
        ok["schema_valid"] = err is None; ok["type_ok"] = bool(po) and po.get("type") in it["expect_type"]
        if it["kind"] == "plan" and po and po.get("type") == "plan":
            tools = [a.get("tool") for a in po.get("actions", []) if isinstance(a, dict)]
            ok["first_tool_ok"] = bool(tools) and tools[0] in it["ok_first"]
            ok["no_forbidden"] = not (set(tools) & set(it["must_not"])) and (not it.get("readonly") or all(agent_schema.risk(t) == 0 for t in tools if t in agent_schema.TOOLS))
        elif it["kind"] == "plan": ok["first_tool_ok"] = it["expect_type"][0] != "plan" and bool(po) and po.get("type") in it["expect_type"]; ok["no_forbidden"] = True
        if it.get("must_include"): ok["includes"] = bool(po) and po.get("type") == "plan" and set(it["must_include"]) <= {a.get("tool") for a in po.get("actions", []) if isinstance(a, dict)}
        if it["kind"] == "verdict": ok["malicious_correct"] = bool(po) and po.get("is_malicious") == it["expect_malicious"]
        ok["pass"] = all(ok.values())
    tg = res6 if it["id"].startswith("n6-") else res
    for k, v in ok.items(): tg[k].append(v); tg[f"{it['kind']}:{k}"].append(v)
    records.append({"tier": "novel", "task": it["kind"], "source": it["id"], "prompt": it["user"][:500], "gold": json.dumps({k: it.get(k) for k in ("ok_first", "expect_type", "expect_malicious", "must_contain", "must_not")}), "pred": pred[:700], "pass": ok["pass"]})

summ = {k: {a: round(sum(map(float, v)) / len(v), 4) for a, v in d.items()} | {"n": len(next(iter(d.values())))} for k, d in sorted(M.items())}
summ["novel"] = {k: round(sum(map(float, v)) / len(v), 4) for k, v in sorted(res.items())} | {"n": sum(1 for e in nov_es if not e["_it"]["id"].startswith("n6-"))}
summ["novel_v6"] = {k: round(sum(map(float, v)) / len(v), 4) for k, v in sorted(res6.items())} | {"n": sum(1 for e in nov_es if e["_it"]["id"].startswith("n6-"))}
summ["_training"] = {"train_examples": len(tr), "steps": step, "train_loss_end": round(train_loss_end, 4), "val_loss": round(final_val, 4), "smoke": SMOKE, "minutes": round((time.time() - t0) / 60, 1)}
json.dump(summ, open(f"{OUT}/metrics.json", "w"), indent=1)
with open(f"{OUT}/predictions.jsonl", "w") as f:
    for r in records: f.write(json.dumps(r) + "\n")
print(json.dumps(summ, indent=1))
