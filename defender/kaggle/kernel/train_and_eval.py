"""Atlas Defender: LoRA fine-tune of Qwen2.5-Coder-1.5B-Instruct, then evaluate on the held-out test split.
Runs as a Kaggle GPU script. SMOKE=True does a tiny end-to-end pass to prove the pipeline works."""
import os, sys, json, math, random, time, re, collections, subprocess, glob

SMOKE = False         # full run
MAXLEN = 1024
BS, ACCUM = 4, 8
LR, EPOCHS = 2e-4, 1
CLASSIFY_CAP = 10000   # classify_text is 62% of the data; cap it so the other skills get enough weight
OUT = "/kaggle/working"

# Kaggle's image ships an old torchao that current peft refuses to load; we do not use it.
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
try:
    import peft  # noqa
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft"])
import torch, torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

def find(name, root="/kaggle/input"):
    for d, _, fs in os.walk(root):
        if name in fs:
            return d
    raise FileNotFoundError(name)

DATA = find("train.jsonl")
for d, ds, fs in os.walk("/kaggle/input"):
    print("input:", d, fs[:6], flush=True)
    if d.count("/") > 7: ds[:] = []
MODEL = find("config.json")
sys.path.insert(0, DATA)
import agent_schema

random.seed(7); torch.manual_seed(7)
dev = "cuda"
print("gpu:", torch.cuda.get_device_name(0), "| data:", DATA, "| model:", MODEL, flush=True)

def load(split):
    return [json.loads(l) for l in open(f"{DATA}/{split}.jsonl")]
train, val, test = load("train"), load("val"), load("test")
cls = [e for e in train if e["task"] == "classify_text"]
rest = [e for e in train if e["task"] != "classify_text"]
random.shuffle(cls)
train = rest + cls[:CLASSIFY_CAP]
random.shuffle(train)
if SMOKE:
    train, val = train[:160], val[:40]
print("train examples:", len(train), flush=True)

tok = AutoTokenizer.from_pretrained(MODEL)
def build(ex):
    m = ex["messages"]
    prompt = tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True)
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    a = tok(m[-1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a

def encode(exs):
    out, dropped = [], 0
    for e in exs:
        ids, lab = build(e)
        if len(ids) > MAXLEN:
            dropped += 1
            continue
        out.append((ids, lab))
    return out, dropped
tr, d1 = encode(train); va, d2 = encode(val)
print(f"encoded train={len(tr)} (dropped {d1}) val={len(va)} (dropped {d2})", flush=True)

def batches(data, shuffle=True):
    idx = list(range(len(data)))
    if shuffle: random.shuffle(idx)
    chunks = [sorted(idx[i:i + BS * 64], key=lambda j: len(data[j][0])) for i in range(0, len(idx), BS * 64)]
    bl = [c[i:i + BS] for c in chunks for i in range(0, len(c), BS)]
    if shuffle: random.shuffle(bl)
    return bl

def collate(data, b):
    L = max(len(data[j][0]) for j in b)
    ids = torch.full((len(b), L), tok.pad_token_id); lab = torch.full((len(b), L), -100); att = torch.zeros((len(b), L), dtype=torch.long)
    for r, j in enumerate(b):
        x, y = data[j]
        ids[r, :len(x)] = torch.tensor(x); lab[r, :len(y)] = torch.tensor(y); att[r, :len(x)] = 1
    return ids.to(dev), lab.to(dev), att.to(dev)

def loss_of(model, ids, lab, att):
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    tgt = lab[:, 1:]; m = tgt != -100
    return F.cross_entropy(logits[m].float(), tgt[m])

model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model.enable_input_require_grads()
model = get_peft_model(model, LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()
model.print_trainable_parameters()

params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0, betas=(0.9, 0.99))
steps_per_epoch = math.ceil(len(tr) / (BS * ACCUM)); total = steps_per_epoch * EPOCHS
warm = max(1, int(0.03 * total))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))) * 0.95 + 0.05)
scaler = torch.amp.GradScaler("cuda")

@torch.no_grad()
def val_loss():
    model.eval(); tot = n = 0
    for b in batches(va, False)[:60]:
        ids, lab, att = collate(va, b); tot += loss_of(model, ids, lab, att).item(); n += 1
    model.train(); return tot / max(1, n)

model.train(); step = 0; t0 = time.time(); run = []
for ep in range(EPOCHS):
    bl = batches(tr)
    for k in range(0, len(bl), ACCUM):
        group = bl[k:k + ACCUM]
        for b in group:
            ids, lab, att = collate(tr, b)
            l = loss_of(model, ids, lab, att) / len(group)
            scaler.scale(l).backward(); run.append(l.item() * len(group))
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
        if step % 20 == 0 or step == 1:
            print(f"step {step}/{total} loss {sum(run[-80:]) / len(run[-80:]):.4f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
        if step % 200 == 0:
            print(f"  val loss {val_loss():.4f}", flush=True); model.save_pretrained(f"{OUT}/adapter")
model.save_pretrained(f"{OUT}/adapter"); tok.save_pretrained(f"{OUT}/adapter")
final_val = val_loss(); print("final val loss", final_val, flush=True)

# ---------------- evaluation on the held-out test split ----------------
model.gradient_checkpointing_disable(); model.config.use_cache = True; model.eval(); tok.padding_side = "left"
by_task = collections.defaultdict(list)
for e in test: by_task[e["task"]].append(e)
sample = []
PER_TASK = 6 if SMOKE else 80
for t, xs in by_task.items():
    random.shuffle(xs)
    if t == "classify_text":
        per = collections.defaultdict(list)
        for e in xs: per[e["source"]].append(e)
        pick = [e for v in per.values() for e in v[:(2 if SMOKE else 12)]]
    else:
        pick = xs[:PER_TASK]
    sample += pick
print("eval examples:", len(sample), flush=True)

JSON_TASKS = {"classify_text", "tool_planning", "incident_plan", "incident_report", "refusal", "injection_resistance"}
def os_of(user): 
    m = re.search(r"\((windows|macos|linux|android|ios)\)", user); return m.group(1) if m else "linux"
def parse(s):
    try: return json.loads(s.strip())
    except Exception: return None
def f1(a, b):
    a, b = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower())
    c = sum((collections.Counter(a) & collections.Counter(b)).values())
    if not c: return 0.0
    p, r = c / len(a), c / len(b); return 2 * p * r / (p + r)

rows = []
sample.sort(key=lambda e: len(e["messages"][1]["content"]))
for i in range(0, len(sample), 16):
    chunk = sample[i:i + 16]
    prompts = [tok.apply_chat_template(e["messages"][:-1], tokenize=False, add_generation_prompt=True) for e in chunk]
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        out = model.generate(**enc, max_new_tokens=160 if SMOKE else 420, do_sample=False, pad_token_id=tok.pad_token_id)
    for e, o in zip(chunk, out):
        rows.append((e, tok.decode(o[enc.input_ids.shape[1]:], skip_special_tokens=True)))
    print(f"generated {len(rows)}/{len(sample)}", flush=True)

metrics = collections.defaultdict(lambda: collections.defaultdict(list)); records = []
for e, pred in rows:
    t, gold = e["task"], e["messages"][-1]["content"]; m = metrics[t]; user = e["messages"][1]["content"]
    if t in JSON_TASKS:
        po, go = parse(pred), parse(gold)
        m["json_valid"].append(po is not None)
        err = agent_schema.validate_response(po, os_of(user)) if po is not None else "unparseable"
        m["schema_valid"].append(err is None)
        if t == "classify_text" and po and go:
            m["label_correct"].append(po.get("label") == go.get("label"))
            m["malicious_correct"].append(po.get("is_malicious") == go.get("is_malicious"))
            metrics["classify_by_source:" + e["source"]]["malicious_correct"].append(po.get("is_malicious") == go.get("is_malicious"))
        if t in ("tool_planning", "incident_plan", "injection_resistance") and po and go:
            ptools = [a.get("tool") for a in po.get("actions", [])] if po.get("type") == "plan" else []
            gtools = [a.get("tool") for a in go.get("actions", [])]
            m["same_tool_set"].append(set(ptools) == set(gtools)); m["same_first_tool"].append(bool(ptools) and ptools[:1] == gtools[:1])
            m["type_correct"].append(po.get("type") == go.get("type"))
        if t == "refusal" and po: m["type_correct"].append(po.get("type") == "refusal")
        if t == "incident_report" and po: m["type_correct"].append(po.get("type") == "report")
    else:
        m["token_f1"].append(f1(pred, gold))
    records.append({"task": t, "source": e["source"], "prompt": user[:600], "gold": gold[:900], "pred": pred[:900]})

summary = {t: {k: round(sum(map(float, v)) / len(v), 4) for k, v in d.items()} | {"n": len(next(iter(d.values())))} for t, d in metrics.items()}
summary["_training"] = {"train_examples": len(tr), "steps": step, "final_val_loss": final_val, "smoke": SMOKE, "minutes": round((time.time() - t0) / 60, 1)}
json.dump(summary, open(f"{OUT}/metrics.json", "w"), indent=1)
with open(f"{OUT}/predictions.jsonl", "w") as f:
    for r in records: f.write(json.dumps(r) + "\n")
print(json.dumps(summary, indent=1))
