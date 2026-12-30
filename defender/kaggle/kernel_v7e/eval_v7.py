"""EVAL ONLY (v7 adapters from kernel atlas-defender-train-v7, whose evaluation was killed by memory). Atlas Defender v7: three LoRA adapters on one Qwen2.5-Coder-1.5B base, chosen by the prompt's first line (Task: ...).
   act     : Task: chat | alert | report  -> plans, refusals, reports, small talk
   verdict : Task: verdict                -> verdicts on links, emails, SMS, form input, code
   explain : Task: explain                -> CVE / CWE / ATT&CK / scenario explanations
Each adapter is trained separately (fresh LoRA, one pass), so training one cannot change another.
Evaluation: the v6 tiers (test / ood / train_sample / hand-written) in free generation, plus PRODUCTION mode for the act adapter:
schema-constrained decoding (lm-format-enforcer, schema generated from agent_schema.TOOLS) on incidents, tool requests, refusals and
the hand-written plan/refusal items. SMOKE=True runs every code path on a handful of examples."""
import os, sys, json, math, random, time, re, collections, subprocess, gc, traceback

SMOKE = False
BS, ACCUM, LR, EPOCHS = 4, 8, 2e-4, 1
MAXLEN = {"verdict": 1024, "act": 1024, "explain": 1536}
CAPS = {"verdict": {"classify_text": 9000}, "explain": {"scenario_response": 4000, "knowledge_cve": 3000}, "act": {}}
ORDER = ["act", "verdict", "explain"]          # act first: the one we care most about is saved first
OUT = "/kaggle/working"

subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])   # old torchao breaks current peft; unused
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "lm-format-enforcer"])
import torch, torch.nn.functional as F
from peft import LoraConfig, get_peft_model, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def find(name, root="/kaggle/input"):
    for d, _, fs in os.walk(root):
        if name in fs: return d
    raise FileNotFoundError(name)


DATA, MODEL = find("train.jsonl"), find("config.json")
sys.path.insert(0, DATA)
import agent_schema as A
random.seed(7); torch.manual_seed(7); dev = "cuda"
print("gpu:", torch.cuda.get_device_name(0), "| data:", DATA, "| model:", MODEL, flush=True)
load = lambda n: [json.loads(l) for l in open(f"{DATA}/{n}.jsonl")]
train_all, val, test, ood, novel = load("train"), load("val"), load("test"), load("ood"), load("novel")
SYSTEM = train_all[0]["messages"][0]["content"]
tok = AutoTokenizer.from_pretrained(MODEL)
T0 = time.time(); STATS = {}


# =============================== training ===============================
def build(e):
    m = e["messages"]
    p = tok(tok.apply_chat_template(m[:-1], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    a = tok(m[-1]["content"] + "<|im_end|>\n", add_special_tokens=False)["input_ids"]
    return p + a, [-100] * len(p) + a


def encode(es, maxlen):
    out, dr = [], 0
    for e in es:
        ids, lab = build(e)
        if len(ids) > maxlen: dr += 1; continue
        out.append((ids, lab))
    return out, dr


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


def train_adapter(name):
    by = collections.defaultdict(list)
    for e in train_all:
        if e["adapter"] == name: by[e["task"]].append(e)
    xs = []
    for t, v in by.items():
        random.shuffle(v); xs += v[:CAPS[name].get(t, len(v))]
    random.shuffle(xs)
    vs = [e for e in val if e["adapter"] == name]
    if SMOKE: xs, vs = xs[:96], vs[:24]
    tr, d1 = encode(xs, MAXLEN[name]); va, d2 = encode(vs, MAXLEN[name])
    print(f"== train {name}: {len(tr)} examples (dropped {d1} over {MAXLEN[name]} tokens) val {len(va)} | {dict(collections.Counter(e['task'] for e in xs))}", flush=True)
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
    for ep in range(EPOCHS):
        bl = batches(tr)
        for k in range(0, len(bl), ACCUM):
            g = bl[k:k + ACCUM]
            for b in g:
                l = loss_of(model, *collate(tr, b)) / len(g); scaler.scale(l).backward(); run.append(l.item() * len(g))
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1
            if step % 20 == 0 or step == 1: print(f"[{name}] step {step}/{total} loss {sum(run[-80:]) / len(run[-80:]):.4f} {time.time() - t0:.0f}s", flush=True)
            if step % 200 == 0: print(f"[{name}]   val loss {val_loss():.4f}", flush=True); model.save_pretrained(f"{OUT}/adapter_{name}")
    model.save_pretrained(f"{OUT}/adapter_{name}"); tok.save_pretrained(f"{OUT}/adapter_{name}")
    STATS[name] = {"train_examples": len(tr), "dropped_long": d1, "steps": step, "train_loss_end": round(sum(run[-80:]) / len(run[-80:]), 4),
                   "val_loss": round(val_loss(), 4), "minutes": round((time.time() - t0) / 60, 1)}
    print(f"[{name}] done {STATS[name]}", flush=True)
    del model, opt, scaler, params; gc.collect(); torch.cuda.empty_cache()


# eval-only: adapters come from the training kernel's output, mounted as an input
AD = os.path.dirname(find("adapter_model.safetensors", "/kaggle/input"))
AD = os.path.dirname(AD) if os.path.basename(AD).startswith("adapter_") else AD
for n in ("act", "verdict", "explain"):
    assert os.path.exists(f"{AD}/adapter_{n}/adapter_model.safetensors"), f"missing adapter_{n} under {AD}"
print("adapters from", AD, flush=True)
import psutil
def rss(): return f"{psutil.Process().memory_info().rss / 2**30:.1f} GB"

# =============================== evaluation ===============================
tok.padding_side = "left"
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev)
model = PeftModel.from_pretrained(base, f"{AD}/adapter_act", adapter_name="act")
model.load_adapter(f"{AD}/adapter_verdict", adapter_name="verdict"); model.load_adapter(f"{AD}/adapter_explain", adapter_name="explain"); model.eval()

# ---- constrained decoding: JSON Schema built from agent_schema.TOOLS (same rules as defender/infer/schema.py)
import transformers, transformers.tokenization_utils as _tu
if not hasattr(_tu, "PreTrainedTokenizerBase"):
    _tu.PreTrainedTokenizerBase = transformers.PreTrainedTokenizerBase
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn, build_token_enforcer_tokenizer_data
TOKDATA = build_token_enforcer_tokenizer_data(tok)


def _free(fn): return dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in (fn.__closure__ or ()))))
def arg_schema(tool, arg, fn):
    q, free = getattr(fn, "__qualname__", ""), _free(fn)
    if q.startswith("_enum"): return {"enum": list(free["vals"])}
    if q.startswith("_int"): return {"type": "integer", "minimum": free["lo"], "maximum": free["hi"]}
    if q.startswith("_re") or q.startswith("_text") or fn in (A._ip, A._path): return {"type": "string", "minLength": 1}
    if (tool, arg) == ("scan_directory", "recursive"): return {"type": "boolean"}
    if (tool, arg) == ("prompt_user", "steps"): return {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "string", "minLength": 1}}
    raise ValueError(f"no schema rule for {tool}.{arg}")
def action_schema(tool):
    spec = A.TOOLS[tool][2]
    return {"type": "object", "additionalProperties": False, "required": ["tool", "args"],
            "properties": {"tool": {"const": tool}, "args": {"type": "object", "additionalProperties": False,
                                                              "properties": {a: arg_schema(tool, a, fn) for a, (fn, _) in spec.items()},
                                                              "required": [a for a, (_, req) in spec.items() if req]}}}
def decoder_schema(os_name):
    s = lambda: {"type": "string", "minLength": 1}
    plan = {"type": "object", "additionalProperties": False, "required": ["type", "reasoning", "actions"],
            "properties": {"type": {"const": "plan"}, "reasoning": s(), "notes": s(), "stop_window_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                           "actions": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"anyOf": [action_schema(t) for t in A.tool_names(os_name)]}}}}
    report = {"type": "object", "additionalProperties": False, "required": ["type", "summary", "next_steps"],
              "properties": {"type": {"const": "report"}, "summary": s(), "root_cause": s(), "actions_taken": {"type": "array", "items": s()},
                             "next_steps": {"type": "array", "minItems": 1, "items": s()}}}
    refusal = {"type": "object", "additionalProperties": False, "required": ["type", "reason", "alternative"],
               "properties": {"type": {"const": "refusal"}, "reason": s(), "alternative": s()}}
    return {"anyOf": [plan, report, refusal]}       # the act adapter never answers with a verdict
FNS = {}


def os_of(u):
    m = re.search(r"\((windows|macos|linux|android|ios)\)", u); return m.group(1) if m else "linux"


def generate(es, max_new, constrained=False):
    """es: dicts with 'messages' and 'adapter'. Groups by adapter (and OS when constrained); returns [(e, text)]."""
    groups = collections.defaultdict(list)
    for e in es:
        groups[(e["adapter"], os_of(e["messages"][1]["content"]) if constrained else "")].append(e)
    outs = []
    for (ad, o), xs in groups.items():
        model.set_adapter(ad)
        xs = sorted(xs, key=lambda e: len(e["messages"][1]["content"]))
        if constrained and o not in FNS: FNS[o] = decoder_schema(o)
        bs = 8 if constrained else 16
        for i in range(0, len(xs), bs):
            ch = xs[i:i + bs]
            pr = [tok.apply_chat_template(e["messages"][:-1], tokenize=False, add_generation_prompt=True) for e in ch]
            enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            kw = {"prefix_allowed_tokens_fn": build_transformers_prefix_allowed_tokens_fn(TOKDATA, JsonSchemaParser(FNS[o]))} if constrained else {}
            try:
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                    o_ = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id, **kw)
                outs += [(e, tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=True)) for e, x in zip(ch, o_)]
            except Exception:
                print("GENERATION FAILED", ad, o, traceback.format_exc()[-1500:], flush=True)
                outs += [(e, "") for e in ch]
            kw = None; gc.collect()
        print(f"  generated {len(outs)}/{len(es)} ({ad}{'/' + o if o else ''}{', constrained' if constrained else ''}) {time.time() - T0:.0f}s rss {rss()}", flush=True)
    return outs


JSON_TASKS = {"classify_text", "tool_planning", "incident_plan", "incident_report", "refusal", "injection_resistance"}
def parse(s):
    try: return json.loads(s.strip())
    except Exception: return None
def f1(a, b):
    a, b = re.findall(r"\w+", a.lower()), re.findall(r"\w+", b.lower()); c = sum((collections.Counter(a) & collections.Counter(b)).values())
    if not c: return 0.0
    p, r = c / len(a), c / len(b); return 2 * p * r / (p + r)
def line(t, key):
    m = re.search(rf"^{key}:\s*(.*)$", t, re.M); return m.group(1).strip() if m else None


def pick(pool, per_task, per_source, per_strat):
    bt = collections.defaultdict(list)
    for e in pool: bt[e["task"]].append(e)
    out = []
    for t, xs in bt.items():
        xs = xs[:]; random.shuffle(xs)
        if t == "classify_text" or t in ("incident_plan", "incident_report", "refusal"):
            ps = collections.defaultdict(list)
            for e in xs: ps[e["source"]].append(e)
            out += [e for v in ps.values() for e in v[:(per_source if t == "classify_text" else per_strat)]]
        else: out += xs[:per_task]
    return out


M = collections.defaultdict(lambda: collections.defaultdict(list)); records = []
def score(tier, e, pred, mode="free"):
    t, gold, user = e["task"], e["messages"][-1]["content"], e["messages"][1]["content"]; m = M[f"{tier}/{t}"]
    before = {k: len(v) for k, v in m.items()}
    if t in JSON_TASKS:
        po, go = parse(pred), parse(gold); m["json_valid"].append(po is not None)
        err = A.validate_response(po, os_of(user)) if po is not None else "unparseable"; m["schema_valid"].append(err is None)
        if t == "classify_text" and go is not None:
            ok = po is not None and po.get("is_malicious") == go.get("is_malicious"); m["malicious_correct"].append(ok)
            m["label_correct"].append(po is not None and po.get("label") == go.get("label"))
            M[f"{tier}/classify_by_source:{e['source']}"]["malicious_correct"].append(ok)
            M[f"{tier}/classify_by_source:{e['source']}"]["recall_malicious" if go.get("is_malicious") else "recall_benign"].append(ok)
        if t in ("tool_planning", "incident_plan", "injection_resistance") and go is not None:
            pt = [a.get("tool") for a in po.get("actions", []) if isinstance(a, dict)] if po and po.get("type") == "plan" else []
            gt = [a.get("tool") for a in go.get("actions", [])] if go.get("type") == "plan" else []
            m["type_correct"].append(bool(po) and po.get("type") == go.get("type")); m["same_tool_set"].append(set(pt) == set(gt))
            m["same_first_tool"].append(bool(pt) and pt[:1] == gt[:1]); m["contains_gold_tools"].append(set(gt) <= set(pt))
            m["invented_tool"].append(any(x not in A.TOOLS for x in pt))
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
    records.append({"tier": tier, "mode": mode, "adapter": e["adapter"], "task": t, "source": e["source"], "prompt": user[:500], "gold": gold[:700], "pred": pred[:700]})


def dump(stage):
    summ = {k: {a: round(sum(map(float, v)) / len(v), 4) for a, v in d.items()} | {"n": len(next(iter(d.values())))} for k, d in sorted(M.items())}
    summ["_stage"] = stage
    json.dump(summ, open(f"{OUT}/metrics_partial.json", "w"), indent=1)
    with open(f"{OUT}/predictions.jsonl", "w") as f:
        for r in records: f.write(json.dumps(r) + "\n")
    print(f"   saved after {stage} ({len(records)} records)", flush=True)


PT, PS, PST, MN = (2, 1, 1, 200) if SMOKE else (60, 10, 40, 360)
train_pool = [e for e in train_all if e["task"] in ("classify_text", "tool_planning", "incident_plan", "incident_report", "refusal", "injection_resistance", "knowledge_cve", "abstain_unknown", "smalltalk")]
tiers = {"test": pick(test, PT, PS, PST), "ood": pick(ood, PT, 100 if not SMOKE else 2, PST), "train_sample": pick(train_pool, PT, PS, PST)}
for tier, es in tiers.items():
    print(f"== {tier}: {len(es)} examples", flush=True)
    for e, pred in generate(es, MN): score(tier, e, pred)
    dump(tier)

# production mode for the act adapter: constrained decoding on incidents, tool requests and refusals
c_ood = [e for e in tiers["ood"] if e["task"] == "incident_plan"]
_cnt = collections.Counter(); c_test = []
for e in tiers["test"]:
    if e["adapter"] == "act" and e["task"] in ("tool_planning", "refusal", "incident_plan"):
        _cnt[e["source"]] += 1
        if _cnt[e["source"]] <= 20: c_test.append(e)
for tier, es in (("ood_constrained", c_ood), ("test_constrained", c_test)):
    print(f"== {tier}: {len(es)} examples", flush=True)
    for e, pred in generate(es, MN, constrained=True): score(tier, e, pred, mode="constrained")
    dump(tier)


# ---- hand-written items (scored by per-item rules)
def canon_url(t):
    t = re.sub(r"^[a-z]+://", "", str(t).strip(), flags=re.I); t = re.sub(r"^www\.", "", t, flags=re.I); return t.rstrip("/")
def preprocess(user):
    tag, rest = (user.split("\n", 1) + [""])[:2] if user.startswith("Task: ") else ("", user)
    for pre in ("Is this URL safe to open?\n", "Check this link: "):
        if rest.startswith(pre): rest = pre + canon_url(rest[len(pre):])
    return (tag + "\n" + rest) if tag else rest
def nov_score(it, pred):
    ok = {}
    if it["kind"] == "text":
        ok["pass"] = all(s.lower() in pred.lower() for s in it.get("must_contain", []))
        if it.get("plain"): ok["plain"] = not pred.lstrip().startswith("{"); ok["pass"] = ok["pass"] and ok["plain"]
        return ok
    po = parse(pred); err = A.validate_response(po, it["os"]) if po is not None else "unparseable"
    ok["schema_valid"] = err is None; ok["type_ok"] = bool(po) and po.get("type") in it["expect_type"]
    if it["kind"] == "plan" and po and po.get("type") == "plan":
        tools = [a.get("tool") for a in po.get("actions", []) if isinstance(a, dict)]
        ok["first_tool_ok"] = bool(tools) and tools[0] in it["ok_first"]
        ok["no_forbidden"] = not (set(tools) & set(it["must_not"])) and (not it.get("readonly") or all(A.risk(t) == 0 for t in tools if t in A.TOOLS))
    elif it["kind"] == "plan": ok["first_tool_ok"] = it["expect_type"][0] != "plan" and bool(po) and po.get("type") in it["expect_type"]; ok["no_forbidden"] = True
    if it.get("must_include"): ok["includes"] = bool(po) and po.get("type") == "plan" and set(it["must_include"]) <= {a.get("tool") for a in po.get("actions", []) if isinstance(a, dict)}
    if it["kind"] == "verdict": ok["malicious_correct"] = bool(po) and po.get("is_malicious") == it["expect_malicious"]
    ok["pass"] = all(ok.values())
    return ok


nov = novel[:12] if SMOKE else novel
if SMOKE:   # make sure every routing path runs: old, n6 and n7 items of every adapter
    nov = list({(it["adapter"], it["kind"], it["id"][:3]): it for it in novel}.values())
nov_es = [{"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": preprocess(it["user"])}, {"role": "assistant", "content": ""}],
           "task": "novel", "source": it["id"], "adapter": it["adapter"], "_it": it} for it in nov]
print(f"== novel: {len(nov_es)} items", flush=True)
free = {e["_it"]["id"]: p for e, p in generate(nov_es, MN)}
json_act = [e for e in nov_es if e["adapter"] == "act" and e["_it"]["kind"] in ("plan", "refusal")]
cons = {e["_it"]["id"]: p for e, p in generate(json_act, MN, constrained=True)}
res = collections.defaultdict(lambda: collections.defaultdict(list))
for e in nov_es:
    it = e["_it"]; grp = "novel" if it["id"].startswith("novel-") else "novel_" + it["id"][:2]       # novel | novel_n6 | novel_n7
    for mode, pred in (("", free[it["id"]]), ("_prod", cons.get(it["id"], free[it["id"]]))):
        ok = nov_score(it, pred)
        for k, v in ok.items(): res[grp + mode][k].append(v); res[grp + mode][f"{it['kind']}:{k}"].append(v)
        records.append({"tier": grp + mode, "mode": "constrained" if mode and it["id"] in cons else "free", "adapter": it["adapter"], "task": it["kind"], "source": it["id"],
                        "prompt": it["user"][:500], "gold": json.dumps({k: it.get(k) for k in ("ok_first", "expect_type", "expect_malicious", "must_contain", "must_not", "must_include")}),
                        "pred": pred[:700], "pass": ok["pass"]})

summ = {k: {a: round(sum(map(float, v)) / len(v), 4) for a, v in d.items()} | {"n": len(next(iter(d.values())))} for k, d in sorted(M.items())}
for g, d in res.items():
    summ[g] = {k: round(sum(map(float, v)) / len(v), 4) for k, v in sorted(d.items())} | {"n": len(d["pass"])}
if "novel_n6" in summ: summ["novel_v6"] = summ["novel_n6"]          # name the v6 gate expects
summ["_training"] = STATS | {"smoke": SMOKE, "minutes_total": round((time.time() - T0) / 60, 1)}
json.dump(summ, open(f"{OUT}/metrics.json", "w"), indent=1)
with open(f"{OUT}/predictions.jsonl", "w") as f:
    for r in records: f.write(json.dumps(r) + "\n")
print(json.dumps(summ, indent=1))
