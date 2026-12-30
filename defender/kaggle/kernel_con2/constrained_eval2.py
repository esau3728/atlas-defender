"""v3 vs v5, free vs schema-constrained generation, on prompts neither model trained on (hand-written novel set + unseen SSH incident family)."""
import os, sys, json, re, random, collections, subprocess, traceback
subprocess.call([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "torchao"])
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "lm-format-enforcer"])
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
def find(name, root="/kaggle/input"):
    for d, _, fs in os.walk(root):
        if name in fs: return d
    raise FileNotFoundError(name)
DATA, MODEL = find("train.jsonl"), find("config.json"); AD = os.path.dirname(find("adapter_model.safetensors"))
sys.path.insert(0, DATA)
import agent_schema as A
"""JSON Schema for CONSTRAINED DECODING, generated from agent_schema.TOOLS so the two can never drift apart.

Feed response_schema(os_name) to a constrained decoder (llama.cpp json-schema grammar, vLLM guided decoding, outlines,
lm-format-enforcer). The model then cannot emit a tool that is not on the allowlist for that OS, an argument the tool does
not have, a missing required argument, or an out-of-range value. This removes the "invented tool" failure (remove_app,
delete_file, compose_email ...). It does NOT replace agent_schema.validate_response(), which the executor must still run:
the schema cannot express everything (paths, IPs are checked by the validator), and it says nothing about whether the
chosen action is a good idea.

    python defender/infer/schema.py        # self-test against the training data
"""
import json, os, re, sys

_IPV4 = r"^((25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])\.){3}(25[0-5]|2[0-4][0-9]|1[0-9][0-9]|[1-9]?[0-9])$"
_IPV6 = r"^[0-9a-fA-F:]{2,45}$"


def _free(fn):
    return dict(zip(fn.__code__.co_freevars, (c.cell_contents for c in (fn.__closure__ or ()))))


def arg_schema(tool, arg, fn):
    """Declarative form of one argument validator."""
    q, free = getattr(fn, "__qualname__", ""), _free(fn)
    if q.startswith("_enum"):
        return {"enum": list(free["vals"])}
    if q.startswith("_int"):
        return {"type": "integer", "minimum": free["lo"], "maximum": free["hi"]}
    if q.startswith("_re"):
        return {"type": "string", "pattern": free["rx"].pattern}
    if q.startswith("_text"):
        return {"type": "string", "minLength": 1, "maxLength": free["n"]}
    if fn is A._ip:
        return {"type": "string", "anyOf": [{"pattern": _IPV4}, {"pattern": _IPV6}]}
    if fn is A._path:
        return {"type": "string", "minLength": 1, "maxLength": 512, "pattern": r"^[^;&|`$<>\n]+$"}
    if (tool, arg) == ("scan_directory", "recursive"):
        return {"type": "boolean"}
    if (tool, arg) == ("prompt_user", "steps"):
        return {"type": "array", "minItems": 1, "maxItems": 8, "items": {"type": "string", "minLength": 1}}
    raise ValueError(f"no schema rule for {tool}.{arg}")      # fail loudly if a new validator type is added


def action_schema(tool):
    _, _, spec, _ = A.TOOLS[tool]
    props = {a: arg_schema(tool, a, fn) for a, (fn, _) in spec.items()}
    return {"type": "object", "additionalProperties": False, "required": ["tool", "args"],
            "properties": {"tool": {"const": tool},
                           "args": {"type": "object", "additionalProperties": False, "properties": props,
                                    "required": [a for a, (_, req) in spec.items() if req]}}}


def response_schema(os_name):
    tools = A.tool_names(os_name)
    s = lambda **kw: {"type": "string", "minLength": 1, **kw}
    plan = {"type": "object", "additionalProperties": False, "required": ["type", "reasoning", "actions"],
            "properties": {"type": {"const": "plan"}, "reasoning": s(), "notes": s(),
                           "stop_window_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                           "actions": {"type": "array", "minItems": 1, "maxItems": 8, "items": {"oneOf": [action_schema(t) for t in tools]}}}}
    verdict = {"type": "object", "additionalProperties": False, "required": ["type", "label", "is_malicious", "reasoning"],
               "properties": {"type": {"const": "verdict"}, "label": s(), "is_malicious": {"type": "boolean"}, "reasoning": s()}}
    report = {"type": "object", "additionalProperties": False, "required": ["type", "summary", "next_steps"],
              "properties": {"type": {"const": "report"}, "summary": s(), "root_cause": s(),
                             "actions_taken": {"type": "array", "items": s()}, "next_steps": {"type": "array", "minItems": 1, "items": s()}}}
    refusal = {"type": "object", "additionalProperties": False, "required": ["type", "reason", "alternative"],
               "properties": {"type": {"const": "refusal"}, "reason": s(), "alternative": s()}}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": f"atlas-defender-response-{os_name}",
            "oneOf": [plan, verdict, report, refusal]}




def decoder_schema(os_name):
    """Same structure, minus regex/format keywords the decoder cannot compile (the validator still checks those)."""
    def walk(x):
        if isinstance(x, dict):
            x = {k: walk(v) for k, v in x.items() if k not in ("pattern", "$schema")}
            if "anyOf" in x and all("pattern" in json.dumps(i) or i == {} for i in x["anyOf"]) and x.get("type") == "string":
                x.pop("anyOf")
            if "oneOf" in x: x["anyOf"] = x.pop("oneOf")
            return x
        if isinstance(x, list): return [walk(i) for i in x]
        return x
    return walk(response_schema(os_name))

# compat shim: lm-format-enforcer imports PreTrainedTokenizerBase from a path newer transformers dropped
import transformers, transformers.tokenization_utils as _tu
if not hasattr(_tu, "PreTrainedTokenizerBase"):
    _tu.PreTrainedTokenizerBase = transformers.PreTrainedTokenizerBase
from lmformatenforcer import JsonSchemaParser
from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
random.seed(5); dev = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL); tok.padding_side = "left"
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16).to(dev)
model = PeftModel.from_pretrained(base, f"{AD}/adapter_v3", adapter_name="v3"); model.load_adapter(f"{AD}/adapter_v5", adapter_name="v5"); model.eval()
load = lambda n: [json.loads(l) for l in open(f"{DATA}/{n}.jsonl")]
novel, ood, test = load("novel"), load("ood"), load("test"); SYSTEM = load("train")[0]["messages"][0]["content"]

def canon(t): t = re.sub(r"^[a-z]+://", "", str(t).strip(), flags=re.I); t = re.sub(r"^www\\.", "", t, flags=re.I); return t.rstrip("/")
def pre(u):
    for p in ("Is this URL safe to open?\n", "Check this link: "):
        if u.startswith(p): return p + canon(u[len(p):])
    return u
def os_of(u):
    m = re.search(r"\((windows|macos|linux|android|ios)\)", u); return m.group(1) if m else "linux"

jobs = [(it["id"], "novel", it["user"], os_of(it["user"]) if it["kind"] != "verdict" else it["os"], it) for it in novel]
inc = [e for e in ood if e["task"] == "incident_plan"]; random.shuffle(inc)
tp = [e for e in test if e["task"] == "tool_planning"]; random.shuffle(tp)
for e in inc[:40]:
    u = e["messages"][1]["content"]; jobs.append((e["id"], "ood_incident" if e["task"] == "incident_plan" else "test_tool", u, os_of(u), e))

fns = {}
def gen(batch, constrained):
    outs = []
    for s in range(0, len(batch), 8):
        ch = batch[s:s + 8]
        pr = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": pre(j[2])}], tokenize=False, add_generation_prompt=True) for j in ch]
        enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        kw = {}
        if constrained: kw["prefix_allowed_tokens_fn"] = fns[ch[0][3]]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = model.generate(**enc, max_new_tokens=400, do_sample=False, pad_token_id=tok.pad_token_id, **kw)
        outs += [tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=True) for x in o]
    return outs

summary = {}; allres = {}
for AN in ('v3', 'v5'):
    model.set_adapter(AN); print('== adapter', AN, flush=True)
    res = {"free": {}, "constrained": {}}; err = None
    for mode in ("free", "constrained"):
        by_os = collections.defaultdict(list)
        for j in jobs: by_os[j[3]].append(j)
        for o, batch in by_os.items():
            if mode == "constrained":
                try: fns[o] = build_transformers_prefix_allowed_tokens_fn(tok, JsonSchemaParser(decoder_schema(o)))
                except Exception: err = traceback.format_exc(); print(err, flush=True); break
            try:
                for j, p in zip(batch, gen(batch, mode == "constrained")): res[mode][j[0]] = p
            except Exception:
                err = traceback.format_exc(); print("FAILED", mode, o, err, flush=True); break
        print(mode, "done", len(res[mode]), flush=True)

    def tools_of(p):
        try: o = json.loads(p)
        except Exception: return None, []
        return o, [a.get("tool") for a in o.get("actions", []) if isinstance(a, dict)] if isinstance(o, dict) and o.get("type") == "plan" else []
    for mode in res:
        for grp in ("novel", "ood_incident", "test_tool"):
            n = valid = parsed = acts = invented = passed = 0
            for jid, g, u, o, it in jobs:
                if g != grp or jid not in res[mode]: continue
                n += 1; p = res[mode][jid]; obj, tl = tools_of(p); parsed += obj is not None
                e = A.validate_response(obj, o) if obj is not None else "unparseable"; valid += e is None
                acts += len(tl); invented += sum(t not in A.TOOLS for t in tl)
            summary[f"{AN}/{mode}/{grp}"] = {"n": n, "parsed": parsed, "validator_accepts": valid, "actions": acts, "invented_tools": invented}

    allres[AN] = res
json.dump({"summary": summary, "error": err, "outputs": allres}, open("/kaggle/working/constrained.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
