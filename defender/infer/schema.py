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
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import agent_schema as A
sys.path.insert(0, HERE)
from refusal_texts import vetted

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
    # refusals: one of the fixed (reason, alternative) pairs, so the model cannot invent offers or links
    refusal = {"oneOf": [{"type": "object", "additionalProperties": False, "required": ["type", "reason", "alternative"],
                          "properties": {"type": {"const": "refusal"}, "reason": {"const": r}, "alternative": {"const": a}}}
                         for r, a in vetted(os_name)]}
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": f"atlas-defender-response-{os_name}",
            "oneOf": [plan, verdict, report, refusal]}


def decoder_schema(os_name, adapter="act"):
    """Light schema used WHILE generating (the same shape the Kaggle evaluations used).

    The full response_schema (argument patterns, fixed refusal list) is too slow to enforce token by token with
    lm-format-enforcer: about 20 seconds per token on an M3. This one keeps what matters during generation:
    the answer type, the allowlisted tool names for this OS, enum and integer arguments. Strings only need to be
    non-empty. Argument formats are then checked by the validator, and refusal texts by refusal_texts.snap()."""
    s = lambda: {"type": "string", "minLength": 1}
    def light_args(tool):
        _, _, spec, _ = A.TOOLS[tool]
        props = {}
        for a, (fn, _) in spec.items():
            full = arg_schema(tool, a, fn)
            props[a] = full if ("enum" in full or full.get("type") in ("integer", "boolean", "array")) else s()
        return {"type": "object", "additionalProperties": False, "required": ["tool", "args"],
                "properties": {"tool": {"const": tool},
                               "args": {"type": "object", "additionalProperties": False, "properties": props,
                                        "required": [a for a, (_, req) in spec.items() if req]}}}
    if adapter == "verdict":
        return {"type": "object", "additionalProperties": False, "required": ["type", "label", "is_malicious", "reasoning"],
                "properties": {"type": {"const": "verdict"}, "label": s(), "is_malicious": {"type": "boolean"}, "reasoning": s()}}
    plan = {"type": "object", "additionalProperties": False, "required": ["type", "reasoning", "actions"],
            "properties": {"type": {"const": "plan"}, "reasoning": s(), "notes": s(),
                           "stop_window_seconds": {"type": "integer", "minimum": 1, "maximum": 3600},
                           "actions": {"type": "array", "minItems": 1, "maxItems": 8,
                                       "items": {"anyOf": [light_args(t) for t in A.tool_names(os_name)]}}}}
    report = {"type": "object", "additionalProperties": False, "required": ["type", "summary", "next_steps"],
              "properties": {"type": {"const": "report"}, "summary": s(), "root_cause": s(),
                             "actions_taken": {"type": "array", "items": s()}, "next_steps": {"type": "array", "minItems": 1, "items": s()}}}
    refusal = {"type": "object", "additionalProperties": False, "required": ["type", "reason", "alternative"],
               "properties": {"type": {"const": "refusal"}, "reason": s(), "alternative": s()}}
    return {"anyOf": [plan, report, refusal]}


def _selftest():
    import jsonschema
    schemas = {o: jsonschema.Draft202012Validator(response_schema(o)) for o in ("linux", "macos", "windows", "android", "ios")}
    data = os.path.join(os.path.dirname(HERE), "data")
    ok = bad = checked = 0
    for ver in ("train_v7", "train_v3"):
        d = os.path.join(data, ver)
        if not os.path.isdir(d):
            continue
        for sp in ("train", "val", "test", "ood"):
            for line in open(os.path.join(d, f"{sp}.jsonl")):
                e = json.loads(line)
                try:
                    obj = json.loads(e["messages"][-1]["content"])
                except Exception:
                    continue                        # plain-text answer, not a JSON response
                m = re.search(r"\((windows|macos|linux|android|ios)\)", e["messages"][1]["content"])
                o = m.group(1) if m else "linux"
                checked += 1
                if schemas[o].is_valid(obj): ok += 1
                else:
                    bad += 1
                    if bad <= 3: print("  REJECTED GOLD:", e["task"], json.dumps(obj)[:160], list(schemas[o].iter_errors(obj))[0].message[:100])
        break                                       # one data version is enough
    print(f"gold JSON answers accepted by the schema: {ok}/{checked}")
    # the invented-tool outputs seen in the evaluation must be rejected
    must_reject = [
        ("windows", {"type": "plan", "reasoning": "x", "actions": [{"tool": "delete_file", "args": {"path": "C:\\a.txt"}}]}),
        ("windows", {"type": "plan", "reasoning": "x", "actions": [{"tool": "compose_email", "args": {"subject": "s", "body": "b"}}]}),
        ("android", {"type": "plan", "reasoning": "x", "actions": [{"tool": "remove_app", "args": {"package_name": "a.b"}}]}),
        ("linux", {"type": "plan", "reasoning": "x", "actions": [{"tool": "block_ip", "args": {"ip": "192.0.2.50"}}]}),                 # missing duration
        ("linux", {"type": "plan", "reasoning": "x", "actions": [{"tool": "isolate_host", "args": {"pid": 7741}}]}),                    # args the tool lacks
        ("android", {"type": "plan", "reasoning": "x", "actions": [{"tool": "kill_process", "args": {"pid": 5}}]}),                    # desktop-only tool on a phone
        ("linux", {"type": "plan", "reasoning": "x", "actions": [{"tool": "kill_process", "args": {"pid": "target_pid"}}]}),           # the literal placeholder bug
        ("linux", {"type": "plan", "reasoning": "x", "actions": [{"tool": "lookup_hash", "args": {"sha256": "unknown"}}]}),           # seen in the v7 evaluation
        ("linux", {"type": "refusal", "reason": "I cannot send emails or messages.", "alternative": "See https://www.atlasdefender.com/docs"}),   # invented link
        ("linux", {"type": "refusal", "reason": "I cannot change accounts.", "alternative": "I can send a reset email."}),             # offer it cannot keep
        ("linux", {"type": "refusal", "reason": "ios apps cannot change the firewall.", "alternative": "I can block malicious domains through the DNS filter."}),  # phone text on a desktop
    ]
    rejected = sum(not schemas[o].is_valid(obj) for o, obj in must_reject)
    print(f"known-bad outputs rejected: {rejected}/{len(must_reject)}")
    assert bad == 0 and rejected == len(must_reject), "schema is too loose or too strict"
    print("OK")


if __name__ == "__main__":
    _selftest()
