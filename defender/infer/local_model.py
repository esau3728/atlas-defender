"""Run Atlas Defender's model on this machine (Apple GPU through PyTorch MPS when available, else CPU).

Base: Qwen2.5-Coder-1.5B-Instruct in defender/models/qwen2.5-coder-1.5b-instruct (downloaded from Kaggle).
Adapters: v7 act / verdict / explain (defender/kaggle/adapters_v7, the fp16 copies used for the Kaggle evaluation),
or v5 for the act role (defender/kaggle/adapters_v35/adapter_v5; v5 was trained without the "Task:" line).

Output: the first token is generated freely. If the answer starts with "{" it is regenerated under the light
decoding constraint (defender/infer/schema.decoder_schema: answer type, allowlisted tools for this OS, enum and integer
arguments). The full production schema is too slow to enforce token by token (about 20 s per token on an M3), so
argument formats are checked afterwards by the validator and refusal texts by refusal_texts.snap() in the pipeline.
Otherwise it is a plain-text answer (small talk, explanations). The explain adapter always answers in text.
"""
import json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..")
sys.path.insert(0, D); sys.path.insert(0, HERE)
MODEL_DIR = os.path.join(D, "models", "qwen2.5-coder-1.5b-instruct")
ADAPTERS = {"v7": {n: os.path.join(D, "kaggle", "adapters_v7", f"adapter_{n}") for n in ("act", "verdict", "explain")},
            "v5": os.path.join(D, "kaggle", "adapters_v35", "adapter_v5")}


def find_base(root=MODEL_DIR):
    for d, _, fs in os.walk(root):
        if "config.json" in fs and any(f.endswith(".safetensors") for f in fs): return d
    return None


def available():
    return find_base() is not None and all(os.path.exists(os.path.join(p, "adapter_model.safetensors")) for p in ADAPTERS["v7"].values())


class LocalModel:
    def __init__(self, act="v7", verbose=True):
        import torch, transformers
        import transformers.tokenization_utils as _tu
        if not hasattr(_tu, "PreTrainedTokenizerBase"): _tu.PreTrainedTokenizerBase = transformers.PreTrainedTokenizerBase
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn, build_token_enforcer_tokenizer_data
        from schema import decoder_schema
        self.torch, self.JsonSchemaParser, self.prefix_fn, self.decoder_schema = torch, JsonSchemaParser, build_transformers_prefix_allowed_tokens_fn, decoder_schema
        t0 = time.time()
        base_dir = find_base()
        if not base_dir: raise FileNotFoundError(f"no base model under {MODEL_DIR}")
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if self.dev == "mps" else torch.float32
        self.tok = AutoTokenizer.from_pretrained(base_dir)
        base = AutoModelForCausalLM.from_pretrained(base_dir, dtype=dtype).to(self.dev)
        a = ADAPTERS["v7"]
        self.model = PeftModel.from_pretrained(base, a["verdict"], adapter_name="verdict")
        self.model.load_adapter(a["explain"], adapter_name="explain")
        self.act = act
        if act == "v5": self.model.load_adapter(ADAPTERS["v5"], adapter_name="act")
        else: self.model.load_adapter(a["act"], adapter_name="act")
        self.model.eval()
        self.system = json.loads(open(os.path.join(D, "data", "train_v7", "train.jsonl")).readline())["messages"][0]["content"]
        self.tokdata = build_token_enforcer_tokenizer_data(self.tok)
        self.schemas = {}
        if verbose: print(f"[local model ready on {self.dev} in {time.time() - t0:.0f}s; act adapter: {act}]", flush=True)

    def _enc(self, user):
        p = self.tok.apply_chat_template([{"role": "system", "content": self.system}, {"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True)
        return self.tok(p, return_tensors="pt", add_special_tokens=False).to(self.dev)

    def _gen(self, enc, max_new, prefix_fn=None):
        kw = {"prefix_allowed_tokens_fn": prefix_fn} if prefix_fn else {}
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=self.tok.eos_token_id, **kw)
        return self.tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)

    def answer(self, prompt, adapter, os_name="linux", max_new=400):
        """prompt: the full user text, starting with 'Task: ...'. Returns (text, mode)."""
        user = prompt
        if adapter == "act" and self.act == "v5": user = re.sub(r"^Task: \w+\n", "", prompt)   # v5 never saw the Task line
        self.model.set_adapter(adapter)
        enc = self._enc(user)
        if adapter == "explain":
            return self._gen(enc, max_new), "free text"
        first = self._gen(enc, 1)
        if not first.lstrip().startswith("{"):
            return self._gen(enc, max_new), "free text"
        key = (os_name, "verdict" if adapter == "verdict" else "act")
        if key not in self.schemas: self.schemas[key] = self.decoder_schema(*key)
        fn = self.prefix_fn(self.tokdata, self.JsonSchemaParser(self.schemas[key]))   # fresh per answer: no memory growth
        return self._gen(enc, max_new, fn), "constrained"


if __name__ == "__main__":
    m = LocalModel()
    for p in sys.argv[1:] or ["Task: chat\nDevice: Ubuntu 22.04 (linux)\nhello, how are you?"]:
        t = time.time(); txt, mode = m.answer(p, "act")
        print(f"[{mode}, {time.time() - t:.1f}s] {txt}")
