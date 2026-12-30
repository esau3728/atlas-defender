# Atlas Defender: a defensive security assistant (learning project)

Atlas Defender turns a security request ("block this IP for 3 days", "is this file safe to open?", an alert
from a scanner) into a plan of tool calls taken from a fixed allowlist, and reports exactly what would
happen. The model never gets a shell. In this version nothing is executed: the pipeline is a dry run, apart
from a set of read-only checks.

## Status: an educational project

Atlas Defender is a learning project, not a product. Please do not use it in production or to protect real systems: it is a dry run, its guards have known gaps, and every plan must be checked by a person. The code is provided as is, without warranty (MIT licence, see [LICENSE](LICENSE)).

Fellow learners and professionals are welcome to improve it: see [CONTRIBUTING.md](CONTRIBUTING.md).

## How it works

`request -> task routing -> rule layer -> model -> guards -> validator -> policy -> dry-run report + audit log`

- **Allowlist** (`defender/agent_schema.py`): every tool the model may name, with argument types, platforms
  and a risk class: 0 read-only, 1 reversible (runs automatically, can be stopped), 2 disruptive (runs only
  after a stop window, so the user can cancel).
- **Model:** a fine-tune of Qwen2.5-Coder-1.5B-Instruct with three LoRA adapters (r=32), one per job:
  verdict (classify text), act (plan tool calls) and explain (CVE, CWE and ATT&CK explanations). A
  `Task:` line picks the adapter. Seven data versions, each measured on held-out sets.
- **Rule layer** (`defender/infer/router.py`): requests with one obviously correct action (an IP to look up,
  a CVE ID, a file hash, "turn telnet off") are answered by code, so they cannot drift when the model is
  retrained.
- **Guards** (`defender/infer/guards.py`): actions that change the device are removed when the request did
  not ask for a change. Pasted content (an email, a web page, build output) can never authorise a change on
  its own, which defends against prompt injection. Every change must name a target that appears in the
  user's own words.
- **Read-only checks** (`defender/agent/readonly.py`): real checks on the machine, run with fixed commands,
  no shell and a timeout.
- **Conversation memory** (`defender/infer/session.py`): follow-ups such as "yes", "steps 1 and 3",
  "undo" or "block that IP" are handled in code, where they are predictable and testable.
- **Data:** cleaned public intrusion-detection datasets from Kaggle (CICIDS2017, CIC-DDoS2019, NSL-KDD,
  UNSW-NB15 and others; `defender/fetch_data.py`, `defender/prep/`) plus generated request/plan examples
  (`defender/train/`).
- **Evaluation:** hand-written test sets that are never trained on (`defender/data/train_v*/novel.jsonl`), test
  requests written by the user, guard measurements (`defender/infer/eval_guards.py`), and the metrics of
  every run (`defender/kaggle/out_*/`).
- **From-scratch comparison** (`defender/scratch/train_scratch.py`): a tiny byte-level GPT trained only on
  Defender's own examples, to see how far a model gets with no pretraining.

## Not included

- **Weights:** the base model, the trained adapters and all checkpoints.
- **Data:** the downloaded and cleaned datasets, and the generated training sets. They are third-party data
  under their own licences; `fetch_data.py`, `prep/run.py` and `train/make_*.py` rebuild them.
- The Kaggle notebooks in `defender/kaggle/` name private Kaggle inputs, so they run only after the data has
  been rebuilt.

## Try the pipeline (no model needed)

Requests the rule layer answers run with plain Python, no model and no data:

```bash
python defender/infer/pipeline.py "Block 203.0.113.9 for 3 days"
#   From    : rule 'ip_block'
#   Outcome : plan (dry run: nothing executed)
#     1. block_ip ip=203.0.113.9 duration_minutes=4320   (reversible, expires by itself)
```

Other requests need the base model and adapters (`defender/infer/local_model.py`), or you can supply the
model's answer by hand with `--answer`. The guard and router evaluations (`eval_guards.py`, `eval_router.py`)
need the generated training sets, which are not included.

## Safety and scope

Defensive use only, on machines you own. The pipeline proposes and reports; it does not act. Before anything
like this runs for real, every known gap in the guards needs to be closed.

## Earlier experiments: TinyGPT (notes to continue where we stopped)

### What we built (in order)
1. **CIFAR-10 image classifier** (`cifar10_cnn.py`): data checks, conv layers, training loop, accuracy.
2. **Letter-level GPT** (3.3M params, val loss 0.78 per letter): invented words, forgot characters.
3. **Token-level GPT** (5.3M, val loss 2.2 per token): real words only, longer memory.
4. **Bigger token GPT** (23.2M, val loss ~1.8): coherent scenes, small logic slips. *This is the base model.*
5. **Chat fine-tune** (`chat_finetune.py`): answers greetings, refuses what it doesn't know.

### Files in this zip
| File | Purpose |
|---|---|
| `gpt_model.py` | The GPT architecture + `CONFIG`. Shared by everything. |
| `train_base.py` | Train the base model, or resume it, on TinyStories or your own .txt files. |
| `chat_pairs.py` | Question/answer examples. Add yours here. |
| `chat_finetune.py` | Fine-tune the base model into a chatbot. |
| `cifar10_cnn.py` | The image classifier. |

### The files you must also keep (NOT in this zip: they live on Kaggle)
Kaggle: Output panel -> arrow by `/kaggle/working` -> hover file -> three dots -> Download.
- `gpt_big.pt` (93 MB): base model weights.
- `tokenizer.json` (0.3 MB): the word pieces. **Weights are useless without the matching tokenizer.**
- `gpt_chat2.pt` (or `gpt_chat.pt`): the chat version.
- Optional `tokens.npy` (~92 MB): cached tokens so retokenizing is skipped.
Put them in the same folder as the scripts, or upload them with Add Input -> Upload.
Interactive Kaggle files vanish when the session ends, so download them at once.

### Resuming (continue the same model)
1. New Kaggle notebook, Settings: Accelerator = GPU, Internet = On.
2. Upload this zip's files and `tokenizer.json`, `gpt_big.pt`. If the scripts are in a different
   folder than the weights, change `WORK` at the top of the scripts.
3. `!pip install tokenizers datasets` if missing.
4. In `train_base.py` set `RESUME = True`, `LR = 3e-5`, `STEPS = 4000`, then run it.
   For different data: change `SOURCE` (`"files"` + put .txt files in `my_texts/`) and delete `tokens.npy`.
5. Then run `chat_finetune.py` again to rebuild the chat version on top of the new base.

### Rules that will bite you if forgotten
- **Same settings or it won't load.** Weights only load if `d, heads, layers, block, vocab` match
  (`<All keys matched successfully>` means OK). Changing the size = training from scratch.
- **Same tokenizer.** Never retrain it between runs. Keep `tokenizer.json`.
- **Stacking order:** base training -> chat fine-tune. Fine-tuning makes the model worse at stories
  (forgetting), so keep `gpt_big.pt` separately.
- **RAM:** Kaggle/Colab ~12-13 GB. Don't go over ~300k TinyStories at once.
- **Network drops kill interactive runs.** Use Save Version -> Save & Run All for long jobs; the
  scripts checkpoint every 500 steps.
- **GPU quota:** Colab free GPU can lock for ~a day; Kaggle gives 30 GPU hours/week (needs phone verification).
- **Loss is per token now, per letter before.** Don't compare 1.8 with 0.78.
- Overfitting sign: train loss keeps falling while val loss stalls or rises.

### What the experiments taught
- Check data first (count, look at samples). Balance matters.
- Representation (letters -> word pieces) improved results as much as 4x more parameters did.
- Fine-tuning changes behavior, not knowledge. A 5-23M model trained on children's stories cannot know geography.
- With ~100 chat pairs the model memorizes and guesses wrong confidently; adding "I do not know"
  examples taught it to refuse, even for questions it hadn't seen.

### Good next steps
1. Train longer (`RESUME = True`) while val loss still falls.
2. Broader text than children's stories (own books as .txt, Wikipedia, etc.).
3. A few thousand varied chat pairs (e.g. from an open instruction dataset).
4. Bigger model: edit `CONFIG` in `gpt_model.py` (then train from scratch).
5. Load a pretrained model (e.g. Hugging Face GPT-2 small) and fine-tune that instead.
