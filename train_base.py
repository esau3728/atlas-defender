"""Train (or CONTINUE training) the base token-level GPT on text.

Run in a Kaggle/Colab cell:   %run train_base.py     (or paste it in a cell)

FIRST RUN  : RESUME = False  -> trains the tokenizer, builds tokens, trains from random weights.
NEXT TIMES : RESUME = True   -> loads tokenizer.json + gpt_big.pt and keeps training.

TO USE DIFFERENT DATA: change SOURCE below. The tokenizer stays the same
(byte-level BPE can encode any text), so the old weights remain usable.
Delete tokens.npy when you change the data, otherwise the old cached tokens are reused.
"""
import os, time, glob
import numpy as np
import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
from gpt_model import GPT, CONFIG

# ------------------------- settings you edit -------------------------
RESUME   = False                 # True = continue from saved weights
SOURCE   = "tinystories"         # "tinystories" or "files" (your own .txt files)
N_STORIES = 200000               # TinyStories only. Above ~300k the RAM may crash.
TEXT_DIR = "my_texts"            # folder of .txt files when SOURCE == "files"
STEPS    = 8000                  # first run 8000; resume with e.g. 4000
LR       = 3e-4                  # use ~3e-5 when RESUME = True
BATCH, BLOCK = 64, CONFIG["block"]
VOCAB    = 4096
WORK     = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
# ----------------------------------------------------------------------

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)
P = lambda name: os.path.join(WORK, name)


def load_texts():
    if SOURCE == "tinystories":
        from datasets import load_dataset
        return load_dataset("roneneldan/TinyStories", split=f"train[:{N_STORIES}]")["text"]
    files = sorted(glob.glob(os.path.join(TEXT_DIR, "*.txt")))
    print("text files:", len(files))
    # split each file into ~2000-character pieces so tokenizing stays light
    out = []
    for f in files:
        t = open(f, encoding="utf-8", errors="ignore").read()
        out += [t[i:i + 2000] for i in range(0, len(t), 2000)]
    return out


# ---------- tokenizer: load if saved, else train ----------
if os.path.exists(P("tokenizer.json")):
    tok = Tokenizer.from_file(P("tokenizer.json"))
    print("loaded tokenizer")
    texts = None
else:
    texts = load_texts()
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=["<unk>", "<eos>"],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer)
    tok.save(P("tokenizer.json"))
    print("trained and saved tokenizer")
vocab_size = tok.get_vocab_size()
eos = tok.token_to_id("<eos>")

# ---------- tokens: load cache if present, else build ----------
if os.path.exists(P("tokens.npy")):
    data = torch.from_numpy(np.load(P("tokens.npy")).astype(np.int64))
else:
    if texts is None:
        texts = load_texts()
    chunks = []
    for i in range(0, len(texts), 10000):
        enc = tok.encode_batch(texts[i:i + 10000])
        chunks.append(np.concatenate([np.array(e.ids + [eos], dtype=np.int16) for e in enc]))
    arr = np.concatenate(chunks)
    np.save(P("tokens.npy"), arr)          # cache: next run skips tokenizing
    data = torch.from_numpy(arr.astype(np.int64))
    del texts, chunks
print("total tokens:", len(data))

n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split):
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - BLOCK - 1, (BATCH,))
    x = torch.stack([d[i:i + BLOCK] for i in ix])
    y = torch.stack([d[i + 1:i + BLOCK + 1] for i in ix])
    return x.to(device), y.to(device)


# ---------- model ----------
model = GPT(vocab_size, **CONFIG).to(device)
if RESUME:
    model.load_state_dict(torch.load(P("gpt_big.pt"), map_location=device))
    print("resumed from gpt_big.pt")
print(sum(p.numel() for p in model.parameters()) / 1e6, "million parameters")

# ---------- train ----------
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=LR / 10)
scaler = torch.amp.GradScaler("cuda")
t0 = time.time()
for step in range(STEPS):
    model.train()
    x, y = get_batch("train")
    with torch.autocast("cuda", dtype=torch.float16):
        _, loss = model(x, y)
    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    if step % 500 == 0:
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            _, vloss = model(*get_batch("val"))
        print(f"step {step}, train {loss.item():.3f}, val {vloss.item():.3f}, {(time.time()-t0)/60:.1f} min")
        torch.save(model.state_dict(), P("gpt_big.pt"))     # checkpoint
torch.save(model.state_dict(), P("gpt_big.pt"))


@torch.no_grad()
def generate(prompt, n=200):
    model.eval()
    idx = torch.tensor([tok.encode(prompt).ids], device=device)
    for _ in range(n):
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(idx[:, -BLOCK:])
        probs = logits[:, -1, :].float().softmax(dim=-1)
        idx = torch.cat([idx, torch.multinomial(probs, 1)], dim=1)
    return tok.decode(idx[0].tolist())


print("\n--- sample ---")
print(generate("Once upon a time"))
