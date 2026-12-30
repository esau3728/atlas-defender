"""Fine-tune the trained base model so it answers questions, then chat with it.

Needs in WORK folder: tokenizer.json and gpt_big.pt (the base model).
Saves: gpt_chat.pt.   Edit chat_pairs.py to teach it more.
"""
import os, random, time
import torch
from tokenizers import Tokenizer
from gpt_model import GPT, CONFIG
from chat_pairs import build_pairs

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
P = lambda name: os.path.join(WORK, name)
device = "cuda" if torch.cuda.is_available() else "cpu"
BASE = "gpt_big.pt"        # start from the story model (or "gpt_chat.pt" to keep tuning)
STEPS, LR, L = 1100, 5e-5, 64

tok = Tokenizer.from_file(P("tokenizer.json"))
eos = tok.token_to_id("<eos>")
block_size = CONFIG["block"]
model = GPT(tok.get_vocab_size(), **CONFIG).to(device)
model.load_state_dict(torch.load(P(BASE), map_location=device))

pairs = build_pairs()
print("training pairs:", len(pairs))


def encode_pair(q, a):
    p = tok.encode(f"User: {q}\nBot:").ids
    ans = tok.encode(" " + a).ids + [eos]
    ids = (p + ans)[:L]
    x, y = ids[:-1], ids[1:]
    y = [-100] * (len(p) - 1) + y[len(p) - 1:]      # loss only on the answer
    pad = (L - 1) - len(x)
    return x + [eos] * pad, y + [-100] * pad


encoded = [encode_pair(q, a) for q, a in pairs]


def chat_batch(bs=32):
    b = random.sample(encoded, bs)
    return (torch.tensor([i[0] for i in b], device=device),
            torch.tensor([i[1] for i in b], device=device))


opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
scaler = torch.amp.GradScaler("cuda")
t0 = time.time()
for step in range(STEPS):
    model.train()
    x, y = chat_batch()
    with torch.autocast("cuda", dtype=torch.float16):
        _, loss = model(x, y)
    opt.zero_grad()
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(opt); scaler.update()
    if step % 100 == 0:
        print(f"step {step}, loss {loss.item():.3f}, {(time.time()-t0)/60:.1f} min")
torch.save(model.state_dict(), P("gpt_chat.pt"))


@torch.no_grad()
def chat(question, max_new=60, temperature=0.7, top_k=20):
    model.eval()
    idx = torch.tensor([tok.encode(f"User: {question}\nBot:").ids], device=device)
    for _ in range(max_new):
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _ = model(idx[:, -block_size:])
        logits = logits[:, -1, :].float() / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        nxt = torch.multinomial(logits.softmax(dim=-1), 1)
        if nxt.item() == eos:
            break
        idx = torch.cat([idx, nxt], dim=1)
    return tok.decode(idx[0].tolist()).split("Bot:", 1)[-1].strip()


for q in ["hi, how are you?", "hello, how are you doing today?", "what is your name?",
          "tell me a story", "what do pigs say?", "what is the capital of Zambia?",
          "thanks a lot", "do you like horses?"]:
    print("User:", q)
    print("Bot: ", chat(q), "\n")
