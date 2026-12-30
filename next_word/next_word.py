"""Predict the next word from the previous characters. Counting only: no neural network, no training run.
Usage:
  python next_word.py --text my_text.txt "some words to continue "
  python next_word.py --text my_text.txt            (interactive: keep typing prompts)
Options: --k N  how many previous characters to look at (default 4)"""
import re, sys, argparse, collections

ap = argparse.ArgumentParser()
ap.add_argument("--text", required=True, action="append", help="a plain-text file to learn from (repeat the flag for more files)")
ap.add_argument("--k", type=int, default=4)
ap.add_argument("prompts", nargs="*")
a = ap.parse_args()

after, words = collections.defaultdict(collections.Counter), collections.Counter()
for path in a.text:
    t = open(path, encoding="utf8", errors="replace").read()
    for m in re.finditer(r"[A-Za-z][A-Za-z'\-]+", t):
        w = m.group(0).lower(); words[w] += 1
        ctx = t[max(0, m.start() - a.k):m.start()].lower()
        if ctx.endswith((" ", "\n", "(", '"')): after[ctx][w] += 1
print(f"learned {sum(words.values()):,} words ({len(words):,} different)", file=sys.stderr)


def predict(text, n=3):
    t = text.lower(); m = re.search(r"[a-z][a-z'\-]*$", t)
    if m:                                   # you are mid-word: finish it
        c = [(w, k) for w, k in words.items() if w.startswith(m.group(0)) and w != m.group(0)]
        return [w for w, _ in sorted(c, key=lambda x: -x[1])[:n]]
    ctx = t[-a.k:]                          # you just typed a space: guess the next word
    while ctx and ctx not in after: ctx = ctx[1:]
    return [w for w, _ in after[ctx].most_common(n)] if ctx else []


if a.prompts:
    for s in a.prompts: print(repr(s), "->", predict(s))
else:
    while True:
        print("  ", predict(input("type> ")))
