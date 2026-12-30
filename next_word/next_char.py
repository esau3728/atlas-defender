"""Build text one character at a time. It only ever asks: given the last K characters, which character comes next?
It learns ONLY from the text you give it (the prompt), unless you also pass a file. Where it has never seen what follows,
it guesses any of the 95 printable characters.
Usage:
  python next_char.py "how are you"                       learns from the prompt alone
  python next_char.py "how are you" --k 1 --length 200    look at 1 previous character, write 200 more
  python next_char.py "how are you" --text my_file.txt    also learn from your own file
"""
import sys, random, argparse, collections

PRINTABLE = [chr(i) for i in range(32, 127)]   # the 95 characters

ap = argparse.ArgumentParser()
ap.add_argument("prompt")
ap.add_argument("--k", type=int, default=3, help="how many previous characters it looks at")
ap.add_argument("--length", type=int, default=150, help="how many characters to add")
ap.add_argument("--text", help="optional plain-text file to learn from as well")
ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()

text = a.prompt + ("\n" + open(a.text, encoding="utf8", errors="replace").read() if a.text else "")
nxt = collections.defaultdict(collections.Counter)
for i in range(len(text) - a.k):                 # count: these K characters were followed by this character
    nxt[text[i:i + a.k]][text[i + a.k]] += 1

rng, out = random.Random(a.seed), a.prompt
for _ in range(a.length):
    ctx = out[-a.k:]
    while ctx and ctx not in nxt: ctx = ctx[1:]  # never seen it: shorten the memory and try again
    if not ctx: out += rng.choice(PRINTABLE); continue   # never seen anything like this: guess any character
    c = nxt[ctx]; out += rng.choices(list(c), list(c.values()))[0]
print(out)
