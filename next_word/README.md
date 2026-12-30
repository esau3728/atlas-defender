# Small model exploration (side project, separate from Atlas Defender)

## What I'm trying to achieve
A model that produces **output that makes sense** without needing billions of weights or trillions of
training tokens. It does not need to *understand* anything; the output only has to read sensibly.
The aim is to use what already exists in new combinations, to do more of what current models do, at lower cost.

## What exists in this folder
- `next_word.py`: predicts the next word from the previous characters (counting only, no training).
  Run with `--text some_file.txt` (it has no built-in text).
- `next_char.py`: builds text one character at a time from the previous K characters. It learns only from the
  prompt you give it (plus `--text file` if you want). When it has never seen what follows, it guesses any of the 95 printable characters.
- Both use only Python's standard library. No outside tools, no internet, no model files.

## What we found
- With 11 characters of text (just "how are you"), output is noise with traces of the prompt. Pure random is the baseline.
- With a short built-in paragraph, memory K=2 makes fake words, K=3 makes real words in a wrong order, K=5 copies the paragraph.
- A fixed-length counting table cannot hold a sentence together. Long memory needs huge data or it just copies.
- A dictionary would make every word real, but not make sentences make sense.

## Ideas to try next (none built yet)
1. Longest-match continuation: no fixed K; continue from the longest earlier stretch that matches (it copies, but is fluent).
2. Generate many candidates, keep only those a checker accepts (dictionary for real words, grammar, or the Atlas validator).
3. Rules/grammar plus a vocabulary: sensible by construction, no training.
4. Look-up-table ("weightless") networks: unproven at sentence scale.
5. The practical stack: one quantized small base + swappable small adapters per job + lookups for facts + a checker + several candidates.
   This is what Atlas Defender already does. To test it: merge and 4-bit quantize the v3 adapter, then compare speed, accuracy and cost with the gate in `defender/kaggle/gate.py`.

## Open questions
- What should the small model make sense *about*? (stories, short replies, security alerts, code...)
- Which text source to learn from? Suggested: Webster's 1913 dictionary (public domain, Project Gutenberg) or WordNet.
- Honest limit: none of these produce new sensible text the way billions of weights do; they borrow, check or constrain.

## Where we ended (2026-12-16)
Paused here. Next step was to fetch a dictionary text and add a dictionary guard plus longest-match continuation, or start the quantization test.
