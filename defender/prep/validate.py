"""Check every cleaned parquet: schema, label vocabulary, splits, and train/test leakage (identical rows)."""
import glob, json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT

META = ["dataset", "domain", "role", "label_raw", "label", "is_malicious", "split", "source_file"]
VOCAB = {"benign", "ransomware", "phishing", "ddos", "infiltration", "sqli", "xss", "web_attack", "dos", "portscan",
         "bruteforce", "mitm", "botnet", "exploit", "defacement", "spam", "malware", "other_attack", "unlabeled",
         "allow", "deny", "drop", "reset-both"}
rows, problems = [], []
for path in sorted(glob.glob(os.path.join(OUT, "*", "*.parquet"))):
    name = os.path.basename(path)[:-8]
    df = pd.read_parquet(path)
    p = []
    miss = [c for c in META if c not in df.columns]
    if miss: p.append(f"missing columns {miss}")
    if df["label"].isna().any(): p.append("null labels")
    bad = set(df["label"].unique()) - VOCAB
    if bad: p.append(f"labels outside vocabulary {sorted(bad)}")
    if set(df["split"].unique()) - {"train", "val", "test"}: p.append("bad split values")
    feats = [c for c in df.columns if c not in META]
    leak = 0
    if feats:
        h = pd.util.hash_pandas_object(df[feats].astype(str), index=False)
        tr = set(h[df["split"] == "train"])
        leak = int(h[df["split"] == "test"].isin(tr).sum())
    n_test = int((df["split"] == "test").sum())
    train_labels = set(df.loc[df["split"] == "train", "label"])
    unseen = sorted(set(df.loc[df["split"] == "test", "label"]) - train_labels)
    if unseen and name not in {"beth"}: p.append(f"test labels never seen in train {unseen}")
    if leak > 0.02 * max(n_test, 1): p.append(f"leakage: {leak}/{n_test} test rows also in train")
    rows.append(dict(part=name, kind=os.path.basename(os.path.dirname(path)), rows=len(df), features=len(feats),
                     classes=df["label"].nunique(), train=int((df.split == "train").sum()), val=int((df.split == "val").sum()),
                     test=n_test, leaked_test_rows=leak, problems="; ".join(p)))
    if p: problems.append((name, p))
out = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
print(out.drop(columns="problems").to_string(index=False))
print(f"\n{len(out)} parts, {out.rows.sum():,} rows, {int(out.leaked_test_rows.sum())} leaked test rows")
for n, p in problems: print("PROBLEM", n, p)
out.to_csv(os.path.join(OUT, "validation.csv"), index=False)
