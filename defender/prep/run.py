"""Clean every dataset in specs.PARTS into data/clean/<kind>/<name>.parquet and write a report.

    python defender/prep/run.py              # everything
    python defender/prep/run.py cicids2017   # just these parts
"""
import json, os, re, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (OUT, drop_label_conflicts, iter_files, read_table, normalize_label, clean_tabular, clean_text, clean_events,
                    cap_per_label, assign_split)
from specs import PARTS

TEXT_CANDIDATES = ["text_combined", "url", "link", "sentence", "query", "payload", "body", "text"]
DEFAULT_CAP = {"tabular": 30000, "text": 60000, "events": 40000}


def find_col(df, cands):
    cands = [cands] if isinstance(cands, str) else cands
    low = {str(c).strip().lower(): c for c in df.columns}
    for c in cands:
        if str(c).strip().lower() in low:
            return low[str(c).strip().lower()]
    return None


def lookup(mapping, v):
    for k in (v, str(v)):
        if k in mapping:
            return mapping[k]
    try:
        f = float(v)
        if f == int(f) and int(f) in mapping:
            return mapping[int(f)]
    except (TypeError, ValueError):
        pass
    return None


def raw_labels(df, name, p):
    """The dataset's own label text for each row of one file."""
    if p.get("unlabeled"):
        return pd.Series("unlabeled", index=df.index)
    if "fixed" in p:
        return pd.Series(p["fixed"], index=df.index)
    if "label_fn" in p:
        return pd.Series(p["label_fn"](df), index=df.index).astype(str)
    col = find_col(df, p["label_col"])
    if col is None:
        raise KeyError(f"label column {p['label_col']} not found; columns start {list(df.columns)[:12]}")
    s = df[col]
    p["_label_col_used"] = str(col)
    if "binary" in p:
        s = s.map(lambda v: lookup(p["binary"], v))
    return s


def run_part(p):
    t0 = time.time()
    st = {"name": p["name"], "slug": p["slug"], "kind": p["kind"], "domain": p["domain"], "note": p.get("note", "")}
    frames, used = [], []
    if "loader" in p:                                   # custom parser (xml, joins, headerless files...)
        df = p["loader"]()
        used = [p["name"]]
    else:
        for name, get in iter_files(p["slug"]):
            if not re.search(p["files"], name):
                continue
            df = read_table(name, get(), names=p.get("names"), nrows=p.get("nrows"))
            df.columns = [str(c).strip() for c in df.columns]
            lab = raw_labels(df, name, p)
            df = df.rename(columns=p.get("rename", {}))
            drop = list(p.get("drop", []))
            if p.get("_label_col_used") and "label_fn" not in p and "fixed" not in p:
                drop.append(p["_label_col_used"])
            df = df.drop(columns=[c for c in set(drop) if c in df.columns])
            df["__label_raw"] = lab.values
            df["__file"] = name
            frames.append(df)
            used.append(name)
        if not frames:
            raise FileNotFoundError("no files matched " + p["files"])
        df = pd.concat(frames, ignore_index=True, sort=False)
        del frames

    st["files_used"] = len(used)
    st["label_col_used"] = p.get("_label_col_used")
    st["rows_read"] = len(df)

    bad = df["__label_raw"].isna() | (df["__label_raw"].astype(str).str.lower().isin(["nan", "none", ""]))
    st["rows_without_label_dropped"] = int(bad.sum())
    df = df[~bad].reset_index(drop=True)
    df["__label_raw"] = df["__label_raw"].astype(str)

    # shared-vocabulary label, computed before cleaning so conflicting rows can be found
    if p.get("raw_labels_only"):
        df["__label"] = df["__label_raw"].str.lower()
    elif p.get("unlabeled"):
        df["__label"] = "unlabeled"
    else:
        benign = {b.lower() for b in p.get("benign_raw", [])}
        m = {v: ("benign" if v.lower() in benign else normalize_label(v)) for v in df["__label_raw"].unique()}
        df["__label"] = df["__label_raw"].map(m)
        st["label_mapping"] = {k: v for k, v in sorted(m.items())[:40]}

    if p["kind"] == "tabular":
        df = clean_tabular(df, st, conflict_col="__label")
    elif p["kind"] == "text":
        tc = find_col(df, TEXT_CANDIDATES)
        if tc is None:
            raise KeyError("no text column among " + str(list(df.columns)[:12]))
        df = df.rename(columns={tc: "text"})
        df = df[["text", "__label_raw", "__label", "__file"]]
        df = clean_text(df, "text", st, keep_layout=p.get("keep_layout", False))
    else:
        df = clean_events(df, st, conflict_col="__label")
    df["label"] = df.pop("__label")

    if p.get("raw_labels_only") or p.get("unlabeled"):
        df["is_malicious"] = -1                      # not a malicious/benign judgement
    else:
        df["is_malicious"] = np.where(df["label"] == "benign", 0, 1)
    st["rows_after_cleaning"] = len(df)

    cap = p.get("cap", DEFAULT_CAP[p["kind"]])
    before = len(df)
    df = cap_per_label(df, cap)
    st["rows_removed_by_balance_cap"] = before - len(df)
    df["split"] = assign_split(df, "label", file_col="__file", file_splits=p.get("file_splits"))
    df = df.rename(columns={"__label_raw": "label_raw", "__file": "source_file"})
    df.insert(0, "dataset", p["name"])
    df.insert(1, "domain", p["domain"])
    df.insert(2, "role", p.get("role", "train"))
    for c in df.columns:                                   # parquet needs one type per column
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    os.makedirs(os.path.join(OUT, p["kind"]), exist_ok=True)
    path = os.path.join(OUT, p["kind"], p["name"] + ".parquet")
    df.to_parquet(path, index=False)
    st["rows_final"] = len(df)
    st["columns_final"] = int(df.shape[1])
    st["label_counts"] = df["label"].value_counts().to_dict()
    st["split_counts"] = df["split"].value_counts().to_dict()
    st["mb"] = round(os.path.getsize(path) / 1048576, 1)
    st["seconds"] = round(time.time() - t0, 1)
    p.pop("_label_col_used", None)
    return st


def main():
    want = set(sys.argv[1:])
    rep_path = os.path.join(OUT, "report.json")
    report = json.load(open(rep_path)) if os.path.exists(rep_path) else {}
    os.makedirs(OUT, exist_ok=True)
    for p in PARTS:
        if want and p["name"] not in want:
            continue
        try:
            st = run_part(p)
            report[p["name"]] = st
            print(f"OK   {p['name']:24s} {st['rows_read']:>8d} -> {st['rows_final']:>7d} rows  "
                  f"{st['label_counts']}", flush=True)
        except Exception as e:
            report[p["name"]] = {"name": p["name"], "error": f"{type(e).__name__}: {str(e)[:300]}"}
            print(f"FAIL {p['name']:24s} {type(e).__name__}: {str(e)[:200]}", flush=True)
        json.dump(report, open(rep_path, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
