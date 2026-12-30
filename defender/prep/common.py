"""Shared helpers for the Atlas Defender data-cleaning pipeline.

Every dataset goes through the same steps, so the output of all of them has one shape:
  features..., dataset, domain, role, label_raw, label, is_malicious, split
"""
import io, os, re, zipfile
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # .../defender
RAW = os.path.join(BASE, "data", "raw")
OUT = os.path.join(BASE, "data", "clean")
SEED = 0

# ---------------------------------------------------------------- reading
def iter_files(slug):
    """Yield (relative name, function returning the file's bytes) for a raw dataset (zip or folder)."""
    p = os.path.join(RAW, slug)
    for f in sorted(os.listdir(p)):
        fp = os.path.join(p, f)
        if f.startswith("."):
            continue
        if f.endswith(".zip"):
            z = zipfile.ZipFile(fp)
            for i in z.infolist():
                if i.is_dir() or "__MACOSX" in i.filename or os.path.basename(i.filename).startswith("."):
                    continue
                yield i.filename, (lambda z=z, n=i.filename: z.read(n))
        elif os.path.isdir(fp):
            for r, _, fs in sorted(os.walk(fp)):
                for g in sorted(fs):
                    if not g.startswith("."):
                        q = os.path.join(r, g)
                        yield os.path.relpath(q, p), (lambda q=q: open(q, "rb").read())
        else:
            yield f, (lambda q=fp: open(q, "rb").read())


def read_table(name, data, names=None, nrows=None):
    """Read csv/txt/parquet/xlsx bytes. Handles UTF-16 and BOM files and broken quoting."""
    n = name.lower()
    if n.endswith(".parquet"):
        return pd.read_parquet(io.BytesIO(data))
    if n.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))
    enc = "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"
    last = None
    for extra in ({"low_memory": False}, {"engine": "python"}, {"engine": "python", "quoting": 3}):
        for e in (enc, "latin-1"):
            try:
                return pd.read_csv(io.BytesIO(data), encoding=e, names=names,
                                   header=None if names else "infer", nrows=nrows,
                                   on_bad_lines="skip", index_col=False, **extra)
            except UnicodeDecodeError as ex:
                last = ex
            except Exception as ex:
                last = ex
                break
    raise last


# ---------------------------------------------------------------- labels
# One shared attack vocabulary. Order matters: the first matching rule wins.
RULES = [
    ("benign",      r"^(benign|normal|good|legit|legitimate|clean|goodware|benignware|safe|allow|allowed|b|none|0\.0|0)$"),
    ("ransomware",  r"ransom|wannacry|locky|samsam|jigsaw|dmalocker|maze|cerber|petya|revil|ryuk|flyper"),
    ("phishing",    r"phish"),
    ("ddos",        r"ddos|drdos|udp.?lag|^udp$|^syn$|^ldap$|^netbios$|^mssql$|^portmap$|^tftp$|^ntp$|^snmp$|^ssdp$"),
    ("infiltration", r"infil|u2r|buffer_overflow|loadmodule|rootkit|^perl$|privilege|sqlattack|^xterm$|^ps$"),
    ("sqli",        r"sql"),
    ("xss",         r"xss|cross.?site"),
    ("web_attack",  r"web.?attack|anomalous|bad_?req"),
    ("dos",         r"(?<!d)dos|flood|hulk|goldeneye|slowloris|slowhttptest|neptune|smurf|teardrop|^pod$|^back$|^land$|apache2|udpstorm|processtable|mailbomb"),
    ("portscan",    r"portscan|portsweep|port.?scan|nmap|satan|ipsweep|^probe$|recon|^scan|saint|mscan"),
    ("bruteforce",  r"patator|brute|guess_passwd|^ssh$|^ftp$|password|credential"),
    ("mitm",        r"arp|poison|mitm|man.in.the.middle"),
    ("botnet",      r"bot|bonet|mirai|gafgyt|zeus"),
    ("exploit",     r"exploit|heartbleed|r2l|ftp_write|imap|multihop|^phf$|^spy$|warez|xlock|xsnoop|snmpguess|snmpgetattack|sendmail|^named$|httptunnel|worm|shellcode"),
    ("defacement",  r"defacement"),
    ("spam",        r"spam"),
    ("malware",     r"malware|trojan|virus|backdoor|spyware|adware|^rat$|stealer|riskware|keylogger|downloader|dropper|wiper|remcos|miner|scareware|sms|hack"),
    ("other_attack", r"attack|anomal|malicious|bad|evil|suspicious|intrusion|threat|^1(\.0)?$"),
]
_RULES = [(n, re.compile(p, re.I)) for n, p in RULES]


def normalize_label(raw):
    """Map any dataset's own label text onto the shared vocabulary. Unknown text -> 'other_attack'."""
    s = str(raw).strip().lower()
    if s in ("", "nan", "none"):
        return None
    for name, rx in _RULES:
        if rx.search(s):
            return name
    return "other_attack"


# ---------------------------------------------------------------- cleaning
# Columns that identify a row instead of describing it. Left in, a model memorizes them.
ID_COLS = {"flow id", "source ip", "destination ip", "src ip", "dst ip", "src_ip", "dst_ip", "src_host",
           "dst_host", "timestamp", "time", "md5hash", "md5", "sha256", "sha1", "hash", "filename", "file name",
           "name", "id", "uid", "no", "session_id", "hash_md5_name", "sample_id", "group_id", "fine name",
           "source port", "src port", "id.orig_h", "id.resp_h", "url", "sentence", "query", "link"}


def clean_tabular(df, stats, keep=(), drop=(), max_nan=0.5, conflict_col=None):
    """Generic cleaner for numeric feature tables. `__label_raw` is carried along untouched."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    stats["rows_in"] = len(df)
    junk = [c for c in df.columns if c.lower().startswith("unnamed")]
    ids = [c for c in df.columns if c.lower() in ID_COLS and c not in keep and not str(c).startswith("__")]
    gone = set(junk + ids + [c for c in drop if c in df.columns])
    df = df.drop(columns=list(gone))
    stats["dropped_id_cols"] = sorted(gone)

    feats = [c for c in df.columns if not str(c).startswith("__")]
    for c in feats:                                   # numbers stored as text ("Infinity", "12 ")
        if df[c].dtype == object:
            t = pd.to_numeric(df[c], errors="coerce")
            if df[c].notna().sum() and t.notna().sum() / df[c].notna().sum() > 0.9:
                df[c] = t
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    stats["inf_values"] = int(np.isinf(df[num].to_numpy(dtype="float64", na_value=np.nan)).sum()) if num else 0
    df[num] = df[num].replace([np.inf, -np.inf], np.nan)

    too_empty = [c for c in feats if df[c].isna().mean() > max_nan]
    df = df.drop(columns=too_empty)
    stats["dropped_mostly_empty_cols"] = too_empty
    feats = [c for c in df.columns if not str(c).startswith("__")]
    num = [c for c in feats if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in feats if c not in num]
    hi = [c for c in cat if df[c].nunique() > 0.5 * len(df) and len(df) > 50]   # id-like text
    df = df.drop(columns=hi)
    stats["dropped_id_like_text_cols"] = hi
    cat = [c for c in cat if c not in hi]

    stats["rows_with_nan_filled"] = int(df[num].isna().any(axis=1).sum()) if num else 0
    if num:
        df[num] = df[num].fillna(df[num].median())
    for c in cat:
        df[c] = df[c].astype(str).replace({"nan": "unknown", "": "unknown"})

    const = [c for c in df.columns if not str(c).startswith("__") and df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=const)
    stats["dropped_constant_cols"] = const

    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "__file"])
    stats["duplicate_rows_removed"] = before - len(df)
    for c in num:                                      # smaller files
        if c in df.columns:
            if pd.api.types.is_float_dtype(df[c]):
                df[c] = df[c].astype("float32")
            elif pd.api.types.is_integer_dtype(df[c]):
                df[c] = pd.to_numeric(df[c], downcast="integer")
    df = df.reset_index(drop=True)
    return drop_label_conflicts(df, stats, conflict_col) if conflict_col else df


def drop_label_conflicts(df, stats, conflict_col):
    """Identical features with different labels cannot be learned and poison any score: drop every copy."""
    feats = [c for c in df.columns if not str(c).startswith("__")]
    if not feats or conflict_col not in df.columns:
        stats["conflicting_label_rows_removed"] = 0
        return df
    h = pd.util.hash_pandas_object(df[feats].astype(str), index=False)
    n = df.groupby(h.values)[conflict_col].transform("nunique")
    stats["conflicting_label_rows_removed"] = int((n > 1).sum())
    return df[n <= 1].reset_index(drop=True)


def clean_text(df, col, stats, min_len=3, keep_layout=False):
    """Cleaner for labelled text (URLs, payloads, emails): strip, drop empty and duplicate texts."""
    df = df.copy()
    stats["rows_in"] = len(df)
    t = df[col].astype(str).str.replace("\x00", "", regex=False)
    if keep_layout:                                    # code: keep line breaks, squeeze other blanks
        t = t.str.replace(r"[ \t]+", " ", regex=True).str.replace(r"\n\s*\n+", "\n", regex=True)
    else:
        t = t.str.replace(r"\s+", " ", regex=True)
    df[col] = t.str.strip()
    df = df[df[col].str.len() >= min_len]
    stats["empty_or_too_short_removed"] = stats["rows_in"] - len(df)
    before = len(df)
    df = df.drop_duplicates(subset=[col, "__label_raw"])
    stats["duplicate_rows_removed"] = before - len(df)
    # same text with two different labels is label noise: drop all copies
    conflict = df.groupby(col)["__label_raw"].transform("nunique") > 1
    stats["conflicting_label_rows_removed"] = int(conflict.sum())
    return df[~conflict].reset_index(drop=True)


def clean_events(df, stats, conflict_col=None):
    """Light cleaner for log/event tables: strip names, drop empty and duplicate rows. Keeps text columns."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    df = df.loc[:, ~pd.Index(df.columns).duplicated()]
    df = df.loc[:, [c for c in df.columns if not c.lower().startswith("unnamed")]]
    stats["rows_in"] = len(df)
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all")
    before = len(df)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "__file"])
    stats["duplicate_rows_removed"] = before - len(df)
    df = df.reset_index(drop=True)
    return drop_label_conflicts(df, stats, conflict_col) if conflict_col else df


# ---------------------------------------------------------------- balance + split
def cap_per_label(df, cap, label="label"):
    """Keep every row of rare classes, sample at most `cap` rows of big ones."""
    parts = []
    for _, g in df.groupby(label, sort=False):
        parts.append(g.sample(cap, random_state=SEED) if len(g) > cap else g)
    return pd.concat(parts).sample(frac=1, random_state=SEED).reset_index(drop=True)


def assign_split(df, label="label", file_col=None, file_splits=None):
    """Stratified 80/10/10 train/val/test. file_splits={'regex': 'test'} fixes a split by source file."""
    rng = np.random.default_rng(SEED)
    split = pd.Series("train", index=df.index, dtype=object)
    for _, idx in df.groupby(label).groups.items():
        idx = rng.permutation(np.array(idx))
        n = len(idx)
        n_test, n_val = int(round(n * 0.1)), int(round(n * 0.1))
        if n >= 10 and n_test == 0:
            n_test = n_val = 1
        split.loc[idx[:n_test]] = "test"
        split.loc[idx[n_test:n_test + n_val]] = "val"
    if file_col and file_splits:
        for rx, s in file_splits.items():
            split[df[file_col].astype(str).str.contains(rx, regex=True)] = s
    return split
