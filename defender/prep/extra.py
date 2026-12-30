"""Loaders for the datasets that are not plain csv/parquet tables.
Each returns a DataFrame with the dataset's features plus '__label_raw' and '__file'.
"""
import io, re
import numpy as np
import pandas as pd
from common import iter_files, read_table


def load_network_windows():
    """4-class network intrusion: join per-window features with the window labels."""
    d = {a: g for a, g in iter_files("trenttzzz__4-class-network-intrusion-dataset")}
    lab = read_table("labels.csv", d["labels.csv"]())
    ft = read_table("features.csv", d["features.csv"]())
    df = ft.merge(lab[["window_id", "split", "class_name"]], on="window_id")
    df["__label_raw"] = df["class_name"]
    df["__file"] = df["split"]                       # train / public_test / private_test
    return df.drop(columns=["window_id", "class_name", "split"])


def load_sysmon_xml():
    """Windows Sysmon event logs (XML) -> one row per event. Label comes from the folder (benign vs the rest)."""
    import xml.etree.ElementTree as ET
    ns = "{http://schemas.microsoft.com/win/2004/08/events/event}"
    keep = ["Image", "CommandLine", "ParentImage", "ParentCommandLine", "User", "IntegrityLevel", "TargetFilename",
            "DestinationIp", "DestinationPort", "QueryName", "TargetObject", "Details", "SourceImage", "TargetImage",
            "GrantedAccess", "Protocol"]
    rows = []
    for name, get in iter_files("ramachandrabharadwaj__sysmon"):
        if not name.endswith(".xml"):
            continue
        data = get().lstrip(b"\xef\xbb\xbf")
        label = "benign" if "benign" in name.lower() else "malware"
        for _, ev in ET.iterparse(io.BytesIO(data)):
            if ev.tag != ns + "Event":
                continue
            sysel = ev.find(ns + "System")
            r = {"event_id": int(sysel.findtext(ns + "EventID") or 0),
                 "computer": sysel.findtext(ns + "Computer"), "__label_raw": label, "__file": name}
            for dnode in ev.iter(ns + "Data"):
                k = dnode.get("Name")
                if k in keep:
                    r[k] = (dnode.text or "")[:500]
            rows.append(r)
            ev.clear()
    return pd.DataFrame(rows)


def load_malapi():
    """MalAPI2019: API-call-id sequences (first 1000 calls per sample) with the malware family as label."""
    d = {a: g for a, g in iter_files("focatak__malapi2019")}
    labels = d["labels.txt"]().decode().split("\n")
    labels = [x.strip() for x in labels if x.strip()]
    seqs = []
    for line in d["mal-api-2019/1000_calls.txt"]().split(b"\n"):
        if line.strip():
            seqs.append(np.array(line.split(b",")[:1000], dtype="int16"))
    if len(seqs) != len(labels):
        raise ValueError(f"{len(seqs)} sequences but {len(labels)} labels")
    width = max(len(x) for x in seqs)
    arr = np.zeros((len(seqs), width), dtype="int16")
    for i, x in enumerate(seqs):
        arr[i, :len(x)] = x
    df = pd.DataFrame(arr, columns=[f"t_{i}" for i in range(width)])
    df["__label_raw"] = labels
    df["__file"] = "malapi2019"
    return df


def load_rejafada():
    """REJAFADA: header-less rows 'path,B|M,counts...'."""
    for name, get in iter_files("joebeachcapital__rejafada"):
        df = pd.read_csv(io.BytesIO(get()), header=None, on_bad_lines="skip", low_memory=False)
        df.columns = ["file", "cls"] + [f"f{i}" for i in range(df.shape[1] - 2)]
        df["__label_raw"] = df["cls"].map({"B": "benign", "M": "malware"})
        df["__file"] = name
        return df.drop(columns=["file", "cls"])


def load_npm_code():
    """Malicious NPM packages: JavaScript/TypeScript source files, label from the folder they came from."""
    rows = []
    for name, get in iter_files("gymprathap__malicious-npm-package-detection-dataset"):
        n = name.lower()
        if not n.endswith((".js", ".ts", ".mjs", ".cjs")) or n.endswith(".d.ts"):
            continue
        if "/malicious_src/" in n:
            lab = "malware"
        elif "/benign_src/" in n:
            lab = "benign"
        else:
            continue
        try:
            txt = get().decode("utf-8", "replace")
        except Exception:
            continue
        rows.append({"text": txt[:6000], "__label_raw": lab, "__file": name})
    return pd.DataFrame(rows)


def load_phiusiil():
    """PhiUSIIL: 235k URLs, label 1 = legitimate, 0 = phishing. The scheme and a leading 'www.' are removed from both classes:
    in the raw file nearly all legitimate rows are 'https://www.<domain>', which would teach 'starts with https://www. = safe'."""
    for name, get in iter_files("ndarvind__phiusiil-phishing-url-dataset"):
        if not name.endswith(".csv"):
            continue
        df = pd.read_csv(io.BytesIO(get()), usecols=["URL", "label"], low_memory=False)
        df["url"] = df["URL"].astype(str).str.replace(r"^[a-zA-Z]+://", "", regex=True).str.replace(r"^www\.", "", regex=True)
        df["__label_raw"] = df["label"].map({1: "benign", 0: "phishing"})
        df["__file"] = name
        return df[["url", "__label_raw", "__file"]].dropna()


def load_sms_spam():
    """UCI SMS Spam Collection (5,572 messages). The 'SMS Smishing Collection' on Kaggle is the same messages relabelled, so only this copy is used."""
    for name, get in iter_files("uciml__sms-spam-collection-dataset"):
        if not name.endswith(".csv"):
            continue
        df = pd.read_csv(io.BytesIO(get()), encoding="latin-1", usecols=[0, 1])
        df.columns = ["__label_raw", "text"]
        df["__label_raw"] = df["__label_raw"].map({"ham": "benign", "spam": "spam"})
        df["__file"] = name
        return df.dropna()
