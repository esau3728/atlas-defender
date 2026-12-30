"""Turn the knowledge datasets (CVE, CWE, MITRE ATT&CK, attack scenarios, threat reports, CISA KEV, SOC reference)
into clean text documents:  data/clean/docs/<name>.jsonl   {id, type, title, text, meta}

    python defender/prep/docs.py
"""
import hashlib, html, json, os, re, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, iter_files, read_table

DOCS = os.path.join(OUT, "docs")
TAG = re.compile(r"<[^>]+>")


def s(v):
    """Clean one cell into text, or '' if empty."""
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    t = re.sub(r"\(Citation: [^)]*\)", "", str(v))               # MITRE footnotes
    t = re.sub(r"\[([^\]]+)\]\(https?://[^)]*\)", r"\1", t)      # markdown links -> their text
    t = html.unescape(TAG.sub(" ", t))
    t = re.sub(r"\s+", " ", t.replace("\x00", "")).strip()
    return "" if t.lower() in ("nan", "none", "null", "n/a", "unknown") else t


def read(slug, rx, **kw):
    for name, get in iter_files(slug):
        if re.search(rx, name):
            yield name, read_table(name, get(), **kw)


def write(name, docs, stats):
    """Drop too-short docs and exact duplicates, write jsonl."""
    os.makedirs(DOCS, exist_ok=True)
    seen, kept, short, dup = set(), [], 0, 0
    for d in docs:
        if len(d["text"]) < 40:
            short += 1; continue
        h = hashlib.md5(re.sub(r"\W+", "", (d["title"] + d["text"]).lower()).encode()).hexdigest()
        if h in seen:
            dup += 1; continue
        seen.add(h); kept.append(d)
    with open(os.path.join(DOCS, name + ".jsonl"), "w") as f:
        for d in kept:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    stats[name] = {"docs": len(kept), "too_short_removed": short, "duplicates_removed": dup,
                   "mb": round(os.path.getsize(os.path.join(DOCS, name + ".jsonl")) / 1048576, 1)}
    print(f"OK   {name:22s} {len(kept):>7d} docs  (short removed {short}, duplicates {dup})", flush=True)


def fields(row, pairs):
    """'Label: value' lines for the non-empty cells."""
    return "\n".join(f"{lab}: {s(row.get(col))}" for lab, col in pairs if s(row.get(col)))


# ---------------------------------------------------------------- CVEs (merged from 4 sources by CVE id)
def build_cves():
    cves = {}

    def get(i):
        return cves.setdefault(i, {"id": i, "sources": []})
    for _, df in read("andrewkronser__cve-common-vulnerabilities-and-exposures", r"(^|/)cve\.csv$"):
        df = df.rename(columns={df.columns[0]: "cve_id"}) if str(df.columns[0]).startswith("Unnamed") else df
        for r in df.to_dict("records"):
            i = s(r.get("cve_id"))
            if not i.startswith("CVE-") or s(r.get("summary")).startswith(("** REJECT", "** RESERVED")):
                continue
            c = get(i); c["sources"].append("nvd")
            c.update(summary=s(r.get("summary")), cvss=s(r.get("cvss")), cwe=f'CWE-{s(r.get("cwe_code"))} {s(r.get("cwe_name"))}'.strip() if s(r.get("cwe_code")) else "",
                     published=s(r.get("pub_date"))[:10], vector=s(r.get("access_vector")), complexity=s(r.get("access_complexity")),
                     impact=", ".join(k.replace("impact_", "") + ":" + s(r.get(k)) for k in ("impact_confidentiality", "impact_integrity", "impact_availability") if s(r.get(k))))
    for _, df in read("japkeeratsingh__oss-vulnerabilities", r"cve_data\.csv$"):
        for i, g in df.groupby("cve_id"):
            i = s(i)
            d = s(g["description"].iloc[0])
            if not i.startswith("CVE-") or d.startswith(("** REJECT", "** RESERVED")):
                continue
            c = get(i); c["sources"].append("oss")
            c.setdefault("summary", d)
            c.setdefault("cwe", s(g["cwe_id"].iloc[0]))
            c.setdefault("published", s(g["created_at"].iloc[0])[:10])
            prods = sorted({":".join(s(x).split(":")[3:5]) for x in g["cpe_id"] if s(x).startswith("cpe:")})[:8]
            if prods:
                c["affected"] = ", ".join(prods)
    for _, df in read("chuneeb__healthcare-cybersecurity-vulnerabilities-dataset", r"\.csv$"):
        for r in df.to_dict("records"):
            i = s(r.get("CVE_ID"))
            if i.startswith("CVE-"):
                c = get(i); c["sources"].append("healthcare")
                c.setdefault("summary", s(r.get("Description"))); c.setdefault("cvss", s(r.get("CVSS_Score")))
                c["severity"] = s(r.get("Severity")); c.setdefault("vector", s(r.get("Attack_Vector")))
                c.setdefault("cwe", s(r.get("Weakness"))); c["sector"] = "healthcare"
    kev = {}
    for slug, rx, m in (("chuneeb__ai-cybersecurity-threat-dataset-2026", r"2_cve", dict(i="cveID", n="vulnerabilityName", p="product", v="vendorProject", d="shortDescription", a="requiredAction", due="dueDate", r="knownRansomwareCampaignUse")),
                        ("thedevastator__exploring-cybersecurity-risk-via-2022-cisa-vulne", r"enriched", dict(i="cve_id", n="vulnerability_name", p="product", v="vendor_project", d="short_description", a="required_action", due="due_date", r="notes"))):
        for _, df in read(slug, rx):
            df.columns = [str(c).strip() for c in df.columns]
            for r in df.to_dict("records"):
                i = s(r.get(m["i"]))
                if i.startswith("CVE-"):
                    kev[i] = {"name": s(r.get(m["n"])), "vendor": s(r.get(m["v"])), "product": s(r.get(m["p"])), "summary": s(r.get(m["d"])),
                              "required_action": s(r.get(m["a"])), "due": s(r.get(m["due"])), "ransomware": s(r.get(m["r"]))}
    docs, kev_docs = [], []
    for i, c in cves.items():
        k = kev.get(i)
        text = "\n".join(x for x in [c.get("summary", ""),
                                     f"Weakness: {c['cwe']}" if c.get("cwe") else "",
                                     f"CVSS: {c['cvss']}" if c.get("cvss") else "",
                                     f"Attack vector: {c['vector']}" if c.get("vector") else "",
                                     f"Impact: {c['impact']}" if c.get("impact") else "",
                                     f"Affected: {c['affected']}" if c.get("affected") else "",
                                     "Known to be exploited in the wild (CISA KEV)." if k else "",
                                     f"Required action: {k['required_action']}" if k and k["required_action"] else ""] if x)
        docs.append({"id": i, "type": "cve", "title": i, "text": text,
                     "meta": {"cvss": c.get("cvss"), "cwe": c.get("cwe"), "published": c.get("published"), "kev": bool(k), "sources": sorted(set(c["sources"]))}})
    for i, k in kev.items():
        kev_docs.append({"id": i, "type": "kev", "title": f'{k["vendor"]} {k["product"]}: {k["name"]}'.strip(": "),
                         "text": f'{k["summary"]}\nRequired action: {k["required_action"]}\nDue: {k["due"]}', "meta": {"cve": i}})
    return docs, kev_docs


# ---------------------------------------------------------------- CWE
def build_cwe():
    docs = []
    for _, df in read("krooz0__cve-and-cwe-mapping-dataset", r"(HD|RC|SD)_CWEs\.csv$"):
        df.columns = [str(c).strip() for c in df.columns]
        for r in df.to_dict("records"):
            cid = s(r.get("CWE-ID"))
            cid = f"CWE-{cid}" if cid.isdigit() else cid
            name = s(r.get("Name"))
            text = fields(r, [("Abstraction", "Weakness Abstraction"), ("Description", "Description"), ("Details", "Extended Description"),
                              ("Platforms", "Applicable Platforms"), ("Consequences", "Common Consequences"),
                              ("How to detect", "Detection Methods"), ("How to prevent or fix", "Potential Mitigations"),
                              ("Likelihood of exploit", "Likelihood of Exploit")])
            if cid and name:
                docs.append({"id": cid, "type": "cwe", "title": f"{cid}: {name}", "text": text, "meta": {"abstraction": s(r.get("Weakness Abstraction"))}})
    return docs


# ---------------------------------------------------------------- MITRE ATT&CK (STIX)
def build_attack():
    stix = None
    for name, get in iter_files("awasim__attest-attack-harmonized-benchmark"):
        if name.endswith("mitre_attack/enterprise-attack.json"):
            stix = json.loads(get())
            break
    objs = [o for o in stix["objects"] if not o.get("revoked") and not o.get("x_mitre_deprecated")]
    by_id = {o["id"]: o for o in objs}
    mitig = {}
    for o in objs:
        if o["type"] == "relationship" and o.get("relationship_type") == "mitigates" and o["source_ref"] in by_id:
            m = by_id[o["source_ref"]]
            mitig.setdefault(o["target_ref"], []).append(f'{m["name"]}: {s(o.get("description"))}')
    docs = []
    for o in objs:
        ext = next((e for e in o.get("external_references", []) if e.get("source_name") == "mitre-attack"), {})
        eid = ext.get("external_id", "")
        if o["type"] == "attack-pattern":
            tactics = ", ".join(p["phase_name"].replace("-", " ") for p in o.get("kill_chain_phases", []))
            text = "\n".join(x for x in [s(o.get("description")), f"Tactics: {tactics}" if tactics else "",
                                         f'Platforms: {", ".join(o.get("x_mitre_platforms", []))}' if o.get("x_mitre_platforms") else "",
                                         f'How to detect: {s(o.get("x_mitre_detection"))}' if s(o.get("x_mitre_detection")) else "",
                                         "How to mitigate:\n" + "\n".join(mitig[o["id"]][:6]) if o["id"] in mitig else ""] if x)
            docs.append({"id": eid, "type": "attack_technique", "title": f'{eid}: {o["name"]}', "text": text, "meta": {"tactics": tactics}})
        elif o["type"] in ("intrusion-set", "malware", "tool"):
            al = ", ".join(a for a in o.get("aliases", o.get("x_mitre_aliases", [])) if a != o["name"])
            text = "\n".join(x for x in [s(o.get("description")), f"Also known as: {al}" if al else ""] if x)
            docs.append({"id": eid or o["id"], "type": "attack_" + o["type"].replace("-", "_"), "title": f'{eid}: {o["name"]}'.strip(": "), "text": text, "meta": {}})
    return docs


# ---------------------------------------------------------------- scenarios, threat reports, SOC reference
def build_scenarios():
    docs = []
    for _, df in read("tannubarot__cybersecurity-attack-and-defence-dataset", r"Attack_Dataset\.csv$"):
        df.columns = [str(c).strip() for c in df.columns]
        for r in df.to_dict("records"):
            text = fields(r, [("Category", "Category"), ("Attack type", "Attack Type"), ("Scenario", "Scenario Description"),
                              ("Tools used", "Tools Used"), ("Attack steps", "Attack Steps"), ("Target", "Target Type"),
                              ("Vulnerability", "Vulnerability"), ("MITRE technique", "MITRE Technique"), ("Impact", "Impact"),
                              ("How to detect", "Detection Method"), ("Solution", "Solution")])
            docs.append({"id": f'scenario-{s(r.get("ID"))}', "type": "attack_scenario", "title": s(r.get("Title")), "text": text,
                         "meta": {"attack_type": s(r.get("Attack Type")), "mitre": s(r.get("MITRE Technique"))}})
    return docs


def build_threat_reports():
    docs = []
    for _, df in read("chuneeb__ai-cybersecurity-threat-dataset-2026", r"1_otx_threat_intel\.csv$"):
        for r in df.to_dict("records"):
            text = fields(r, [("Summary", "Description"), ("Tags", "Tags"), ("Malware families", "Malware_Families"),
                              ("ATT&CK techniques", "Attack_IDs"), ("Industries", "Industries"), ("Countries", "Countries")])
            docs.append({"id": s(r.get("Pulse_ID")), "type": "threat_report", "title": s(r.get("Title")), "text": text,
                         "meta": {"created": s(r.get("Created"))[:10]}})
    return docs


def build_soc_reference():
    docs = []
    for name, df in read("dianatofficial__cybersecurity-soc-operations-benchmark-2026", r"data/.*\.csv$"):
        if "alert_telemetry" in name or len(df) > 5000:
            continue                                   # large tables are handled as event data
        df.columns = [str(c).strip() for c in df.columns]
        base = os.path.basename(name).replace(".csv", "")
        for n, r in enumerate(df.to_dict("records")):
            text = "\n".join(f"{k.replace('_', ' ')}: {s(v)}" for k, v in r.items() if s(v))
            docs.append({"id": f"{base}-{n}", "type": "soc_reference", "title": base.replace("_", " "), "text": text, "meta": {"table": base}})
    return docs


def build_secops_eval():
    """SecOps benchmark questions. Kept as EVALUATION items: never train on these."""
    docs = []
    for name, get in iter_files("tocharianou__secops-es-benchmark"):
        if "questions/" in name and name.endswith(".json"):
            for q in json.loads(get()):
                docs.append({"id": q.get("id", name), "type": "benchmark_item", "title": f'{q.get("case", "")} {q.get("type", "")}'.strip(),
                             "text": s(q.get("prompt")), "meta": {"case": q.get("case"), "difficulty": q.get("difficulty"),
                                                                  "grading": q.get("grading"), "use": "evaluation_only"}})
    return docs


def build_transcripts():
    """Ransomware incident-report video transcripts (RansKnow). Third-party text: flagged reference-only."""
    docs = []
    for name, get in iter_files("henrykabuye__ransknow-v1"):
        if name.startswith("transcripts/") and name.endswith(".txt"):
            t = s(get().decode("utf-8", "replace"))
            if len(t) > 500:
                ch = name.split("/")[1]
                docs.append({"id": os.path.basename(name)[:-4], "type": "transcript", "title": ch.replace("_", " "),
                             "text": t[:20000], "meta": {"source": ch, "use": "reference_only_check_license"}})
    return docs


def main():
    stats = {}
    cves, kev = build_cves()
    write("cve", cves, stats)
    write("cisa_kev", kev, stats)
    write("cwe", build_cwe(), stats)
    write("mitre_attack", build_attack(), stats)
    write("attack_scenarios", build_scenarios(), stats)
    write("threat_reports", build_threat_reports(), stats)
    write("soc_reference", build_soc_reference(), stats)
    write("secops_benchmark_eval", build_secops_eval(), stats)
    write("ransomware_transcripts", build_transcripts(), stats)
    json.dump(stats, open(os.path.join(DOCS, "docs_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
