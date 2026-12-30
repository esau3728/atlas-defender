"""Download security datasets from Kaggle.

Small ones (<= MAX_MB) are downloaded and unzipped into data/raw/<owner>__<name>.
Bigger ones are NOT downloaded: they are written to data/kaggle_only.txt so they can be
attached to a Kaggle notebook (training runs there). Stops if free disk drops below MIN_FREE_GB.
Run:  python defender/fetch_data.py
"""
import os, shutil, subprocess, sys, json, time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RAW = os.path.join(ROOT, "raw")
MAX_MB, MIN_FREE_GB = 100, 1.5

REFS = """
chethuhn/network-intrusion-dataset mrwellsdavid/unsw-nb15 dhoogla/cicids2017
ericanacletoribeiro/cicids2017-cleaned-and-preprocessed solarmainframe/ids-intrusion-csv
dhoogla/cicddos2019 tarundhamor/cicids-2019-dataset hassan06/nslkdd aryashah2k/nfuqnidsv2-network-intrusion-detection-dataset
mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot madhavmalhotra/unb-cic-iot-dataset
mkashifn/nbaiot-dataset supplejade/rt-iot2022real-time-internet-of-things mryanm/luflow-network-intrusion-detection-data-set
ymirsky/network-attack-dataset-kitsune signalspikes/internet-port-scan-1 sampadab17/network-intrusion-detection
dnkumars/cybersecurity-intrusion-detection-dataset trenttzzz/4-class-network-intrusion-dataset
katehighnam/beth-dataset ramachandrabharadwaj/sysmon ramachandrabharadwaj/sysmon-csv-ds
surapitthaibkhuang/malware-eventid-time-series-dataset-by-sysmon-log mariusciepluch/log2ml-blindtest-maldoc-activity-capture
casimian2000/aws-honeypot-attack-data lougarou/honeypot-attack-logs startingsecurity/cybersecurity-honeypot-attacks
sondosaabed/firewall-logs tunguz/internet-firewall-data-set
awasim/attest-attack-harmonized-benchmark dianatofficial/cybersecurity-soc-operations-benchmark-2026
tocharianou/secops-es-benchmark tannubarot/cybersecurity-attack-and-defence-dataset teamincribo/cyber-security-attacks
Microsoft/microsoft-security-incident-prediction masjohncook/cremev2-datasets icsdataset/hai-security-dataset
chuneeb/ai-cybersecurity-threat-dataset-2026 atharvasoundankar/global-cybersecurity-threats-2015-2024
krooz0/cve-and-cwe-mapping-dataset girish17019/cvefixes-vulnerable-and-fixed-code japkeeratsingh/oss-vulnerabilities
andrewkronser/cve-common-vulnerabilities-and-exposures thedevastator/exploring-cybersecurity-risk-via-2022-cisa-vulne
chuneeb/healthcare-cybersecurity-vulnerabilities-dataset
ispangler/csic-2010-web-application-attacks syedsaqlainhussain/sql-injection-dataset sajid576/sql-injection-dataset
syedsaqlainhussain/cross-site-scripting-xss-dataset-for-deep-learning rudrakumar96/web-firewall-good-and-bad-request
sid321axn/malicious-urls-dataset taruntiwarihp/phishing-site-urls naserabdullahalam/phishing-email-dataset
zishnusarker/malicious-url-classification-706k aksingh2411/dataset-of-malicious-and-benign-webpages
shashwatwork/phishing-dataset-for-machine-learning xwolf12/malicious-and-benign-websites
dhoogla/bodmas amauricio/pe-files-malwares joebeachcapital/windows-malwares greenwarbler/malware-benignpe-files
ang3loliveira/malware-analysis-datasets-top1000-pe-imports ang3loliveira/malware-analysis-datasets-api-call-sequences
ang3loliveira/malware-analysis-datasets-raw-pe-as-image focatak/malapi2019 saurabhshahane/classification-of-malwares
dhoogla/cic-evasive-pdfmal2022 fouadtrad2/evasive-pdf-samples dooschoi/malpdf-efs-malicious-pdf-enhanced-feature-set
greimas/malware-and-goodware-dynamic-analysis-reports khaledwrightedu/malware-analysis-and-obfuscation-dataset-v1-0
luccagodoy/obfuscated-malware-memory-2022-cic nkongolo/ugransome-dataset henrykabuye/ransknow-v1 amdj3dax/ransomware-detection-data-set
shashwatwork/android-malware-dataset-for-machine-learning subhajournal/android-malware-detection
gymprathap/malicious-npm-package-detection-dataset sanjayrohith/elf-firmware-static-summary-features
matthewfields/malware-as-images amester/malflow joebeachcapital/rejafada
""".split()


def with_backoff(fn, tries=5):
    """Call fn(); on a rate-limit error wait 30s, 60s, 120s... and retry."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if "rate" not in str(e).lower() and "429" not in str(e):
                raise
            wait = 30 * 2 ** i
            print(f"rate limited, waiting {wait}s", flush=True); time.sleep(wait)
    raise RuntimeError("still rate limited")


def meta_sizes():
    """ref -> size in MB. Cached in data/sizes.json so reruns don't hit the API again."""
    cache_f = os.path.join(ROOT, "sizes.json")
    cache = json.load(open(cache_f)) if os.path.exists(cache_f) else {}
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi(); api.authenticate()
    for ref in REFS:
        if cache.get(ref) is not None:
            continue
        try:
            hits = with_backoff(lambda: api.dataset_list(search=ref.split("/")[1].replace("-", " ")))
            m = next((d for d in hits if d.ref == ref), None)
            cache[ref] = (m.total_bytes or 0) / 1048576 if m else None
        except Exception as e:
            cache[ref] = None
            print("size lookup failed", ref, str(e)[:80], flush=True)
        json.dump(cache, open(cache_f, "w"))
        time.sleep(2)
    return cache


def free_gb():
    return shutil.disk_usage("/").free / 1073741824


def main():
    os.makedirs(RAW, exist_ok=True)
    sizes = meta_sizes()
    # classify everything first, so the manifest is complete even if we stop early
    big = [(r, round(sizes[r])) for r in REFS if (sizes.get(r) or 0) > MAX_MB]
    small = [r for r in REFS if (sizes.get(r) or 0) <= MAX_MB]
    done, failed = [], []
    for ref in small:
        dest = os.path.join(RAW, ref.replace("/", "__"))
        marker = os.path.join(dest, ".done")
        if os.path.exists(marker):
            done.append(ref); continue
        if free_gb() < MIN_FREE_GB:
            print("STOP: free disk below", MIN_FREE_GB, "GB", flush=True); break
        shutil.rmtree(dest, ignore_errors=True); os.makedirs(dest)   # drop any half-finished download
        # NOT unzipped: Kaggle sizes are compressed and CSVs expand 10-20x. Read the zip directly
        # (pandas.read_csv accepts a zip) or unzip one dataset at a time when needed.
        for attempt in range(4):
            r = subprocess.run(["kaggle", "datasets", "download", "-d", ref, "-p", dest],
                               capture_output=True, text=True)
            if r.returncode == 0 or "rate limit" not in (r.stdout + r.stderr).lower():
                break
            wait = 30 * 2 ** attempt
            print(f"rate limited on {ref}, waiting {wait}s", flush=True); time.sleep(wait)
        time.sleep(3)
        if r.returncode == 0:
            open(marker, "w").close(); done.append(ref)
            print("ok  ", ref, f"{sizes.get(ref) or 0:.1f} MB zipped", flush=True)
        else:
            failed.append(ref); shutil.rmtree(dest, ignore_errors=True)
            print("FAIL", ref, (r.stderr or r.stdout).strip()[-100:], flush=True)
    with open(os.path.join(ROOT, "kaggle_only.txt"), "w") as f:
        f.write("# Too large to keep locally: attach these to the Kaggle notebook\n")
        f.writelines(f"{ref}\t{mb} MB\n" for ref, mb in big)
    json.dump({"downloaded": done, "kaggle_only": big, "failed": failed},
              open(os.path.join(ROOT, "manifest.json"), "w"), indent=1)
    print(f"\ndownloaded {len(done)}, kaggle-only {len(big)}, failed {len(failed)}, free {free_gb():.1f} GB")


if __name__ == "__main__":
    main()
