"""What to do with each dataset. One dict per cleaned output ("part").

Keys:  name, slug (folder in data/raw), kind (tabular | text | events), domain, files (regex on file path)
       label_col | label_fn | label_by_file | fixed   -> where the label comes from
       binary    -> {raw value: label text}; values not in it are dropped (bad rows)
       drop      -> extra columns to remove (labels that leak, ids)
       names     -> column names for header-less files
       file_splits -> {regex: split}  fixes train/val/test by source file
       role      -> 'train' (default) or 'eval' (a whole dataset kept aside to test on an unseen source)
       cap       -> max rows per label kept (rare classes are always kept whole)
       note      -> anything a user of the data must know
"""
import numpy as np
from extra import (load_network_windows, load_sysmon_xml, load_malapi, load_rejafada, load_npm_code, load_phiusiil, load_sms_spam)

KDD = ("duration protocol_type service flag src_bytes dst_bytes land wrong_fragment urgent hot num_failed_logins "
       "logged_in num_compromised root_shell su_attempted num_root num_file_creations num_shells num_access_files "
       "num_outbound_cmds is_host_login is_guest_login count srv_count serror_rate srv_serror_rate rerror_rate "
       "srv_rerror_rate same_srv_rate diff_srv_rate srv_diff_host_rate dst_host_count dst_host_srv_count "
       "dst_host_same_srv_rate dst_host_diff_srv_rate dst_host_same_src_port_rate dst_host_srv_diff_host_rate "
       "dst_host_serror_rate dst_host_srv_serror_rate dst_host_rerror_rate dst_host_srv_rerror_rate "
       "label difficulty").split()

BM = {0: "benign", 1: "malware"}          # the usual 0/1 coding


def _text(*cols):
    """label_fn helper is not needed for text; text columns are auto-detected in run.py."""
    return cols


PARTS = [
    # ------------------------------------------------------------------ network flows
    dict(name="cicids2017", slug="dhoogla__cicids2017", kind="tabular", domain="network_flow",
         files=r"\.parquet$", label_col="Label", cap=30000),
    dict(name="cicddos2019", slug="dhoogla__cicddos2019", kind="tabular", domain="network_flow",
         files=r"\.parquet$", label_col="Label", cap=30000),
    dict(name="nslkdd", slug="hassan06__nslkdd", kind="tabular", domain="network_flow",
         files=r"(^|/)KDD(Train|Test)\+\.txt$", names=KDD, label_col="label", drop=["difficulty"],
         file_splits={"KDDTest": "test"}, cap=30000,
         note="Official KDDTest+ is kept as the test split."),
    dict(name="nsl_kdd_kaggle", slug="sampadab17__network-intrusion-detection", kind="tabular", domain="network_flow",
         files=r"Train_data\.csv$", label_col="class", note="Test_data.csv has no labels, so it is not used."),
    dict(name="rt_iot2022", slug="supplejade__rt-iot2022real-time-internet-of-things", kind="tabular",
         domain="network_flow", files=r"RT_IOT2022\.csv$", label_col="Attack_type", cap=20000,
         benign_raw=["MQTT_Publish", "Thing_Speak", "Wipro_bulb", "Wipro_bulb_Dataset", "Amazon-Alexa"],
         note="MQTT/Thing_Speak/Wipro/Alexa are normal IoT traffic, labelled benign."),
    dict(name="ugransome", slug="nkongolo__ugransome-dataset", kind="tabular", domain="network_flow",
         files=r"final\(2\)\.csv$", label_col="Threats", role="eval",
         drop=["Family", "Prediction", "SeddAddress", "ExpAddress", "IPaddress"], cap=20000,
         note="Kept aside as an unseen-source test set, but weak: after dropping address columns, 8076 of 13390 distinct feature rows carry more than one label, so features barely determine the label. Family/Prediction dropped: they reveal the label."),
    dict(name="android_flows", slug="subhajournal__android-malware-detection", kind="tabular", domain="network_flow",
         files=r"Android_Malware\.csv$", label_col="Label", cap=20000,
         note="Families: adware, scareware, SMS malware, plus benign."),
    dict(name="firewall_actions", slug="tunguz__internet-firewall-data-set", kind="tabular", domain="firewall",
         files=r"log2\.csv$", label_col="Action", raw_labels_only=True,
         note="Label is the firewall's decision (allow/deny/drop/reset), not 'attack'."),
    # ------------------------------------------------------------------ files: PE / PDF / memory / android / firmware
    dict(name="pe_malware_benign", slug="greenwarbler__malware-benignpe-files", kind="tabular", domain="pe_file",
         files=r"\.csv$", label_col="Malware", binary=BM,
         note="Same data as amauricio/pe-files-malwares, which is skipped as a duplicate. urls_706k (zishnusarker) is also skipped: identical to sid321axn/malicious-urls-dataset."),
    dict(name="pe_ransomware", slug="amdj3dax__ransomware-detection-data-set", kind="tabular", domain="pe_file",
         files=r"data_file\.csv$", label_fn=lambda d: np.where(d["Benign"] == 1, "benign", "ransomware"),
         drop=["Benign"], cap=30000),
    dict(name="clamp", slug="saurabhshahane__classification-of-malwares", kind="tabular", domain="pe_file",
         files=r"ClaMP_Integrated.*\.csv$", label_col="class", binary=BM),
    dict(name="pe_imports", slug="ang3loliveira__malware-analysis-datasets-top1000-pe-imports", kind="tabular",
         domain="pe_file", files=r"\.csv$", label_col="malware", binary=BM, cap=30000),
    dict(name="api_sequences", slug="ang3loliveira__malware-analysis-datasets-api-call-sequences", kind="tabular",
         domain="api_sequence", files=r"\.csv$", label_col="malware", binary=BM, cap=30000),
    dict(name="pe_as_image", slug="ang3loliveira__malware-analysis-datasets-raw-pe-as-image", kind="tabular",
         domain="pe_image", files=r"\.csv$", label_col="malware", binary=BM,
         note="Pixel values of the file bytes: only useful for an image model."),
    dict(name="windows_pe_header", slug="joebeachcapital__windows-malwares", kind="tabular", domain="pe_file",
         files=r"PE_Header\.csv$", label_fn=lambda d: np.where(d["Type"] == 0, "benign", "malware"),
         drop=["Type"], note="Type 0 is read as benign; the dataset page does not document the other codes."),
    dict(name="windows_dlls", slug="joebeachcapital__windows-malwares", kind="tabular", domain="pe_file",
         files=r"DLLs_Imported\.csv$", label_fn=lambda d: np.where(d["Type"] == 0, "benign", "malware"),
         drop=["Type"], cap=30000),
    dict(name="malmem2022", slug="luccagodoy__obfuscated-malware-memory-2022-cic", kind="tabular",
         domain="memory_dump", files=r"\.csv$",
         label_fn=lambda d: d["Category"].astype(str).str.split("-").str[0], drop=["Category", "Class"]),
    dict(name="pdf_evasive2022", slug="dhoogla__cic-evasive-pdfmal2022", kind="tabular", domain="pdf_file",
         files=r"\.parquet$", label_col="Class", binary={"Malicious": "malware", "Benign": "benign"}),
    dict(name="pdf_evasive_samples", slug="fouadtrad2__evasive-pdf-samples", kind="tabular", domain="pdf_file",
         files=r"\.csv$", fixed="malware", drop=["class"], cap=30000,
         note="All rows are malicious (no benign). Positive examples only."),
    dict(name="malpdf_fs31", slug="dooschoi__malpdf-efs-malicious-pdf-enhanced-feature-set", kind="tabular",
         domain="pdf_file", files=r"FS31/.*\.csv$", label_col="class", drop=["class"],
         label_fn=lambda d: np.where(d["class"].astype(str) == "benign", "benign", "malware")),
    dict(name="malpdf_fs43", slug="dooschoi__malpdf-efs-malicious-pdf-enhanced-feature-set", kind="tabular",
         domain="pdf_file", files=r"FS43/.*\.csv$", label_col="class", drop=["class"],
         label_fn=lambda d: np.where(d["class"].astype(str) == "benign", "benign", "malware")),
    dict(name="android_drebin", slug="shashwatwork__android-malware-dataset-for-machine-learning", kind="tabular",
         domain="android_app", files=r"drebin.*\.csv$", label_col="class", binary={"B": "benign", "S": "malware"}),
    dict(name="websites", slug="xwolf12__malicious-and-benign-websites", kind="tabular", domain="website",
         files=r"dataset\.csv$", label_col="Type", binary={0: "benign", 1: "malware"}),
    dict(name="phishing_features", slug="shashwatwork__phishing-dataset-for-machine-learning", kind="tabular",
         domain="url_features", files=r"\.csv$", label_col="CLASS_LABEL", binary={0: "benign", 1: "phishing"}),
    dict(name="elf_firmware", slug="sanjayrohith__elf-firmware-static-summary-features", kind="tabular",
         domain="elf_file", files=r"\.csv$", label_col="source_class", drop=["binary_label", "source_target"],
         cap=20000),
    dict(name="malware_event_sequences", slug="surapitthaibkhuang__malware-eventid-time-series-dataset-by-sysmon-log",
         kind="tabular", domain="event_sequence", files=r"\.csv$", label_col="malware_class",
         drop=["malware_name"], note="61 rows only."),
    # ------------------------------------------------------------------ labelled text
    dict(name="urls_phish", slug="sid321axn__malicious-urls-dataset", kind="text", domain="url",
         files=r"\.csv$", label_col="type", cap=60000),
    dict(name="urls_phishing_sites", slug="taruntiwarihp__phishing-site-urls", kind="text", domain="url",
         files=r"\.csv$", label_col="Label", binary={"good": "benign", "bad": "phishing"}, cap=60000),
    dict(name="urls_phiusiil", slug="ndarvind__phiusiil-phishing-url-dataset", kind="text", domain="url", loader=load_phiusiil, cap=40000,
         note="Added for v6 to give the model a third, newer URL source. Scheme and 'www.' stripped from both classes (see load_phiusiil)."),
    dict(name="sms_spam", slug="uciml__sms-spam-collection-dataset", kind="text", domain="sms", loader=load_sms_spam, cap=60000,
         note="Added for v6: text messages, for the phone app. Same messages as galactus007/sms-smishing-collection-data-set (skipped as a duplicate)."),
    dict(name="sqli_v1", slug="syedsaqlainhussain__sql-injection-dataset", kind="text", domain="payload",
         files=r"\.csv$", label_col="Label", binary={0: "benign", 1: "sqli"}, cap=60000,
         note="Rows whose label is not 0/1 (broken lines) are dropped."),
    dict(name="sqli_v2", slug="sajid576__sql-injection-dataset", kind="text", domain="payload",
         files=r"\.csv$", label_col="Label", binary={0: "benign", 1: "sqli"}, cap=60000),
    dict(name="xss", slug="syedsaqlainhussain__cross-site-scripting-xss-dataset-for-deep-learning", kind="text",
         domain="payload", files=r"\.csv$", label_col="Label", binary={0: "benign", 1: "xss"}, cap=60000),
    dict(name="phishing_emails", slug="naserabdullahalam__phishing-email-dataset", kind="text", domain="email",
         files=r"(^|/)phishing_email\.csv$", label_col="label", binary={0: "benign", 1: "phishing"}, cap=60000,
         note="The other six csv files are subsets of this combined one, so they are skipped."),
    # ------------------------------------------------------------------ events / logs
    dict(name="beth", slug="katehighnam__beth-dataset", kind="events", domain="host_events",
         files=r"labelled_(training|testing|validation)_data\.csv$",
         label_fn=lambda d: np.where(d["evil"] == 1, "malware", np.where(d["sus"] == 1, "suspicious", "benign")),
         drop=["evil", "sus"], cap=40000, file_splits={"training": "train", "testing": "test", "validation": "val"},
         note="Official train/test/validation files. Malicious (evil) rows appear only in the test file by design (distribution shift)."),
    dict(name="sysmon_benign", slug="ramachandrabharadwaj__sysmon-csv-ds", kind="events", domain="host_events",
         files=r"benign_logs\.csv$", fixed="benign", drop=["label"], cap=40000),
    dict(name="sysmon_malicious", slug="ramachandrabharadwaj__sysmon-csv-ds", kind="events", domain="host_events",
         files=r"malicious_logs\.csv$", fixed="malware", drop=["label"], cap=40000),
    dict(name="honeypot_aws", slug="casimian2000__aws-honeypot-attack-data", kind="events", domain="honeypot",
         files=r"\.csv$", fixed="attack", cap=40000, note="Every row is an attack by definition (honeypot)."),
    dict(name="honeypot_logs", slug="lougarou__honeypot-attack-logs", kind="events", domain="honeypot",
         files=r"\.csv$", fixed="attack", cap=40000, note="Every row is an attack by definition (honeypot)."),
    dict(name="honeypot_dionaea", slug="startingsecurity__cybersecurity-honeypot-attacks", kind="events",
         domain="honeypot", files=r"\.csv$", fixed="attack", cap=40000),
    dict(name="firewall_logs", slug="sondosaabed__firewall-logs", kind="events", domain="firewall",
         files=r"\.csv$", unlabeled=True),
    dict(name="synthetic_attacks", slug="teamincribo__cyber-security-attacks", kind="events", domain="network_events",
         files=r"\.csv$", label_col="Attack Type", cap=20000,
         note="Synthetic data with near-uniform labels. Not for training detectors; fine for wording and structure."),
    dict(name="intrusion_sessions", slug="dnkumars__cybersecurity-intrusion-detection-dataset", kind="events",
         domain="network_events", files=r"\.csv$", label_col="attack_detected", binary={0: "benign", 1: "attack"},
         note="Looks synthetic. Treat results on it with care."),
    dict(name="soc_alerts", slug="dianatofficial__cybersecurity-soc-operations-benchmark-2026", kind="events",
         domain="soc_alerts", files=r"data/soc_alert_telemetry\.csv$",
         label_fn=lambda d: np.where(d["true_incident"] == 1, "other_attack", "benign"), drop=["true_incident"],
         cap=40000, note="Synthetic SOC alerts (technique, tactic, severity, analyst time, cost). For triage wording and costs, not detection."),
    dict(name="global_threat_stats", slug="atharvasoundankar__global-cybersecurity-threats-2015-2024", kind="events",
         domain="incident_stats", files=r"\.csv$", label_col="Attack Type",
         note="Yearly incident statistics by country and industry, not network or host data."),
    dict(name="network_windows", slug="trenttzzz__4-class-network-intrusion-dataset", kind="tabular",
         domain="network_window", loader=load_network_windows, cap=30000,
         file_splits={"^train$": "train", "test": "test"},
         note="Per-time-window features (flows, logins, http failures) with 4 classes. Uses the official train/test split."),
    dict(name="attest_alerts", slug="awasim__attest-attack-harmonized-benchmark", kind="events", domain="alerts",
         files=r"data/alerts/.*\.parquet$", label_fn=lambda d: np.where(d["y_attack"] == 1, "other_attack", "benign"),
         drop=["y_attack"], rename={"domain": "source_domain"}, cap=40000,
         note="Wazuh and other detector alerts from multi-step attack scenarios, with the ATT&CK tactics/techniques."),
    dict(name="sysmon_xml", slug="ramachandrabharadwaj__sysmon", kind="events", domain="host_events",
         loader=load_sysmon_xml, cap=40000, note="Parsed from Windows Sysmon XML; label from the folder (benign vs malware)."),
    dict(name="malapi2019", slug="focatak__malapi2019", kind="tabular", domain="api_sequence", loader=load_malapi,
         cap=30000, note="First 1000 API-call ids per sample; label is the malware family."),
    dict(name="rejafada", slug="joebeachcapital__rejafada", kind="tabular", domain="jar_file", loader=load_rejafada,
         cap=30000),
    dict(name="npm_code", slug="gymprathap__malicious-npm-package-detection-dataset", kind="text", domain="js_code",
         loader=load_npm_code, keep_layout=True, cap=60000,
         note="JavaScript/TypeScript source of benign vs malicious npm packages (first 6000 chars of each file)."),
]
