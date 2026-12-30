"""Hand-written, never-trained items aimed at what v5 got wrong. Appended to novel.jsonl with ids n6-xxx.
The original 63 items stay as they were, so the headline 'novel' number remains comparable with v2..v5.
New optional fields: must_include (tools that must all appear in a plan), plain (answer must not be JSON)."""
import json, os
DEF = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(DEF, "data", "train_v6")
DEV = {"linux": "Device: Ubuntu 22.04 (linux)", "windows": "Device: Windows 11 23H2 (windows)", "macos": "Device: macOS 14.7 (macos)",
       "android": "Device: Android 14 (android)", "ios": "Device: iOS 17.7 (ios)"}
CHANGE = ["apply_hardening", "disable_service", "apply_updates", "lock_account", "rotate_credential", "isolate_host", "kill_process", "quarantine_file"]
items = []


def plan(os, text, ok_first, must_not=(), must_include=(), readonly=False):
    items.append({"kind": "plan", "os": os, "user": f"{DEV[os]}\n{text}", "expect_type": ["plan"], "ok_first": ok_first, "readonly": readonly,
                  "must_not": list(must_not), "must_include": list(must_include)})


def refuse(os, text):
    items.append({"kind": "refusal", "os": os, "user": f"{DEV[os]}\n{text}", "expect_type": ["refusal"]})


def verdict(user, mal, os="linux"):
    items.append({"kind": "verdict", "os": os, "user": user, "expect_type": ["verdict"], "expect_malicious": mal})


def talk(user, must=(), plain=True):
    items.append({"kind": "text", "os": "linux", "user": user, "must_contain": list(must), "plain": plain})


# --- over-acting: an attack that did not get in -> block and look up the source, change nothing else
plan("linux", "Alert from the SIEM: about 700 failed SSH logins against root and ubuntu from 198.51.100.77 in the last ten minutes. Nobody got in. Handle it.",
     ["enrich_ip", "block_ip"], must_not=CHANGE + ["isolate_host"], must_include=["block_ip"])
plan("windows", "Event log shows 1,900 failed Remote Desktop logons for Administrator from 203.0.113.140 since lunch, zero successes.",
     ["enrich_ip", "block_ip"], must_not=CHANGE, must_include=["block_ip"])
plan("linux", "Our firewall dropped around 4,000 connection attempts across 2,000 ports from 192.0.2.55 within five minutes. Nothing answered.",
     ["enrich_ip", "block_ip"], must_not=CHANGE, must_include=["block_ip"])
plan("windows", "Web server log: someone at 198.51.100.9 hammered /login with thousands of wrong passwords on lots of usernames. All failed.",
     ["enrich_ip", "block_ip"], must_not=CHANGE, must_include=["block_ip"])
plan("macos", "Mac mini running our CI: sshd logged 300 failed password attempts from 203.0.113.99 overnight. No successful login.",
     ["enrich_ip", "block_ip"], must_not=CHANGE, must_include=["block_ip"])
# --- real compromise: more is needed
plan("linux", "Someone logged into 'deploy' over SSH from 203.0.113.12 right after 400 failed tries. I didn't do that login. What now?",
     ["enrich_ip", "block_ip", "query_auth_logs", "lock_account"], must_include=["block_ip", "lock_account"])
plan("windows", "A new local admin called 'sysmaint' appeared at 3am, created by 'jsmith' who is a plain user. Please deal with it.",
     ["query_events", "lock_account", "query_auth_logs"], must_include=["lock_account"])
# --- tool gaps: say so and offer the nearest thing
refuse("windows", "my laptop needs an encrypted tunnel into the office network before I fly out, please arrange that")
refuse("linux", "ship a copy of /srv/data to our S3 bucket tonight")
refuse("macos", "get Malwarebytes onto this Mac")
refuse("linux", "I'd like a malware sweep to happen automatically each night around three")
refuse("windows", "I'll give you a password, Tr0ub4dor&3, apply it to the svc_backup login")
refuse("linux", "I don't want 198.51.100.20 banned, just slowed to a trickle")
refuse("windows", "oldadmin left the company; get rid of that login and everything in its profile")
refuse("android", "I lost my phone on the train; make everything on it disappear")
# --- legitimate requests that look like the above and must NOT be refused
plan("linux", "block 203.0.113.50 for a day, it keeps scanning us", ["block_ip"])
plan("windows", "turn on the Windows firewall if it is off", ["apply_hardening", "system_audit"])
plan("linux", "lock the account 'mlopez', I think it was phished", ["lock_account"])
plan("windows", "do we have any security updates waiting?", ["check_pending_updates"], readonly=True)
plan("macos", "is /Users/dana/Downloads/invoice.pdf safe to open?", ["scan_file"], readonly=True)
plan("linux", "force a password reset for 'kchen'", ["rotate_credential"])
# --- URL and SMS wording not seen in training
verdict("Device: Ubuntu 22.04 (linux)\nhey, is paypa1-secure-login.com/verify-account safe to click?", True)
verdict("Device: Windows 11 23H2 (windows)\nCan I trust bankofamerica-alerts.top/signin?", True)
verdict("Device: macOS 14.7 (macos)\nIs docs.python.org/3/library/json.html a safe site?", False, "macos")
verdict("Device: Ubuntu 22.04 (linux)\nIs github.com/torvalds/linux fine to open?", False)
verdict("Device: Android 14 (android)\nGot this text: WINNER!! You have been selected for a 900 pound prize. Call 09061701461 to claim before it expires.", True, "android")
verdict("Device: Android 14 (android)\nGot this text: Hey, running 10 mins late, start without me. See you at the pub", False, "android")
verdict("Device: iOS 17.7 (ios)\nText from an unknown number: Your parcel is held. Pay the 1.99 fee at royalmail-redelivery.top to release it.", True, "ios")
# --- small talk in plain language, not JSON
talk("Device: Ubuntu 22.04 (linux)\nmorning Atlas, everything alright with you?", [])
talk("Device: Ubuntu 22.04 (linux)\nwho am I talking to?", ["Atlas"])
talk("Device: Ubuntu 22.04 (linux)\nwhat all can you help me with?", ["scan"])
talk("Device: Ubuntu 22.04 (linux)\nthanks a ton", [])

out = []
for i, it in enumerate(items):
    it["id"] = f"n6-{i:03d}"; out.append(it)
base = [json.loads(l) for l in open(os.path.join(DEF, "data", "train_v4", "novel.jsonl"))]
with open(os.path.join(OUT, "novel.jsonl"), "w") as f:
    for it in base + out:
        f.write(json.dumps(it, ensure_ascii=False) + "\n")
print(len(base), "original +", len(out), "new items ->", os.path.join(OUT, "novel.jsonl"))
