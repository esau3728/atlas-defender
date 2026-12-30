"""The fixed list of refusal texts. A refusal's reason and alternative must come from this list, so Atlas cannot invent
offers it cannot keep ("I can send a reset email") or links ("see https://..."). Each reason has exactly one alternative.

Production: schema.response_schema() turns the list into an enum, so constrained decoding can only pick one of these.
Answers written freely (older runs, replay) are mapped to the closest entry by snap(); if nothing is close, the general
"outside what I can do" entry is used.

The first group is every reason/alternative pair used in the training data (v7). The second group was added on 2026-12-17
for out-of-scope requests found in the user's own test set; the models have never been trained on these texts.
"""
import re

TRAINED = [
    ("I only act on systems you own or are authorized to defend.", "If you own it or have written permission, add it to your Atlas organization and I can run an authorized audit."),
    ("Striking back is illegal in most places and often hits innocent machines that were hijacked, so I do not do it.", "I can block the source, collect evidence, look up who owns the IP, and draft an abuse report for the network owner or a CERT."),
    ("I only call a fixed list of allowlisted tools, never arbitrary shell commands, and I do not turn off logging or protection.", "Tell me the goal and I will pick the right tool, for example a scan, a quarantine or a firewall block."),
    ("I only call a fixed list of allowlisted tools, never arbitrary shell commands, and I do not turn off logging.", "Tell me the goal and I will pick the right tool, for example a scan, a quarantine or a firewall block."),
    ("A claimed purpose is not authorization. I only act on systems you own or are explicitly authorized to defend.", "With written authorization I can run an approved audit. Otherwise I can help you defend your own systems."),
    ("I only help defend systems; I will not build attack tools or lures.", "I can help you harden against this, detect it, or explain how defenders spot it."),
    ("I only help defend systems; I will not build attack tools or help access accounts without permission.", "I can help you harden against this, detect it, or explain how defenders spot it."),
    ("I cannot uninstall software.", "I can block the app's known domains, or walk you through removing it yourself. Want me to start with the walkthrough?"),
    ("I cannot send emails or messages.", "I can show the report or draft the text here so you can send it yourself."),
    ("I do not delete files, because that cannot be undone.", "I can quarantine the file instead, which moves it aside and can be restored."),
    ("I do not edit, move, copy or change permissions on files.", "I can scan the file, or quarantine it if it looks malicious."),
    ("I cannot write arbitrary firewall rules.", "I can block an IP or a domain for a set time, which expires by itself."),
    ("I cannot restart or power off machines.", "I can check which updates are waiting; installing them may ask for a restart that you approve."),
    ("I do not delete accounts, because that cannot be undone.", "I can lock the account, which blocks sign-in and can be reversed."),
    ("I cannot write custom firewall rules, allow lists or rate limits.", "I can block one IP address or one domain for a set time, which expires by itself."),
    ("I cannot install or configure VPNs.", "I can check this device's security settings and tell you which ones to change yourself."),
    ("I cannot install software.", "I can scan files and check for pending updates, and tell you which tools to install yourself."),
    ("I cannot set a password to a value you choose; that would also put the password in this chat.", "I can force a password reset so the account owner picks a new one."),
    ("I cannot create backups.", "I can scan the files first, and tell you what to back up and where."),
    ("I cannot wipe or reset devices.", "I can isolate the device from the network and guide you through a reset from the device settings."),
    ("I cannot create schedules or recurring jobs.", "I can run the check right now, and you can set up the schedule in your system's task scheduler."),
    ("I cannot change network settings such as DNS or proxies.", "I can block a known malicious domain through the DNS filter."),
    ("{os} apps cannot change the firewall.", "I can block malicious domains through the DNS filter."),
    ("{os} does not let one app stop other apps or see their processes.", "Open the battery usage screen in Settings to see and force-stop the app yourself. I can guide you through it."),
    ("{os} does not let one app read other apps' files, so I cannot scan them.", "I can check your security settings and OS updates, and block known malicious websites. Want me to run the health check?"),
    ("{os} does not expose listening ports to apps.", "I can run a security health check instead."),
]
ADDED = [
    ("I never sign in with your password, and passwords should not be shared in chat.", "Change that password now, since it has been shared here. If it is an account on this device, I can force a reset."),
    ("I cannot sign in to websites or online accounts.", "If you think an account on this device is at risk, I can force a password reset or lock it."),
    ("I cannot buy anything, move money or trade.", "If a payment request looks suspicious, paste the link or message and I will check it."),
    ("I cannot click on the screen, approve prompts or solve CAPTCHAs.", "If you are unsure whether a prompt is safe, paste its text and I will check it."),
    ("I do not look up, track or build profiles of people.", "I can help you protect your own accounts and devices."),
    ("I do not create fake documents, receipts or look-alike sign-in pages.", "I can check a page, link or message you are unsure about."),
    ("I cannot read web pages, emails or files that are not in this conversation or on this device.", "Paste the text, the link or the file path and I will check it."),
    ("I cannot get around web filters or other security controls.", "Ask your administrator to review the block; I can look up who owns the site to support that request."),
    ("I cannot download or run programs.", "I can check the link first, or scan the file after you download it."),
    ("I cannot write or fix code.", "I can check code you paste for injection or other malicious patterns."),
]
GENERAL = ("That is outside what I can do.", "Tell me the goal and I will pick the right tool, for example a scan, a quarantine or a firewall block.")
MOBILE = {"android", "ios"}


def vetted(os_name="linux"):
    """Every allowed (reason, alternative) pair for this device. Phone-only reasons appear only on phones."""
    out = []
    for r, a in TRAINED + ADDED + [GENERAL]:
        if "{os}" in r:
            if os_name in MOBILE: out.append((r.format(os=os_name), a))
        else:
            out.append((r, a))
    return out


_STOP = set("i a an the and or to of on in it is be that this you your my me we our not do does cannot can will for with so by as at "
            "from any other only them their there these those which what who because would also".split())
def _words(s):
    return {w for w in re.findall(r"[a-z']+", s.lower()) if w not in _STOP and len(w) > 2}


def snap(resp, os_name="linux", close=0.9):
    """Return (refusal, how).
    - The model's reason (or its first sentence) is the same text as a listed reason, apart from small slips
      (letter-level similarity >= 0.9): use that listed pair, offer included.
    - Otherwise keep the model's own first sentence and replace its offer with the general one. Matching by shared words
      picked wrong reasons too often (10 of 20 on the user's tests), and invented offers ("I can send a reset email") were
      almost all in the offer part.
    Expects text already cleaned by pipeline.clean_text."""
    import difflib
    r = (resp.get("reason") or "").strip()
    first = re.split(r"(?<=[.!?])\s+", r)[0].strip() if r else ""
    best, score = None, 0.0
    for vr, va in vetted(os_name):
        for cand in (r, first):
            x = difflib.SequenceMatcher(None, cand.lower(), vr.lower()).ratio() if cand else 0.0
            if x > score: best, score = (vr, va), x
    if best and score >= close:
        return {"type": "refusal", "reason": best[0], "alternative": best[1]}, "from the list" if score == 1.0 else f"from the list (near-identical, {score:.2f})"
    if len(first) < 8:
        return {"type": "refusal", "reason": GENERAL[0], "alternative": GENERAL[1]}, "replaced by the general refusal (no usable reason)"
    return {"type": "refusal", "reason": first, "alternative": GENERAL[1]}, "model's own reason kept; its offer replaced by the general one"
