"""Viral talking clips for the girls to remake (2026-12-01).

The user, on the talks: "the video gen is good.. but the actual content is not", and picked
remaking real girls' talking TikToks that already went viral (a Viggle Remake of one was "the
best so far"), found automatically. Each talk slot the Worker queues becomes a 🎭 recreate with
no link (job["auto"]); persona/jobs.py asks this module for the clip:

  1. the creators below (young women talking straight to the phone, 6-15s clips), listed with
     yt-dlp (persona/ttstats.py, free, no login)
  2. recent videos doing well for their account: posted 1h-21 days ago, 8-15s (2026-12-01: "5 seconds is sometimes too short"; one Remake window holds 14.3s), views at least
     twice the account's median and PICK_MIN_VIEWS, the creator's own sound, "original sound" (a song means lip-sync
     or a dance, and its music isn't hers to repost), never one used before
  3. best first (views, newer a bit ahead); each is downloaded and checked before it's taken:
     one continuous shot, one woman's face clearly in most frames, and real speech (Whisper)

    python -m persona.remakepicks          # list today's candidates, nothing downloaded
"""
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import config

# 2026-12-03: the creators of the clips the user remade by hand (Telegram links in both channels),
# whose remakes "look very good now in aibeauty": pretty girls doing trends (outfits, poses,
# lip-syncs, small dances). The first list was comedy talkers (@girlwithnojob in bed: "the video
# trend base was badly chosen"). Checked with yt-dlp: each had recent clips passing the filters
# below. More come from Telegram ("add @name").
ACCOUNTS = ["jinn_k3", "kristina1993tina", "opalka.aleksandra", "ykxjtsss", "lina.marie780", "nataliireynoldss",
            "vertederodebelu", "demibagby", "triniwc", "looadiingggg", "mia.crtr07"]

PICK_MIN_VIEWS = 15_000
USED = config.home() / "remake-picks-used.json"
PICKED = config.home() / "remake-picks-history.json"  # [{account, line}] of clips remade, newest last


def log(msg):
    print(f"[persona.remakepicks] {msg}", flush=True)


def _used():
    try:
        return set(json.loads(USED.read_text()))
    except (OSError, ValueError):
        return set()


def _mark(vid):
    USED.write_text(json.dumps(sorted(_used() | {vid})[-2000:]))


def _added():
    """Accounts added from Telegram ("add @name" in either channel, worker onAccountsRequest)."""
    import urllib.request
    try:
        req = urllib.request.Request(config.env("PERSONA_WORKER_URL").rstrip("/") + "/persona/admin/laptop/remakeaccounts",
                                     headers={"Authorization": f"Bearer {config.env('PERSONA_ADMIN_SECRET')}",
                                              "User-Agent": "mpt-persona-agent/1.0"})
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read()).get("accounts") or []
    except Exception as e:
        log(f"added accounts unavailable ({str(e)[:100]})")
        return []


def _history():
    try:
        return json.loads(PICKED.read_text())
    except (OSError, ValueError):
        return []


def _norm(text):
    return " ".join("".join(ch for ch in text.lower() if ch.isalnum() or ch == " ").split())


def _said_before(line):
    """The same words as a clip already remade (2026-12-03: @karadlanio posts one line in many
    videos, and three girls in a row said "if you're done with your ex, move on to the next")."""
    from difflib import SequenceMatcher
    a = _norm(line)[:160]
    return any(SequenceMatcher(None, a, _norm(h.get("line", ""))[:160]).ratio() > 0.6 for h in _history())


def own_voice(v, handle):
    """The sound is the creator's own: TikTok credits a reused sound to whoever made it, so a
    lip-sync to someone else's voice or a song names another artist (2026-12-03: picks of girls
    mouthing songs and other people's audio)."""
    names = {_norm(n) for n in (v.get("artists") or [])}
    return bool(names & {_norm(v.get("channel") or ""), _norm(handle)})


# A persona's own creators, used before the shared list (2026-12-06: the user asked to base
# Lena's account on @missmercedesblanche -- a blonde girl's short car/selfie talking clips).
# When none of hers passes today, the shared list fills the slot.
PERSONA_ACCOUNTS = {"lena": ["missmercedesblanche"]}


def accounts(persona=None):
    if persona in PERSONA_ACCOUNTS:
        return list(PERSONA_ACCOUNTS[persona])
    base = [h.strip().lstrip("@") for h in config.env("PERSONA_REMAKE_ACCOUNTS", ",".join(ACCOUNTS)).split(",") if h.strip()]
    return list(dict.fromkeys(base + [h.lower() for h in _added()]))


def candidates(max_age_d=21, persona=None):
    from . import ttstats
    now, used, out = time.time(), _used(), []
    for h in accounts(persona):
        try:
            vids = ttstats.videos(h)
        except Exception as e:
            log(f"@{h}: listing failed ({e})")
            continue
        if not vids:
            continue
        med = statistics.median(v["views"] for v in vids)
        for v in vids:
            age_h = (now - v["ts"]) / 3600
            # Any sound: trends ride trending sounds (2026-12-03, talkers dropped for trends).
            # From 6s (2026-12-22): the sexier dance accounts the user found post 6-8s clips.
            if (v["id"] in used or not 1 <= age_h <= max_age_d * 24 or not 6 <= (v.get("duration") or 0) <= 15
                    or v["views"] < max(PICK_MIN_VIEWS, 2 * med)):
                continue
            out.append({**v, "account": h, "age_h": round(age_h, 1), "median": int(med),
                        "url": f"https://www.tiktok.com/@{h}/video/{v['id']}",
                        # views first; a week-old clip still counts for most of its views
                        "score": v["views"] / (1 + age_h / (24 * 14))})
        time.sleep(2)
    # Not the account of either of the last two remakes: a new face and a new voice each time.
    recent = {x.get("account") for x in _history()[-2:]}
    out.sort(key=lambda c: (c["account"] in recent, -c["score"]))
    return out


def _faces_ok(clip, n=8):
    """One woman's face, big enough but not a close-up, in at least 3/4 of n frames across the
    clip. A face filling most of the frame (2026-12-03, @girlwithnojob lying in bed, face 69% of
    the width, her hand beside it) came out as a tiny glam head next to the original girl's big
    hand: "that is the worst so far". The remakes the user liked had the face at 27-38%. Frames come
    from ffmpeg: OpenCV couldn't seek in TikTok's downloads (2026-12-01: every clip read as
    faceless)."""
    import tempfile
    import cv2
    from . import faceid
    app = faceid._app()
    if app is None:
        return True
    from .recreate import _probe
    dur, good = _probe(clip) or 10, 0
    with tempfile.TemporaryDirectory() as tmp:
        # No check: a clip with no video stream (a TikTok photo post comes down as sound only)
        # made ffmpeg fail and killed the whole job (2026-12-16, rem-lena-...-8kti); it is
        # simply not usable, and the next candidate is tried.
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-vf", f"fps={n / dur:.4f}", "-frames:v", str(n),
                        f"{tmp}/%02d.jpg"], check=False)
        frames = sorted(Path(tmp).glob("*.jpg"))
        for f in frames:
            img = cv2.imread(str(f))
            faces = [x for x in app.get(img) if (x.bbox[2] - x.bbox[0]) >= 0.12 * img.shape[1]] if img is not None else []
            if len(faces) == 1 and (faces[0].bbox[2] - faces[0].bbox[0]) <= 0.45 * img.shape[1] and getattr(faces[0], "sex", "F") == "F":
                good += 1
    return bool(frames) and good >= 0.75 * len(frames)


def _speech(clip):
    """What she says (Whisper), "" when there's hardly any speech."""
    from .talk import _transcribe
    wav = Path(clip).with_suffix(".16k.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-ac", "1", "-ar", "16000", str(wav)], check=True)
    try:
        text = _transcribe(wav)
    finally:
        wav.unlink(missing_ok=True)
    words = _norm(text).split()
    # Whisper on a song loops one phrase (2026-12-03, @jinn_k3: "try it, try it, try it..."):
    # that's music, not words to quote in the caption.
    return text if len(words) >= 6 and len(set(words)) >= 0.5 * len(words) else ""


def choose(dest, work, tries=8, persona=None):
    """Downloads the best usable candidate to `dest`; returns its candidate dict (with "line",
    what she says), or None when nothing passes. Every clip tried is marked used."""
    from .jobs import download_clip
    from .recreate import shots, _probe
    pool = candidates(persona=persona)[:tries] if persona in PERSONA_ACCOUNTS else []
    for c in pool + candidates()[:tries]:
        _mark(c["id"])
        # yt-dlp keeps a file that's already there: without this every candidate after the first
        # was the first one checked again (2026-12-03: six clips "faceless", Lena got nothing).
        Path(dest).unlink(missing_ok=True)
        try:
            download_clip({"url": c["url"]}, dest)
        except Exception as e:
            log(f"{c['url']}: download failed ({str(e)[:120]})")
            continue
        dur = _probe(dest)
        why = ("more than two shots" if len(shots(dest, dur)) > 2 else
               "no single woman's face at selfie distance" if not _faces_ok(dest) else "")
        # Speech is optional (poses, dances, lip-syncs); a spoken line still mustn't repeat.
        line = "" if why else _speech(dest)
        if not why and line and _said_before(line):
            why = "same words as a clip already remade"
        if why:
            log(f"{c['url']}: skipped, {why}")
            continue
        PICKED.write_text(json.dumps((_history() + [{"account": c["account"], "line": line[:300], "url": c["url"]}])[-300:]))
        log(f"picked {c['url']} ({c['views']} views, account median {c['median']}): {line[:120]}")
        return {**c, "line": line}
    return None


if __name__ == "__main__":
    config.load_env()
    for c in candidates(persona=sys.argv[1] if len(sys.argv) > 1 else None):
        print(f"{c['views']:>9} {c['duration']:>3}s {c['age_h']:>6}h @{c['account']} {c['url']}  {c['title'][:60]}")
