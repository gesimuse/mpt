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

# Checked 2026-12-01 with yt-dlp: median views >= 16k, >= 33% of the last 30 videos 6-15s, posting
# this month; women talking alone to the camera, judged from captions (not watched). More come
# from Telegram ("add @name"); the clip checks below drop the ones that aren't a talking girl.
ACCOUNTS = ["jinn_k3", "breckiehill", "megnutt02", "tarayummy", "zoelaverne", "drewafualo", "itsamiedev",
            "laurengodwin", "officialsalicerose", "girlwithnojob", "emi__demi", "kaitlynkrems", "meganeugenio",
            "chrissychlapecka", "quenblackwell", "lizzza", "dakotabirdwhistle"]

PICK_MIN_VIEWS = 30_000
USED = config.home() / "remake-picks-used.json"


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


def accounts():
    base = [h.strip().lstrip("@") for h in config.env("PERSONA_REMAKE_ACCOUNTS", ",".join(ACCOUNTS)).split(",") if h.strip()]
    return list(dict.fromkeys(base + [h.lower() for h in _added()]))


def candidates(max_age_d=21):
    from . import ttstats
    now, used, out = time.time(), _used(), []
    for h in accounts():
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
            track = (v.get("track") or "").lower()
            if (v["id"] in used or not 1 <= age_h <= max_age_d * 24 or not 8 <= (v.get("duration") or 0) <= 15
                    or v["views"] < max(PICK_MIN_VIEWS, 2 * med) or (track and "origin" not in track)):  # "original sound", "sonido original", "suono originale"
                continue
            out.append({**v, "account": h, "age_h": round(age_h, 1), "median": int(med),
                        "url": f"https://www.tiktok.com/@{h}/video/{v['id']}",
                        # views first; a week-old clip still counts for most of its views
                        "score": v["views"] / (1 + age_h / (24 * 14))})
        time.sleep(2)
    out.sort(key=lambda c: -c["score"])
    return out


def _faces_ok(clip, n=8):
    """One woman's face, big enough, in at least 3/4 of n frames across the clip. Frames come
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
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(clip), "-vf", f"fps={n / dur:.4f}", "-frames:v", str(n),
                        f"{tmp}/%02d.jpg"], check=True)
        frames = sorted(Path(tmp).glob("*.jpg"))
        for f in frames:
            img = cv2.imread(str(f))
            faces = [x for x in app.get(img) if (x.bbox[2] - x.bbox[0]) >= 0.12 * img.shape[1]] if img is not None else []
            if len(faces) == 1 and getattr(faces[0], "sex", "F") == "F":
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
    return text if len(text.split()) >= 6 else ""


def choose(dest, work, tries=8):
    """Downloads the best usable candidate to `dest`; returns its candidate dict (with "line",
    what she says), or None when nothing passes. Every clip tried is marked used."""
    from .jobs import download_clip
    from .recreate import shots, _probe
    for c in candidates()[:tries]:
        _mark(c["id"])
        try:
            download_clip({"url": c["url"]}, dest)
        except Exception as e:
            log(f"{c['url']}: download failed ({str(e)[:120]})")
            continue
        dur = _probe(dest)
        why = ("more than two shots" if len(shots(dest, dur)) > 2 else
               "no single woman's face" if not _faces_ok(dest) else "")
        line = "" if why else _speech(dest)
        if not why and not line:
            why = "hardly any speech"
        if why:
            log(f"{c['url']}: skipped, {why}")
            continue
        log(f"picked {c['url']} ({c['views']} views, account median {c['median']}): {line[:120]}")
        return {**c, "line": line}
    return None


if __name__ == "__main__":
    config.load_env()
    for c in candidates():
        print(f"{c['views']:>9} {c['duration']:>3}s {c['age_h']:>6}h @{c['account']} {c['url']}  {c['title'][:60]}")
