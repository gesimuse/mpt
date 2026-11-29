"""Sound ideas (2026-11-28): TikTok's song chart can't be read automatically, so the sounds big creators
in our formats use right now, from their video listings (yt-dlp gives each video's track and artist).
Ranked by views over the last two weeks, more creators on the same sound counting extra. Shown with
the silent posts that go to the phone, where the sound is added from TikTok's own library.

    python -m persona.sounds        # today's list
"""
import json
import re
import subprocess
import sys
import time

from . import config

# Creators in the formats we post: faceless rear-view, outfit, trend and lifestyle clips.
ACCOUNTS = ["baabyy_peach", "nataliireynoldss", "notsophiesilva", "triniwc", "katebartlett", "demibagby"]
# A creator's own recording has no findable name in the app.
GENERIC = re.compile(r"(original ?sound|originalton|orijinal ses|son original|sonido original|suono originale|"
                     r"som original|so original|origineel geluid|âm thanh gốc|dźwięk oryginalny|suara asli|"
                     r"оригинальный звук|原声|オリジナル楽曲|เสียงต้นฉบับ)", re.I)


def _listing(handle):
    out = subprocess.run([sys.executable, "-m", "yt_dlp", "-q", "--no-warnings", "--flat-playlist", "--playlist-end", "40",
                          "-J", f"https://www.tiktok.com/@{handle}"], capture_output=True, text=True, timeout=180)
    return [e for e in (json.loads(out.stdout).get("entries") or []) if e] if out.returncode == 0 and out.stdout else []


def top(n=10, days=14):
    now, songs = time.time(), {}
    for h in config.env("PERSONA_SOUND_ACCOUNTS", ",".join(ACCOUNTS)).split(","):
        for e in _listing(h.strip()):
            track = (e.get("track") or "").strip()
            ts = e.get("timestamp") or (int(e["id"]) >> 32 if str(e.get("id", "")).isdigit() else 0)  # an id starts with its time
            if not track or GENERIC.search(track) or now - ts > days * 86400:
                continue
            artist = ", ".join(e.get("artists") or [])[:40]
            s = songs.setdefault(track.lower(), {"track": track, "artist": artist, "views": 0, "uses": 0, "creators": set(),
                                                 "example": f"https://www.tiktok.com/@{h.strip()}/video/{e['id']}"})
            s["views"] += e.get("view_count") or 0
            s["uses"] += 1
            s["creators"].add(h.strip())
    ranked = sorted(songs.values(), key=lambda s: -(s["views"] * (1 + 0.5 * (len(s["creators"]) - 1))))
    return [{**s, "creators": sorted(s["creators"])} for s in ranked[:n]]


if __name__ == "__main__":
    config.load_env()
    for i, s in enumerate(top(), 1):
        print(f"{i:2}. {s['track']} -- {s['artist']} | {s['views']:,} views, {s['uses']} uses, {', '.join(s['creators'])} | {s['example']}")
