"""A batch of remakes for a new account (2026-12-06).

The user saw @lennoxrowan6 post 21 short clips in 24 minutes on a new account and get 2M views in
three days (one clip 800k), and asked to do the same: remake a batch of clips with one girl, then
post them all at once on a new TikTok account. The laptop agent is stopped while the batch runs
(one GPU) and started again at the end, even when the batch fails.

    python -m persona.batch <slug> <out dir> <tiktok url> [<tiktok url> ...]

Each clip goes to <out dir>/NN-<video id>.mp4; ones already there are skipped, so a rerun goes on
where it stopped.
"""
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import config


def log(msg):
    print(f"[persona.batch] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def _agent_busy():
    return subprocess.run(["pgrep", "-f", "persona.jobs"], capture_output=True).returncode == 0


def _stop_agent():
    # The agent between jobs: never kill a daily job halfway (it took 95 min of GPU).
    while True:
        while _agent_busy():
            time.sleep(60)
        subprocess.run(["systemctl", "--user", "stop", "mpt-persona-agent"], check=False)
        if not _agent_busy():
            return
        # It claimed a job in the gap: let it finish.
        subprocess.run(["systemctl", "--user", "start", "mpt-persona-agent"], check=False)


def main():
    config.load_env()
    slug, out, urls = sys.argv[1], Path(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    work_root = out / "work"
    log(f"{len(urls)} clips for {slug}; waiting for the agent to be idle")
    _stop_agent()
    log("agent stopped")
    inhibit = subprocess.Popen(["systemd-inhibit", "--what=sleep:idle:handle-lid-switch", "--who=persona-batch",
                                f"--why=remake batch {slug}", "sleep", "infinity"])
    env = {**os.environ, "PERSONA_RECREATE_SLUG": slug, "PERSONA_RECREATE_KEEP_HAIR": "0"}
    from .jobs import download_clip
    from .recreate import _probe
    try:
        for i, url in enumerate(urls, 1):
            vid = url.rstrip("/").split("/")[-1].split("?")[0]
            dest = out / f"{i:02d}-{vid}.mp4"
            if dest.exists():
                continue
            work = work_root / vid
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            src = work / "src.mp4"
            t = time.time()
            try:
                download_clip({"url": url}, src)
                secs = min(_probe(src) or 14, 14.3)
                (work / "r").mkdir()
                (work / "r" / "silent.txt").write_text("1")  # dances and poses: she moves, no lip-sync
                subprocess.run([sys.executable, "-m", "persona.recreate", str(src), str(work / "r"), "--seconds", str(secs)],
                               cwd=str(config.REPO), env=env, check=True)
                shutil.copyfile(work / "r" / "recreated.mp4", dest)
                log(f"{i}/{len(urls)} {dest.name} done in {int(time.time() - t)}s")
            except Exception as e:
                log(f"{i}/{len(urls)} {url} failed: {e}")
    finally:
        inhibit.terminate()
        subprocess.run(["systemctl", "--user", "start", "mpt-persona-agent"], check=False)
        log("agent started again")


if __name__ == "__main__":
    main()
