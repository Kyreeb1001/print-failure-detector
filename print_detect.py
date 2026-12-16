#!/usr/bin/env python3
"""
Print-failure detector for the Pi (runs the model trained on the Mac).

Test a folder of saved frames:
  ~/print-watch/.venv/bin/python ~/print-watch/print_detect.py test /media/Storage/print-watch/frames/2026-12-16/unlabeled
  options: --model ~/print-watch/model-v2.pt  --conf 0.3
Frames with detections are saved with boxes drawn to
  /media/Storage/print-watch/hits/<folder name>/

Watch live: only while the printer is actually printing (status 13), checks the
camera every few seconds. When 3 of the last 4 checks see spaghetti it PAUSES the
print, switches OBS on the Mac to the Mayday scene (the light macro does the
lights) and saves a snapshot. While printing it also saves a frame every 10 s
for training (replaces the old collector).
  ~/print-watch/.venv/bin/python ~/print-watch/print_detect.py watch
  options: --every 5  --conf 0.3  --need 3  --window 6  --cooldown 600
           --no-obs  --no-pause  --save-every 10 (0 = don't save frames)
Tune the alert settings on saved frames (scores each frame once, then replays
different cutoffs and "k of the last n" rules; shows alert times per setting):
  ~/print-watch/.venv/bin/python ~/print-watch/print_detect.py tune <folder> [<folder> ...]
Printer status / pause test:
  ~/print-watch/.venv/bin/python ~/print-watch/print_detect.py status
Test only the OBS connection (switches to Mayday once):
  ~/print-watch/.venv/bin/python ~/print-watch/print_detect.py obs-test

Settings are read from /etc/print-watch.env automatically (or the environment):
  PRINTER_CAM_URL, PRINTER_HOST (default: the camera URL's IP),
  OBS_HOST (the Mac's IP), OBS_PORT (4455), OBS_WS_PASSWORD,
  MAYDAY_SCENE (default "Mayday": capitals, spaces and <> are ignored)
"""
import os
import re
import sys
import time
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path

ENV_FILE = Path("/etc/print-watch.env")


def load_env_file():
    """Read KEY=VALUE lines from /etc/print-watch.env (camera URL, OBS host and password)."""
    try:
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))
    except OSError:
        pass


load_env_file()
HOME = Path.home()
DEFAULT_MODEL = HOME / "print-watch" / "model-v2.pt"
BASE = Path(os.environ.get("PRINT_WATCH_DIR", "/media/Storage/print-watch"))


def opt(a, flag, default):
    return a[a.index(flag) + 1] if flag in a else default


def load_model(a):
    from ultralytics import YOLO
    path = Path(opt(a, "--model", DEFAULT_MODEL)).expanduser()
    if not path.exists():
        sys.exit(f"Model not found: {path}. Copy best.pt from the Mac first.")
    return YOLO(str(path))


def test(folder, a):
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        sys.exit(f"No such folder: {folder}")
    conf = float(opt(a, "--conf", 0.3))
    model = load_model(a)
    out = BASE / "hits" / f"{folder.parent.name}-{folder.name}"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(folder.glob("*.jpg"))
    print(f"Checking {len(files)} frames in {folder} (conf {conf})")
    t0, hits = time.time(), []
    for i, f in enumerate(files, 1):
        r = model.predict(str(f), conf=conf, imgsz=640, device="cpu", verbose=False)[0]
        if len(r.boxes):
            hits.append((f.name, len(r.boxes), max(float(c) for c in r.boxes.conf)))
            r.save(filename=str(out / f.name))
        if i % 250 == 0:
            rate = i / (time.time() - t0)
            print(f"  {i}/{len(files)} checked, {len(hits)} with detections ({rate:.1f} frames/s)")
    print(f"\n{len(files)} frames checked in {time.time() - t0:.0f} s, "
          f"{len(hits)} with detections ({100 * len(hits) / max(len(files), 1):.1f}%)")
    for name, k, c in hits[:60]:
        t = name.split(".")[0]
        when = f"{t[:2]}:{t[2:4]}:{t[4:6]}" if t.isdigit() and len(t) == 6 else name
        print(f"  {when}  {k} box(es), confidence {c:.2f}")
    if len(hits) > 60:
        print(f"  ... and {len(hits) - 60} more")
    if hits:
        print(f"Frames with boxes drawn: {out}")


SOI, EOI = b"\xff\xd8", b"\xff\xd9"


def grab_frame(url, timeout=10, max_bytes=8_000_000):
    """One JPEG from the camera (snapshot URL or MJPEG stream)."""
    with urllib.request.urlopen(url, timeout=timeout) as r:
        buf = b""
        while len(buf) < max_bytes:
            chunk = r.read(16384)
            if not chunk:
                break
            buf += chunk
            start = buf.find(SOI)
            if start != -1:
                end = buf.find(EOI, start + 2)
                if end != -1:
                    return buf[start:end + 2]
    raise RuntimeError("no complete JPEG frame from the camera")


def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def obs_mayday():
    """Switch OBS (on the Mac) to the Mayday scene. Returns True if it worked."""
    try:
        import obsws_python as obs
    except ImportError:
        log("obsws-python isn't installed: ~/print-watch/.venv/bin/pip install obsws-python")
        return False
    host, port = os.environ.get("OBS_HOST"), int(os.environ.get("OBS_PORT", 4455))
    pw = os.environ.get("OBS_WS_PASSWORD")
    if not host or not pw:
        log("OBS_HOST / OBS_WS_PASSWORD not set, can't switch OBS")
        return False
    import logging
    logging.getLogger("obsws_python").setLevel(logging.CRITICAL)
    try:
        cl = obs.ReqClient(host=host, port=port, password=pw, timeout=3)
        want = re.sub(r"[^a-z0-9]", "", os.environ.get("MAYDAY_SCENE", "Mayday").lower())
        names = [x["sceneName"] for x in cl.get_scene_list().scenes]
        scene = next((n for n in names if re.sub(r"[^a-z0-9]", "", n.lower()) == want), None)
        if not scene:
            log(f"no Mayday scene in OBS. Scenes: {', '.join(names)}")
            return False
        cl.set_current_program_scene(scene)
        log(f"OBS switched to {scene}")
        return True
    except Exception as e:
        log(f"couldn't reach OBS at {host}:{port} ({e.__class__.__name__}). Is OBS open?")
        return False


# Centauri Carbon print states (PrintInfo.Status over SDCP, via pycentauri)
PRINTING = 13
STATE_NAMES = {0: "idle", 6: "paused", 8: "stopped", 9: "completed", 13: "printing", 14: "error"}


def printer_host():
    host = os.environ.get("PRINTER_HOST")
    if not host:
        m = re.match(r"https?://([^/:]+)", os.environ.get("PRINTER_CAM_URL", ""))
        host = m.group(1) if m else None
    return host


def centauri(*args, timeout=15):
    """Run the pycentauri CLI from this venv. Returns (ok, stdout)."""
    import subprocess
    exe = Path(sys.executable).parent / "centauri"
    try:
        p = subprocess.run([str(exe), *args, "--host", printer_host()],
                           capture_output=True, text=True, timeout=timeout)
        return p.returncode == 0, p.stdout
    except Exception as e:
        return False, str(e)


def printer_status():
    """PrintInfo.Status as a number, or None if the printer can't be reached."""
    import json
    ok, out = centauri("status", "--json")
    if not ok:
        return None
    try:
        return int(json.loads(out)["PrintInfo"]["Status"])
    except Exception:
        return None


def pause_print():
    ok, out = centauri("print", "pause", "--enable-control")
    time.sleep(3)
    st = printer_status()
    if st in (5, 6):  # pausing / paused
        log("print PAUSED")
        return True
    log(f"pause may have failed (command ok={ok}, status now {STATE_NAMES.get(st, st)}). CHECK THE PRINTER")
    return False


def watch(a):
    cam = os.environ.get("PRINTER_CAM_URL")
    if not cam or not printer_host():
        sys.exit("PRINTER_CAM_URL (and PRINTER_HOST) aren't set.")
    every = float(opt(a, "--every", 5))
    conf = float(opt(a, "--conf", 0.3))
    need, window = int(opt(a, "--need", 3)), int(opt(a, "--window", 6))
    cooldown = float(opt(a, "--cooldown", 600))
    save_every = float(opt(a, "--save-every", 10))
    use_obs, use_pause = "--no-obs" not in a, "--no-pause" not in a
    model = load_model(a)
    alerts = BASE / "alerts"
    alerts.mkdir(parents=True, exist_ok=True)
    recent = deque(maxlen=window)
    never = float("-inf")
    last_alert, last_save, fails = never, never, 0
    state, last_state_check = None, never
    log(f"watching: every {every:g} s while printing, alert when {need} of the last {window} "
        f"checks see spaghetti (conf {conf}); pause {'on' if use_pause else 'off'}, "
        f"OBS {'on' if use_obs else 'off'}, saving frames every {save_every:g} s")
    while True:
        t0 = time.time()
        # 1) is a print running? (asked every 15 s)
        if t0 - last_state_check >= 15:
            last_state_check = t0
            new = printer_status()
            if new != state:
                log(f"printer: {STATE_NAMES.get(new, new) if new is not None else 'unreachable'}")
                if new != PRINTING:
                    recent.clear()
            state = new
        if state != PRINTING:
            time.sleep(every)
            continue
        # 2) grab a frame
        try:
            jpg = grab_frame(cam)
            fails = 0
        except Exception as e:
            fails += 1
            if fails in (1, 10):
                log(f"camera unreachable ({e.__class__.__name__})")
            time.sleep(every)
            continue
        now = datetime.now()
        if save_every and t0 - last_save >= save_every:  # training data
            last_save = t0
            d = BASE / "frames" / now.strftime("%Y-%m-%d") / "unlabeled"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{now:%H%M%S}.jpg").write_bytes(jpg)
        # 3) look for spaghetti
        tmp = alerts / "_latest.jpg"
        tmp.write_bytes(jpg)
        r = model.predict(str(tmp), conf=conf, imgsz=640, device="cpu", verbose=False)[0]
        hit = len(r.boxes) > 0
        recent.append(hit)
        if hit:
            log(f"spaghetti seen (conf {max(float(c) for c in r.boxes.conf):.2f}), "
                f"{sum(recent)}/{len(recent)} recent checks")
        # 4) confirmed: pause, Mayday, snapshot
        if sum(recent) >= need and t0 - last_alert > cooldown:
            last_alert = t0
            snap = alerts / f"{now:%Y-%m-%d_%H%M%S}.jpg"
            r.save(filename=str(snap))
            log(f"MAYDAY: print failure confirmed. Snapshot: {snap}")
            if use_pause:
                pause_print()
            if use_obs:
                obs_mayday()
            recent.clear()
            last_state_check = never  # re-read the state right away
        time.sleep(max(0.0, every - (time.time() - t0)))


def frame_seconds(name):
    t = name.split(".")[0]
    return int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:6]) if t.isdigit() and len(t) == 6 else None


def score_folder(folder, model):
    """Max spaghetti confidence per frame (0 = nothing), cached next to the hits."""
    import json
    folder = Path(folder).expanduser()
    cache = BASE / "scores" / f"{folder.parent.name}-{folder.name}.json"
    files = sorted(folder.glob("*.jpg"))
    scores = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [f for f in files if f.name not in scores]
    if todo:
        print(f"scoring {len(todo)} new frames in {folder} (cached: {len(scores)})", flush=True)
        t0 = time.time()
        for i, f in enumerate(todo, 1):
            r = model.predict(str(f), conf=0.1, imgsz=640, device="cpu", verbose=False)[0]
            scores[f.name] = max((float(c) for c in r.boxes.conf), default=0.0)
            if i % 250 == 0:
                print(f"  {i}/{len(todo)} ({i / (time.time() - t0):.1f} frames/s)", flush=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(scores))
    return [(n, scores[n]) for n in sorted(scores) if frame_seconds(n) is not None]


def simulate(seq, cut, need, window, cooldown=600):
    recent, last, alerts = deque(maxlen=window), float("-inf"), []
    prev = None
    for name, c in seq:
        t = frame_seconds(name)
        if prev is not None and t - prev > 60:  # gap (printer idle/off): start fresh
            recent.clear()
        prev = t
        recent.append(c >= cut)
        if sum(recent) >= need and t - last > cooldown:
            last = t
            alerts.append(name)
            recent.clear()
    return alerts


def tune(folders, a):
    model = load_model(a)
    for folder in folders:
        seq = score_folder(folder, model)
        print(f"\n== {folder}: {len(seq)} frames ==")
        for cut in (0.25, 0.3, 0.35, 0.4):
            hits = [n for n, c in seq if c >= cut]
            print(f"conf >= {cut}: {len(hits)} frames over the cutoff")
            for need, window in ((3, 4), (3, 6), (3, 8), (4, 8)):
                al = simulate(seq, cut, need, window)
                when = ", ".join(f"{n[:2]}:{n[2:4]}:{n[4:6]}" for n in al) or "none"
                print(f"   {need} of last {window}: {len(al)} alert(s): {when}")


def main(a):
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return
    if a[0] == "test" and len(a) > 1:
        test(a[1], a)
    elif a[0] == "watch":
        try:
            watch(a)
        except KeyboardInterrupt:
            log("stopped")
    elif a[0] == "obs-test":
        obs_mayday()
    elif a[0] == "tune" and len(a) > 1:
        tune([x for x in a[1:] if not x.startswith("--")], a)
    elif a[0] == "status":
        st = printer_status()
        print(f"printer at {printer_host()}: {STATE_NAMES.get(st, st) if st is not None else 'unreachable'} ({st})")
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
