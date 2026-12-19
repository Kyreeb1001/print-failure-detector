#!/usr/bin/env python3
"""
Print-failure detector for the Pi (runs the model trained on the Mac).

Test a folder of saved frames:
  ~/print-watch/.venv/bin/python ~/print-watch/print_detect.py test /media/Storage/print-watch/frames/2026-12-16/unlabeled
  options: --model ~/print-watch/model-v3.pt  --conf 0.3
Frames with detections are saved with boxes drawn to
  /media/Storage/print-watch/hits/<folder name>/

Watch live: only while the printer is actually printing (status 13), checks the
camera every few seconds. When 3 of the last 6 checks see spaghetti it PAUSES the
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
Test the phone alert (ntfy: sends a test push, plus the newest alert snapshot if there is one):
  ~/print-watch/.venv/bin/python ~/print-watch/print_detect.py alert-test
Test the "print done" ping (sends a live photo from the printer camera):
  ~/print-watch/.venv/bin/python ~/print-watch/print_detect.py victory-test
When a print finishes on its own (printing -> completed), it does a victory lap:
"PRINT DONE" ping with a photo, and the status page says victory for 30 s.

Settings are read from /etc/print-watch.env automatically (or the environment):
  PRINTER_CAM_URL, PRINTER_HOST (default: the camera URL's IP),
  OBS_HOST (the Mac's IP), OBS_PORT (4455), OBS_WS_PASSWORD,
  MAYDAY_SCENE (default "Mayday": capitals, spaces and <> are ignored),
  NTFY_TOPIC (optional: phone push with the snapshot on MAYDAY via the ntfy app),
  NTFY_SERVER (default https://ntfy.sh),
  STATUS_PORT (default 8091: the read-only status page for the OBS widgets)

While watching, a small read-only status page runs on the home network:
  http://<this Pi>:8091/status  (JSON: printer state, progress, live confidence, last checks)
The Spaghetti-O-Meter and print-cat widgets in OBS read it. If the port is busy, the
watcher keeps going without it.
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
DEFAULT_MODEL = HOME / "print-watch" / "model-v3.pt"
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


def phone_alert(text, image=None, title="MAYDAY", priority="urgent", tags="rotating_light"):
    """Send a push to my phone through ntfy (topic from NTFY_TOPIC), optionally with a snapshot.
    Header values must be plain ASCII (no emoji): the tag adds the emoji on the phone.
    Returns True if it worked."""
    topic = os.environ.get("NTFY_TOPIC")
    if not topic:
        return False  # not set up: stay quiet
    url = os.environ.get("NTFY_SERVER", "https://ntfy.sh").rstrip("/") + "/" + topic
    headers = {"Title": title, "Priority": priority, "Tags": tags}
    try:
        import requests  # comes with ultralytics
        if image and Path(image).exists():
            headers.update({"Filename": Path(image).name, "Message": text})
            with open(image, "rb") as f:
                r = requests.put(url, data=f, headers=headers, timeout=15)
        else:
            r = requests.post(url, data=text.encode(), headers=headers, timeout=15)
        if r.status_code < 300:
            log("phone alert sent")
            return True
        log(f"phone alert failed (HTTP {r.status_code})")
    except Exception as e:
        log(f"phone alert failed ({e.__class__.__name__})")
    return False


# Centauri Carbon print states (PrintInfo.Status over SDCP, via pycentauri)
PRINTING = 13
COMPLETED = 9
GAVE_UP = (0, 8, 14)   # idle, stopped (cancelled), error: no victory lap after these
STATE_NAMES = {0: "idle", 1: "preparing", 5: "pausing", 6: "paused", 7: "stopping", 8: "stopped",
               9: "completed", 13: "printing", 14: "error", 16: "preparing", 20: "preparing", 21: "preparing"}
STATUS_PORT = int(os.environ.get("STATUS_PORT", 8091))
LOW_CONF = 0.05   # the model reports scores down to this, so the meter can show small flickers.
                  # Alerts still only count scores at or above --conf.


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


def printer_info():
    """The printer's PrintInfo (status, layers, times) as a dict, or None if it can't be reached."""
    import json
    ok, out = centauri("status", "--json")
    if not ok:
        return None
    try:
        info = json.loads(out)["PrintInfo"]
        info["Status"] = int(info["Status"])
        return info
    except Exception:
        return None


def printer_status():
    """PrintInfo.Status as a number, or None if the printer can't be reached."""
    info = printer_info()
    return info["Status"] if info else None


def progress(info):
    """(percent, layer, total layers, minutes left) from PrintInfo; None where the printer doesn't say."""
    if not info:
        return None, None, None, None
    num = lambda name: info[name] if isinstance(info.get(name), (int, float)) else None
    layer, layers, pct = num("CurrentLayer"), num("TotalLayer"), num("Progress")
    if pct is None and layer is not None and layers:
        pct = 100 * layer / layers
    cur, tot, left = num("CurrentTicks"), num("TotalTicks"), None
    if cur is not None and tot:
        secs = (tot - cur) / (1000 if tot > 360000 else 1)   # ticks may be ms or s: huge numbers = ms
        left = max(0, round(secs / 60))
    return pct, layer, layers, left


class Board:
    """What the status page shows. watch() updates it, the web server only reads it."""

    def __init__(self, **start):
        import threading
        self.lock = threading.Lock()
        self.data = {"status": None, "state": "starting", "printing": False, "conf": 0.0, "recent": [],
                     "need": 3, "window": 6, "cutoff": 0.3, "alert_t": None,
                     "pct": None, "layer": None, "layers": None, "min_left": None, "done_t": None, **start}

    def update(self, **changes):
        with self.lock:
            self.data.update(changes, t=time.time())

    def snapshot(self):
        with self.lock:
            d = dict(self.data)
        d["mayday"] = bool(d["alert_t"]) and time.time() - d["alert_t"] < 30   # widgets panic for 30 s
        d["victory"] = bool(d["done_t"]) and time.time() - d["done_t"] < 30   # and celebrate for 30 s
        d["age"] = round(time.time() - d.get("t", time.time()), 1)
        return d


def start_status_page(board, port):
    """Read-only JSON page on the home network for the OBS widgets. Never stops the watcher."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.split("?")[0] not in ("/", "/status"):
                self.send_error(404)
                return
            body = json.dumps(board.snapshot()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")   # the widgets run in OBS on the Mac
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):   # don't fill the journal with every poll
            pass

    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    except OSError as e:
        log(f"status page off: port {port} is busy ({e.strerror}). Set STATUS_PORT in /etc/print-watch.env")
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    log(f"status page on port {port}: http://<this Pi>:{port}/status")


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
    was_printing = False   # did this job actually print? (so a finished print gets a victory lap)
    board = Board(need=need, window=window, cutoff=conf)
    start_status_page(board, STATUS_PORT)
    log(f"watching: every {every:g} s while printing, alert when {need} of the last {window} "
        f"checks see spaghetti (conf {conf}); pause {'on' if use_pause else 'off'}, "
        f"OBS {'on' if use_obs else 'off'}, saving frames every {save_every:g} s")
    while True:
        t0 = time.time()
        # 1) is a print running? (asked every 15 s)
        if t0 - last_state_check >= 15:
            last_state_check = t0
            info = printer_info()
            new = info["Status"] if info else None
            if new != state:
                log(f"printer: {STATE_NAMES.get(new, new) if new is not None else 'unreachable'}")
                if new != PRINTING:
                    recent.clear()
                if new == COMPLETED and was_printing:
                    was_printing = False
                    victory_lap(cam, alerts, board)
                elif new in GAVE_UP:
                    was_printing = False
            if new == PRINTING:
                was_printing = True
            state = new
            pct, layer, layers, left = progress(info)
            board.update(status=new, state=STATE_NAMES.get(new, str(new)) if new is not None else "unreachable",
                         printing=new == PRINTING, pct=pct, layer=layer, layers=layers, min_left=left,
                         **({} if new == PRINTING else {"conf": 0.0, "recent": []}))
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
        r = model.predict(str(tmp), conf=min(conf, LOW_CONF), imgsz=640, device="cpu", verbose=False)[0]
        best = max((float(c) for c in r.boxes.conf), default=0.0)   # strongest score, even small ones
        hit = best >= conf                                           # only these count toward Mayday
        recent.append(hit)
        board.update(conf=round(best, 3), recent=list(recent))
        if hit:
            log(f"spaghetti seen (conf {best:.2f}), {sum(recent)}/{len(recent)} recent checks")
        # 4) confirmed: pause, Mayday, snapshot
        if sum(recent) >= need and t0 - last_alert > cooldown:
            last_alert = t0
            snap = alerts / f"{now:%Y-%m-%d_%H%M%S}.jpg"
            try:
                shown = r[r.boxes.conf >= conf]   # draw only the boxes that counted, not the small flickers
            except Exception:
                shown = r
            shown.save(filename=str(snap))
            board.update(alert_t=time.time())
            log(f"MAYDAY: print failure confirmed. Snapshot: {snap}")
            paused = pause_print() if use_pause else None
            if use_obs:
                obs_mayday()
            conf_now = best
            status = ("print PAUSED" if paused else
                      "pause FAILED, check the printer!" if paused is False else "auto-pause is off")
            phone_alert(f"Spaghetti on the Centauri at {now:%H:%M:%S} "
                        f"(conf {conf_now:.2f}, {sum(recent)}/{len(recent)} checks). {status}", snap)
            recent.clear()
            board.update(recent=[])
            last_state_check = never  # re-read the state right away
        time.sleep(max(0.0, every - (time.time() - t0)))


def victory_lap(cam, alerts, board):
    """The print finished on its own: tell the widgets and the light hub, and ping my phone with a photo."""
    board.update(done_t=time.time())
    log("print COMPLETED: victory lap")
    snap = None
    try:
        snap = alerts / f"done_{datetime.now():%Y-%m-%d_%H%M%S}.jpg"
        snap.write_bytes(grab_frame(cam))
    except Exception as e:
        log(f"couldn't grab the finish photo ({e.__class__.__name__})")
        snap = None
    phone_alert(f"Print finished at {datetime.now():%H:%M}. Nice.", snap,
                title="PRINT DONE", priority="default", tags="tada")


def frame_seconds(name):
    t = name.split(".")[0]
    return int(t[:2]) * 3600 + int(t[2:4]) * 60 + int(t[4:6]) if t.isdigit() and len(t) == 6 else None


def score_folder(folder, model, tag="model-v2"):
    """Max spaghetti confidence per frame (0 = nothing), cached per model next to the hits."""
    import json
    folder = Path(folder).expanduser()
    cache = BASE / "scores" / f"{folder.parent.name}-{folder.name}-{tag}.json"
    old = BASE / "scores" / f"{folder.parent.name}-{folder.name}.json"  # pre-v3 caches were all v2
    if tag == "model-v2" and old.exists() and not cache.exists():
        old.rename(cache)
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
    tag = Path(opt(a, "--model", DEFAULT_MODEL)).stem
    for folder in folders:
        seq = score_folder(folder, model, tag)
        print(f"\n== {folder} ({tag}): {len(seq)} frames ==")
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
    elif a[0] == "alert-test":
        if not os.environ.get("NTFY_TOPIC"):
            sys.exit("NTFY_TOPIC isn't set in /etc/print-watch.env")
        snaps = sorted(x for x in (BASE / "alerts").glob("20*.jpg"))
        phone_alert("Print detector test: alerts are working.", snaps[-1] if snaps else None,
                    title="Test", priority="default", tags="white_check_mark")
    elif a[0] == "victory-test":
        if not os.environ.get("NTFY_TOPIC"):
            sys.exit("NTFY_TOPIC isn't set in /etc/print-watch.env")
        alerts = BASE / "alerts"
        alerts.mkdir(parents=True, exist_ok=True)
        victory_lap(os.environ.get("PRINTER_CAM_URL"), alerts, Board())
    elif a[0] == "tune" and len(a) > 1:
        folders = [x for i, x in enumerate(a[1:], 1)
                   if not x.startswith("--") and not a[i - 1].startswith("--")]  # skip flag values
        tune(folders, a)
    elif a[0] == "status":
        info = printer_info()
        st = info["Status"] if info else None
        print(f"printer at {printer_host()}: {STATE_NAMES.get(st, st) if st is not None else 'unreachable'} ({st})")
        if info:
            pct, layer, layers, left = progress(info)
            print(f"  progress: {pct if pct is None else round(pct, 1)}%  layer {layer}/{layers}  minutes left {left}")
            print("  raw:", {k: v for k, v in info.items() if isinstance(v, (int, float))})
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
