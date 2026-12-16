#!/usr/bin/env python3
"""
Print watch, stage 1: collect frames from the printer camera.
Saves a JPEG every few seconds while it runs, so we have real images from
YOUR camera angle to train and test the failure model on (Days 2-3).
No model and no actions yet. Uses only the Python standard library.

Setup (once): put the printer camera link in ~/.zshrc yourself:
  export PRINTER_CAM_URL='http://<printer-ip>:<port>/<path>'

Run:
  python3 print_watch.py collect                 # a frame every 10 s
  python3 print_watch.py collect --every 5       # every 5 s
  python3 print_watch.py collect --label fail    # tag frames, e.g. during a failed print
  python3 print_watch.py snap                    # grab one frame and stop (camera test)
Frames go to $PRINT_WATCH_DIR (default ~/print-watch/frames/<date>/<label>/).
Stop with Ctrl+C.
"""
import os
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

CAM = os.environ.get("PRINTER_CAM_URL")
BASE = Path(os.environ.get("PRINT_WATCH_DIR", "~/print-watch")).expanduser()
SOI, EOI = b"\xff\xd8", b"\xff\xd9"  # JPEG start / end markers


def grab_frame(url, timeout=10, max_bytes=8_000_000):
    """One JPEG from the camera. Works for a snapshot URL or an MJPEG stream
    (reads until the first complete JPEG, then hangs up)."""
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


def main(a):
    if not a or a[0] in ("-h", "--help"):
        print(__doc__)
        return
    if not CAM:
        sys.exit("PRINTER_CAM_URL isn't set. Add it to ~/.zshrc, then open a new Terminal window.")
    if not BASE.parent.exists():
        sys.exit(f"{BASE.parent} isn't there. Check PRINT_WATCH_DIR.")

    every = float(a[a.index("--every") + 1]) if "--every" in a else 10.0
    label = a[a.index("--label") + 1] if "--label" in a else "unlabeled"
    def out_dir():  # a new folder each day, so names never repeat
        d = BASE / "frames" / datetime.now().strftime("%Y-%m-%d") / label
        d.mkdir(parents=True, exist_ok=True)
        return d

    out = out_dir()

    if a[0] == "snap":
        f = out / f"snap_{datetime.now():%H%M%S}.jpg"
        f.write_bytes(grab_frame(CAM))
        print(f"saved {f} ({f.stat().st_size // 1024} KB)")
        return

    if a[0] != "collect":
        print(__doc__)
        return
    print(f"Collecting a frame every {every:g} s into {out}  (Ctrl+C to stop)")
    n, fails = 0, 0
    try:
        while True:
            t0 = time.time()
            try:
                out = out_dir()
                f = out / f"{datetime.now():%H%M%S}.jpg"
                f.write_bytes(grab_frame(CAM))
                n += 1
                fails = 0
                if n % 30 == 0:
                    print(f"  {n} frames saved")
            except Exception as e:
                fails += 1
                if fails <= 3 or fails % 60 == 0:
                    print(f"  camera error ({e.__class__.__name__}); printer off? retrying")
            # printer off: check once a minute instead of every few seconds
            wait = 60.0 if fails >= 10 else every
            time.sleep(max(0.0, wait - (time.time() - t0)))
    except KeyboardInterrupt:
        print(f"\nstopped: {n} frames in {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
