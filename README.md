# 🍝 Print Failure Detector

My printer has a camera, so I figured it should actually do something with it.

This runs on my Raspberry Pi and watches my Elegoo Centauri Carbon while it prints. If it sees spaghetti, it pauses the print, flips my stream to the Mayday scene, turns my room lights red, and pings my phone with a snapshot. The detecting all happens on my own network. No cloud, no accounts. (The phone ping goes through ntfy, which is optional.)

I built it over a week to learn computer vision and to stop coming back to a nest of filament.

<p align="center">
  <img src="docs/images/detection-live-1.jpg" width="48%" alt="Spaghetti detected during a failed print">
  <img src="docs/images/detection-live-2.jpg" width="48%" alt="Spaghetti detected near the edge of the bed">
</p>
<p align="center"><sub>Straight off my printer's camera, during a print I failed on purpose.</sub></p>

## Why I didn't just use Obico or OctoEverywhere

They work, but they send your camera feed to their servers, you need an account, and I wanted the alert to hit OBS on my Mac so the stream reacts too. Doing it myself also meant I'd actually learn how the whole thing works: collecting data, training a model, and putting it on real hardware.

## How it works

```mermaid
flowchart LR
    CAM[Printer camera] -->|frame every 5 s| GATE
    PRN[Centauri Carbon] -->|status every 15 s| GATE
    subgraph PI[Raspberry Pi 5]
        GATE{Printing?} -->|yes| YOLO[YOLO11n model]
        YOLO --> CONF{3 hits in the<br/>last 6 checks?}
    end
    CONF -->|yes| PAUSE[Pause the print]
    CONF -->|yes| OBS[OBS on my Mac<br/>switches to Mayday]
    CONF -->|yes| PHONE[Phone ping<br/>with a snapshot]
    OBS --> LIGHTS[Room lights go red]
    PI -.->|status page| WIDGETS[OBS widgets:<br/>Spaghetti-O-Meter + print cat]
    PAUSE --> PRN
    MAC[MacBook M3] -.->|trains the model| PI
```

The Pi checks the camera every 5 seconds, but only while the printer says it's actually printing. One weird frame isn't enough to set it off. It needs 3 hits within the last 6 checks (about 30 seconds). Once that happens, it pauses the printer over my local network, tells OBS to switch scenes, saves a snapshot, and sends that snapshot to my phone. It also keeps a frame every 10 seconds while printing, so I keep building my own dataset.

My Mac does the training (Apple's GPU is way faster for that), and the Pi does the watching. The Pi runs the model at about 4 frames a second on its CPU, which is way more than it needs for one check every 5 seconds.

## What's actually under the hood

The model is **YOLO11n**, the smallest YOLO11. I didn't train it from scratch. I started from Ultralytics' `yolo11n.pt`, which already learned general shapes and edges from the COCO dataset, and fine-tuned it on spaghetti (transfer learning). `model-v3.pt` is the result: about 2.59 million learned weights.

What happens to each frame:

1. **Backbone + neck:** stacks of convolutions with **SiLU** activations pull out features at 3 scales, so it can spot a small blob and a huge nest.
2. **Detection head:** for each spot on the image it predicts two things:
   - **How sure it is it's spaghetti:** a **sigmoid** squashes the raw score into 0-1. Not softmax: softmax splits 100% across classes, and with only one class (spaghetti) it would always say 100%. Sigmoid scores it on its own.
   - **Where the box is:** each side of the box is a little probability distribution over 16 distances, and a **softmax** turns that into one number (that's DFL, Distribution Focal Loss). So softmax is in here, just on the box side.
3. **Cleanup:** drop anything under my 0.3 cutoff, then **NMS** (non-max suppression) merges overlapping boxes on the same mess.

While training, it got graded with three losses: **BCE** for the spaghetti score, and **CIoU** + **DFL** for how well the boxes line up.

Then my code on top decides what a detection actually means. It only looks while the printer says it's printing. It needs 3 hits in the last 6 checks, not 1, and it waits out a cooldown before alerting again. The model just says "that looks like spaghetti." Those rules are what turn that into pausing a print.

## How it's going

| Test | Result |
|---|---|
| Model v2 on images it never trained on | mAP50 0.601 (precision 0.67, recall 0.58) |
| Model v3 vs v2 on my own printer's frames | mAP50 0.828 vs 0.486, recall 0.80 vs 0.40 |
| About 6,000 frames of normal prints and an idle printer, lights off overnight | 0 false alarms, even at the lower 0.3 cutoff |
| Failed print #1, a big spaghetti mess | caught |
| Spaghetti dropped on the bed during a live run | caught, paused and Mayday in 10 seconds |
| Failed print #2, a few thin loose strands | v2: caught at 0.3 but about 5 minutes in. v3: caught 37 seconds in |
| Real failure #1, at home (Dec 18, noon) | caught, print paused about 20 seconds after the first hit |
| Real failure #2, while I was 20 miles away (Dec 18, evening) | caught and paused right away, photo on my phone and smartwatch, lights went red at home |

My first model (v1) scored basically zero, 0.003. Same code, same hardware. The dataset's labels were just bad: tiny boxes on huge messes, boxes around perfectly normal layers. Switching to a better labeled dataset took it to 0.601.

Thin strands were the weak spot. v2 learned on other people's printers, so it was slow to notice them on mine. v3 is trained on the same data plus my own labeled failure frames, and that fixed it: fail #2 went from 5 and a half minutes to 37 seconds. Then on Dec 18 a print actually failed on me without me setting it up, and v3 caught it and paused it before it got bad. That one felt good.

## Real catches

These weren't staged. Both happened on Dec 18, the day after I switched to v3.

<p align="center">
  <img src="docs/images/real-catch-1.jpg" width="48%" alt="Small spaghetti blob caught at 0.35 confidence">
  <img src="docs/images/real-catch-2.jpg" width="48%" alt="Loose strands caught at 0.37 confidence during a remote print">
</p>

**Noon:** a small blob showed up on the right side of the bed a few minutes in. Three hits in about 15 seconds, then it paused the print. It's tiny in the picture, and that's kind of the point. I'd rather it catch it there than after 40 minutes of air printing.

**Evening:** this one's my favorite. I started the print over Tailscale from work, 20 miles from my printer. Some loose spaghetti started in that box area, and it paused right away. My phone buzzed, my smartwatch showed the alert with the snapshot right on my wrist, and the Govee app showed my room lights had gone red at home. I wasn't anywhere near it, and nothing got wrecked.

More detail in [docs/results.md](docs/results.md).

## Setting it up

The short version, on the Pi:

```bash
sudo apt install -y python3-venv libgl1 libglib2.0-0
python3 -m venv ~/print-watch/.venv
~/print-watch/.venv/bin/pip install -r requirements-pi.txt
cp print_detect.py models/model-v3.pt ~/print-watch/
# fill in config/print-watch.env.example and save it as /etc/print-watch.env (chmod 600)
~/print-watch/.venv/bin/python ~/print-watch/print_detect.py status     # can it see the printer?
~/print-watch/.venv/bin/python ~/print-watch/print_detect.py obs-test   # does OBS switch?
~/print-watch/.venv/bin/python ~/print-watch/print_detect.py alert-test # does my phone buzz? (only if NTFY_TOPIC is set)
# then install systemd/print-detect.service
sudo systemctl enable --now print-detect && journalctl -u print-detect -f
```

The full walkthrough is in [docs/setup-pi.md](docs/setup-pi.md). If you want to train your own model, see [docs/training.md](docs/training.md).

Other docs: [commands](docs/commands.md), [printer status codes](docs/printer-status-codes.md), [troubleshooting](docs/troubleshooting.md).

## Phone pings and the status page

**Phone:** I use [ntfy](https://ntfy.sh). Install the app, subscribe to a topic name, and put the same name in `/etc/print-watch.env` as `NTFY_TOPIC`. Anyone who knows the topic can read it, so make it long and random, not `my-printer`. A Mayday sends the snapshot to your phone.

**Status page:** while it's watching, the Pi also serves a little read-only JSON page at `http://<PI_IP>:8091/status` with the printer state, progress, the model's live confidence, and the last few checks. It's only on my home network. The two widgets in `widgets/` read it as OBS browser sources:

- **Spaghetti-O-Meter:** the live confidence, where the cutoff is, and how many of the last 6 checks hit
- **Ekno, the print cat:** a pixel Russian Blue (I named them Ekno, like techno). The catnip ball marks how far the print is, and Ekno bats it along, then stalks it, grooms, yawns, or paces while waiting, kind of like an idle NPC. Mayday = fur on end. When a print actually finishes, Ekno pounces the ball, does zoomies, a little dance, waves at chat, and naps next to the ball. Bring your own sound for that (save it as `widgets/victory.wav`). The frames are in `widgets/print-cat-sheet.png` if you want to redraw them

When a print finishes on its own (not cancelled), the Pi also sends a "PRINT DONE" ping with a photo of the finished print. `print_detect.py victory-test` sends one so you can check it.

Open either one with nothing set and it runs a demo. Add `?victory` to Ekno's URL to see the lap. Point it at your Pi with `?pi=http://<PI_IP>:8091/status` at the end of the file URL.

## What's in here

```
├── print_detect.py              # the detector: watch, test, tune, status, obs-test, alert-test
├── train/train_failure_model.py # training script (I run it on my Mac)
├── models/model-v3.pt           # the current model (5.5 MB); model-v2.pt is the old one
├── widgets/                     # OBS widgets: Spaghetti-O-Meter and Ekno the print cat (+ sprite sheet)
├── config/print-watch.env.example
├── systemd/print-detect.service
├── legacy/print_watch.py        # my first frame collector, replaced by watch mode
├── requirements-pi.txt / requirements-train.txt
└── docs/
```

## What's next

- [x] Collect frames from the printer camera
- [x] Train a model (v1 flopped, v2 works)
- [x] Live watching with the OBS Mayday switch
- [x] Only watch while printing, auto-pause, run 24/7 on the Pi
- [x] Lower the cutoff to 0.3 and use 3 of the last 6 checks
- [x] Train v3 on my own failure frames so it catches thin spaghetti faster
- [x] Get a ping on my phone when it pauses a print (ntfy)
- [x] Status page plus OBS widgets
- [x] Victory lap when a print finishes
- [ ] Discord ping too
- [ ] Catch other failures too, like blobs and layer shifts

## Credits

- Dataset: "spaghetti-segmentation" by isilcala on Roboflow Universe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). My first try used "3d-print-defect" by solehin, also CC BY 4.0.
- Model: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (YOLO11n), AGPL-3.0
- Printer control: [pycentauri](https://pypi.org/project/pycentauri/). OBS control: obsws-python.
- License: AGPL-3.0, same as Ultralytics. See [LICENSE](LICENSE).

Built by Kyree Blanford, ECE student, in December 2026, with help from Claude.

It still helps to check on your printer every so often. This catches problems, but it isn't a reason to leave a print running all day with nobody home.
