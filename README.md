# 🍝 Print Failure Detector

My printer has a camera, so I figured it should actually do something with it.

This runs on my Raspberry Pi and watches my Elegoo Centauri Carbon while it prints. If it sees spaghetti, it pauses the print, flips my stream to the Mayday scene, and turns my room lights red. Everything stays on my own network. No cloud, no accounts.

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
        YOLO --> CONF{3 hits in the<br/>last few checks?}
    end
    CONF -->|yes| PAUSE[Pause the print]
    CONF -->|yes| OBS[OBS on my Mac<br/>switches to Mayday]
    OBS --> LIGHTS[Room lights go red]
    PAUSE --> PRN
    MAC[MacBook M3] -.->|trains the model| PI
```

The Pi checks the camera every 5 seconds, but only while the printer says it's actually printing. One weird frame isn't enough to set it off. It needs 3 hits within the last few checks. Once that happens, it pauses the printer over my local network, tells OBS to switch scenes, and saves a snapshot. It also keeps a frame every 10 seconds while printing, so I keep building my own dataset.

My Mac does the training (Apple's GPU is way faster for that), and the Pi does the watching. The Pi runs the model at about 4 frames a second on its CPU, which is way more than it needs for one check every 5 seconds.

## How it's going

| Test | Result |
|---|---|
| Model v2 on images it never trained on | mAP50 0.601 (precision 0.67, recall 0.58) |
| About 6,000 frames of normal prints and an idle printer, lights off overnight | 0 false alarms |
| Failed print #1, a big spaghetti mess | caught |
| Spaghetti dropped on the bed during a live run | caught, paused and Mayday in 10 seconds |
| Failed print #2, a few thin loose strands | missed at cutoff 0.4, caught at 0.3 but about 5 minutes in |

My first model (v1) scored basically zero, 0.003. Same code, same hardware. The dataset's labels were just bad: tiny boxes on huge messes, boxes around perfectly normal layers. Switching to a better labeled dataset took it to 0.601.

The second test is the one I'm still working on. Thin strands are harder for it to see than a big tangled mess, so it's slow to react to them. The fix is training a v3 on my own failure frames, which I already have from these tests.

More detail in [docs/results.md](docs/results.md).

## Setting it up

The short version, on the Pi:

```bash
sudo apt install -y python3-venv libgl1 libglib2.0-0
python3 -m venv ~/print-watch/.venv
~/print-watch/.venv/bin/pip install -r requirements-pi.txt
cp print_detect.py models/model-v2.pt ~/print-watch/
# fill in config/print-watch.env.example and save it as /etc/print-watch.env (chmod 600)
~/print-watch/.venv/bin/python ~/print-watch/print_detect.py status     # can it see the printer?
~/print-watch/.venv/bin/python ~/print-watch/print_detect.py obs-test   # does OBS switch?
# then install systemd/print-detect.service
sudo systemctl enable --now print-detect && journalctl -u print-detect -f
```

The full walkthrough is in [docs/setup-pi.md](docs/setup-pi.md). If you want to train your own model, see [docs/training.md](docs/training.md).

Other docs: [commands](docs/commands.md), [printer status codes](docs/printer-status-codes.md), [troubleshooting](docs/troubleshooting.md).

## What's in here

```
├── print_detect.py              # the detector: watch, test, tune, status, obs-test
├── train/train_failure_model.py # training script (I run it on my Mac)
├── models/model-v2.pt           # the trained model (5.5 MB)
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
- [ ] Lower the cutoff to 0.3 and use 3 of the last 6 checks (double checking it on 5,369 clean frames first)
- [ ] Train v3 on my own failure frames so it catches thin spaghetti faster
- [ ] Get a ping on my phone or Discord when it pauses a print
- [ ] Catch other failures too, like blobs and layer shifts

## Credits

- Dataset: "spaghetti-segmentation" by isilcala on Roboflow Universe, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). My first try used "3d-print-defect" by solehin, also CC BY 4.0.
- Model: [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (YOLO11n), AGPL-3.0
- Printer control: [pycentauri](https://pypi.org/project/pycentauri/). OBS control: obsws-python.
- License: AGPL-3.0, same as Ultralytics. See [LICENSE](LICENSE).

Built by Kyree Blanford, ECE student, in December 2026, with help from Claude.

It still helps to check on your printer every so often. This catches problems, but it isn't a reason to leave a print running all day with nobody home.
