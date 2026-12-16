# Training

I train on my MacBook (M3) because Apple's GPU (`mps`) is way faster than the Pi for this. The script is [`train/train_failure_model.py`](../train/train_failure_model.py).

## 1. Environment
Use Python 3.12 or 3.13. My Homebrew Python was 3.15 and some packages didn't support it yet, so I used Miniconda's 3.13 instead.
```bash
cd train
python3.13 -m venv .venv
.venv/bin/pip install -r ../requirements-train.txt
```

## 2. Dataset
1. Open a dataset on **Roboflow Universe** (free account), e.g. *spaghetti-segmentation* by isilcala (CC BY 4.0)
2. **Dataset** tab → newest version → **Download Dataset** → format **YOLOv11** → download the zip
3. Unzip into `train/datasets/<name>/`

The script can download through the Roboflow API, but it gave me a 404 for someone else's public dataset, so I just download the zip by hand. The dataset I used has outline (segmentation) labels instead of boxes, and that's fine. Ultralytics turns them into boxes on its own.

## 3. Train
```bash
caffeinate -ims .venv/bin/python train_failure_model.py --data spaghetti-segmentation --name v2 --epochs 60
```

| Option | Default | Meaning |
|---|---|---|
| `--data` | *(Roboflow API download)* | folder in `datasets/` |
| `--name` | `v1` | run name → `runs/<name>/weights/best.pt` |
| `--epochs` | 100 | max rounds |
| `--patience` | 30 | stop after this many rounds without improvement |
| `--resume` | | continue an interrupted run (`--resume --name v2`) |

Things I learned the hard way:
- `caffeinate -ims` keeps the Mac awake. Plain `-i` still let mine fall asleep once. For a run that's already going: `caffeinate -ims -w $(pgrep -f train_failure_model.py | head -1)`
- Pause / continue without losing progress: `kill -STOP <pid>` / `kill -CONT <pid>`
- v2 took 4.7 hours for 60 epochs (about 4.5 min each), and the Mac was pretty sluggish the whole time. I ran it overnight.

## 4. Test
```bash
.venv/bin/python train_failure_model.py --test <folder of frames> --name v2
```
Streams frames one at a time (low memory), saves frames with detections to `runs/test-<name>/`, lists hits by time.

## 5. Deploy to the Pi
```bash
scp runs/v2/weights/best.pt <PI_USER>@<PI_IP>:~/print-watch/model-v2.pt
ssh <PI_USER>@<PI_IP> sudo systemctl restart print-detect
```

## Reading the output
| Column | Good sign |
|---|---|
| `box_loss`, `cls_loss` | trending **down** |
| `mAP50` | trending **up**; > 0.5 is solid here |
| precision / recall | how often a "spaghetti" call is right / how much spaghetti it finds |

[← Back to README](../README.md)
