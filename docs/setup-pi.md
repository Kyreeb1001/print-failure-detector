# Setup: Raspberry Pi

This is how I set up my Pi to run the detector 24/7. Mine is a Raspberry Pi 5 (8 GB) on Raspberry Pi OS (Debian 13) with Python 3.13, plus an external HDD for the frames.

Placeholders: `<PI_IP>`, `<PI_USER>`, `<PRINTER_IP>`, `<MAC_IP>`.

## 1. System packages
```bash
sudo apt install -y python3-venv libgl1 libglib2.0-0
```

## 2. Python environment
```bash
mkdir -p ~/print-watch
python3 -m venv ~/print-watch/.venv
~/print-watch/.venv/bin/pip install ultralytics pycentauri obsws-python
```
Heads up: on the Pi, `pip install ultralytics` pulled the NVIDIA version of PyTorch (all those `nvidia-*` packages). It still runs fine on the CPU, it just takes up a few extra GB. I haven't cleaned that up yet.

## 3. Code and model
```bash
scp print_detect.py models/model-v3.pt <PI_USER>@<PI_IP>:~/print-watch/
```

## 4. Frame storage
```bash
sudo mkdir -p /media/Storage/print-watch
sudo chown <PI_USER>: /media/Storage/print-watch
```
(Change the path with `PRINT_WATCH_DIR`.)

## 5. Settings file
Create it once with the right owner and permissions (it holds the OBS password):
```bash
sudo touch /etc/print-watch.env && sudo chown <PI_USER>: /etc/print-watch.env && sudo chmod 600 /etc/print-watch.env
```
Then fill it in from the Mac, where my OBS password already lives in `~/.zshrc`. This way the password never shows up on screen. I tried pasting it at first and the wrong thing got saved, so I do it like this now:
```bash
printf 'PRINTER_CAM_URL=http://<PRINTER_IP>:3031/video\nOBS_HOST=<MAC_IP>\nOBS_PORT=4455\nOBS_WS_PASSWORD=%s\n' "$OBS_WS_PASSWORD" \
  | ssh <PI_USER>@<PI_IP> "cat > /etc/print-watch.env"
```
See [`config/print-watch.env.example`](../config/print-watch.env.example) for all variables. `print_detect.py` reads the file itself.

## 6. Check the links
```bash
~/print-watch/.venv/bin/python ~/print-watch/print_detect.py status     # → idle (0)
~/print-watch/.venv/bin/python ~/print-watch/print_detect.py obs-test   # OBS jumps to Mayday
```
OBS needs **Tools → WebSocket Server Settings → Enable WebSocket server** (port 4455, authentication on). Reserve the Mac's IP in your router so `OBS_HOST` stays valid.

Optional phone ping: install the ntfy app, subscribe to a long random topic name, add `NTFY_TOPIC=<that name>` to `/etc/print-watch.env`, then run `print_detect.py alert-test`.

## 7. Service
Edit `<PI_USER>` in [`systemd/print-detect.service`](../systemd/print-detect.service), then:
```bash
sudo cp systemd/print-detect.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now print-detect
journalctl -u print-detect -f
```
You should see `status page on port 8091` near the top. `curl http://<PI_IP>:8091/status` from another computer should give you a line of JSON.

[← Back to README](../README.md)
