# Commands

Everything I actually run, in one place.

## `print_detect.py` (Pi)
`~/print-watch/.venv/bin/python ~/print-watch/print_detect.py <command>`

| Command | What it does |
|---|---|
| `watch` | Live mode (what the service runs) |
| `status` | Printer state, e.g. `idle (0)`, plus progress and the raw numbers the printer reports |
| `obs-test` | Switches OBS to Mayday once (tests the link and password) |
| `victory-test` | Sends the "PRINT DONE" ping with a live photo from the printer camera (needs `NTFY_TOPIC`) |
| `alert-test` | Sends a test push to your phone, plus the newest Mayday snapshot if there is one (needs `NTFY_TOPIC`) |
| `test <folder>` | Runs the model over saved frames; hits saved to `<PRINT_WATCH_DIR>/hits/` |
| `tune <folder> [...]` | Scores frames once (cached), then replays cutoffs 0.25-0.4 × rules 3/4, 3/6, 3/8, 4/8 and shows when each would alert |

### `watch` options
| Option | Default | Meaning |
|---|---|---|
| `--every` | 5 | seconds between checks |
| `--conf` | 0.3 | detection cutoff |
| `--need` / `--window` | 3 / 6 | alert when *need* of the last *window* checks hit |
| `--cooldown` | 600 | seconds before alerting again |
| `--save-every` | 10 | save a frame every N s while printing (0 = off) |
| `--no-pause` / `--no-obs` | | skip pausing / skip OBS |
| `--model` | `~/print-watch/model-v3.pt` | weights file |

Change the service's options in `ExecStart`, then `sudo systemctl daemon-reload && sudo systemctl restart print-detect`.

## Status page
While `watch` runs: `curl http://<PI_IP>:8091/status` (change the port with `STATUS_PORT`). It's read-only. If the port is busy, the log says `status page off` and watching keeps going without it.

## Service
```bash
journalctl -u print-detect -f
sudo systemctl restart print-detect      # after copying a new script or model
sudo systemctl stop print-detect
```

## Printer (pycentauri)
```bash
~/print-watch/.venv/bin/centauri status --host <PRINTER_IP> --json
~/print-watch/.venv/bin/centauri print pause --host <PRINTER_IP> --enable-control
```

## Files
Frames: `<PRINT_WATCH_DIR>/frames/<date>/unlabeled/HHMMSS.jpg` · alert snapshots: `alerts/` · test hits: `hits/` · tune cache: `scores/`

[← Back to README](../README.md)
