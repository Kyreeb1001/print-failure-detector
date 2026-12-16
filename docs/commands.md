# Commands

Everything I actually run, in one place.

## `print_detect.py` (Pi)
`~/print-watch/.venv/bin/python ~/print-watch/print_detect.py <command>`

| Command | What it does |
|---|---|
| `watch` | Live mode (what the service runs) |
| `status` | Printer state, e.g. `idle (0)` |
| `obs-test` | Switches OBS to Mayday once (tests the link and password) |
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
| `--model` | `~/print-watch/model-v2.pt` | weights file |

Change the service's options in `ExecStart`, then `sudo systemctl daemon-reload && sudo systemctl restart print-detect`.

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
