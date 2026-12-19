# Troubleshooting

Every problem I ran into while building this, and what fixed it.

| Symptom | Cause | Fix |
|---|---|---|
| `pip install` fails building `pillow-avif-plugin` | Python too new (3.15) | use Python 3.12/3.13 |
| Roboflow 404 "workspace does not exist" | API can't pull another user's workspace | download the YOLOv11 zip by hand |
| Training paused overnight | Mac slept (`caffeinate -i` not enough) | `caffeinate -ims`; or `--resume --name <run>` |
| `OBSSDKError` / failed to identify | wrong OBS password on the Pi | resend `/etc/print-watch.env` ([setup step 5](setup-pi.md#5-settings-file)); compare lengths: `awk -F= '/OBS_WS_PASSWORD/{print length($2)}' /etc/print-watch.env` |
| `couldn't reach OBS` | OBS closed or WebSocket off | OBS → Tools → WebSocket Server Settings → Enable |
| Pasting a secret into `read -s` saved the wrong text | clipboard held something else | send it over SSH instead of pasting |
| `sed: couldn't open temporary file /etc/...` | users can't create files in `/etc` | overwrite the owned file with `cat >` |
| `spaghetti seen` but never alerts | hits too sparse for the rule | lower `--conf` / widen `--window` (run `tune` first) |
| `printer: unreachable` | printer off or its IP changed | check the printer; reserve its IP |
| Log shows numbers like `16`, `20` | printer prep states | see [printer status codes](printer-status-codes.md) |
| `status page off: port 8091 busy` | something else is using the port | set `STATUS_PORT` to another number |
| Widgets say PI OFFLINE | wrong address, or `watch` isn't running | `curl http://<PI_IP>:8091/status` from the Mac |
| No phone ping | app subscribed to a different topic | the topic in the app and `NTFY_TOPIC` have to match exactly |

[← Back to README](../README.md)
