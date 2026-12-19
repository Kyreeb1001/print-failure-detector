# Printer status codes (Centauri Carbon)

These are the numbers the printer reports as `PrintInfo.Status` (from `centauri status --json`). The detector only watches when it's 13, which means printing. The "seen" column is what I actually saw on my printer.

| Code | Meaning | Seen on my printer |
|---|---|---|
| 0 | Idle | ✅ |
| 1 | Prep (homing / leveling) | ✅ during start |
| 5 | Pausing | ✅ right after Pause |
| 6 | Paused | ✅ after an auto-pause |
| 7 | Stopping | ✅ right after Cancel |
| 8 | Stopped | ✅ after Cancel |
| 9 | Completed | documented |
| **13** | **Printing** | ✅ |
| 14 | Error | documented |
| 16 | Prep (likely heating) | ✅ during start |
| 20 | Prep / resuming | ✅ during start and right after Resume |
| 21 | Prep (unknown step) | ✅ once during start |

Centauri Carbon 2 adds 27 (switching filament), 28 (filament load complete), 29 (unloading filament).

Observed sequences:
- **Start:** 16 → 1 → 16 → 20 → 16 → 20 → 1 → 21 → 16 → **13**
- **Pause / resume:** 13 → 5 → … → 20 → 13
- **Auto-pause (Dec 18):** 13 → 5 → 6
- **Cancel:** 7 → 8 → 0

[← Back to README](../README.md)
