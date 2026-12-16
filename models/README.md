# Models

| File | Run | Data | mAP50 | Precision | Recall |
|---|---|---|---|---|---|
| `model-v2.pt` | v2 | spaghetti-segmentation v31 (2,628 train / 300 val) | 0.601 | 0.67 | 0.58 |

- Architecture: **YOLO11n** (2.59 M parameters, 6.4 GFLOPs), 640 px input, single class `spaghetti`
- Trained 60 epochs on an Apple M3 (`mps`), 4.7 h
- Speed: ~10 ms/frame on the M3 GPU, ~4.3 frames/s on a Raspberry Pi 5 CPU

## License & attribution

Trained with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) (AGPL-3.0) on the
**"spaghetti-segmentation"** dataset by *isilcala* on Roboflow Universe, licensed
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The weights are shared under the same
AGPL-3.0 terms as this repository.
