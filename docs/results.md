# Results

Here's everything I tested and how it went, in order.

## The models

| Run | Dataset | Images (train / val) | Epochs | mAP50 |
|---|---|---|---|---|
| v1 | 3d-print-defect | 331 / 93, 4 classes | 29 (stopped early) | 0.003 |
| v2 | spaghetti-segmentation v31 | 2,628 / 300, 1 class | 60 (4.7 h on my M3) | 0.601 |

v1 basically learned nothing. When I looked at the training images, the labels were all over the place: big spaghetti messes with a tiny box in one corner, boxes around normal first layers, and only a few hundred images split across four classes. The code and setup were fine. It was the data.

v2 used a much bigger dataset with one class (spaghetti) and clean outlines. It landed at 0.601 mAP50, about the same as the dataset author's own model (0.598), and it was still slowly improving when it hit 60 epochs.

![v2 training curves](images/training-v2.png)

Here's v2 on validation images (from the dataset, CC BY 4.0):

![v2 predictions on validation images](images/val-predictions.jpg)

## Does it cry wolf?

Before anything else I wanted to make sure it wouldn't flag good prints.

| Frames | What was in them | Alerts |
|---|---|---|
| 5,369 | a full tentacle print, then the printer sitting idle all night with the lights off | 0 |
| about 550 | idle printer the next morning | 0 |

The Mac and the Pi gave the exact same results on these.

## Failure tests

**Fail #1:** I started a cube, paused it, scraped the part off, and hit resume so it printed into the air. The model flagged all 9 frames in the spaghetti window and nothing outside it. It took about 2 and a half minutes before the mess was big enough to get its first hit, though.

**Live test:** with the watcher running, I dropped the spaghetti from fail #1 back on the bed. It saw it right away and triggered Mayday in 10 seconds. After that it stayed quiet for the cooldown, like it should.

**Auto-pause test (fail #2):** same cube trick, but this time I let the Pi handle it. This print made a few thin loose loops instead of a big mess, and the model only saw them every so often. It never got 3 hits close enough together, so it didn't pause. I cancelled it myself at the 5-minute mark. The good news is the printer status check worked: once I cancelled, it stopped watching.

## Tuning

So I added a `tune` command that scores every saved frame once, then replays different settings to see when each one would have alerted.

| Cutoff | Rule | What it caught |
|---|---|---|
| 0.4 or 0.35 | any | fail #1, the live test, missed fail #2 |
| 0.3 or 0.25 | 3 of 4, 3 of 6, 3 of 8 | all three |
| any | 4 of 8 | missed fail #2 |

The cutoff was the problem. Fail #2's thin strands scored around 0.3 to 0.4, right under my 0.4 line. So I went back to the 5,369 clean frames from the night before and ran `tune` on them too. At 0.3, only one frame out of all of them even scored that high, and nothing came close to an alert. At 0.25 it would have cried wolf once, at 8 PM. So 0.3 with 3 of the last 6 checks is the new default.

Even then, it caught fail #2 about 5 and a half minutes in, which is too slow. That's what v3 is for: I'll label my own failure frames from these tests and train on them, so it learns what thin spaghetti looks like on my printer specifically.

[← Back to README](../README.md)
