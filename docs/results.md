# Results

Here's everything I tested and how it went, in order.

## The models

| Run | Dataset | Images (train / val) | Epochs | mAP50 |
|---|---|---|---|---|
| v1 | 3d-print-defect | 331 / 93, 4 classes | 29 (stopped early) | 0.003 |
| v2 | spaghetti-segmentation v31 | 2,628 / 300, 1 class | 60 (4.7 h on my M3) | 0.601 |
| v3 | v2's data plus my own labeled failure frames | | | 0.828 on my own frames (v2 got 0.486 on those) |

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

## v3: training on my own printer

So I labeled my failure frames from these tests, added them to v2's dataset, and trained v3. On my own printer's frames:

| Model | mAP50 | Recall |
|---|---|---|
| v2 | 0.486 | 0.40 |
| v3 | 0.828 | 0.80 |

Recall is the one I care about, since it's how much of the spaghetti it actually finds, and it doubled. Replaying the fail #2 frames, v3 alerts 37 seconds in instead of 5 and a half minutes. It's been the live model on the Pi since Dec 16.

## The first real catch (Dec 18)

This one I didn't stage. A print started at 12:00, and about 3 minutes in a small blob of spaghetti showed up on the right side of the bed.

- 12:04:20 first hit (0.49), then 0.32 and 0.35 → 3 of the last 6 → Mayday at 12:04:35
- Print paused at 12:04:41, about 20 seconds after the first hit
- The snapshot box was right on the real spaghetti, not a false alarm
- I resumed it to see what happened and it didn't alert again, then I cancelled it

Those frames are early, small spaghetti, which is exactly what I want for the next model.

![Real catch #1](images/real-catch-1.jpg)

## The second real catch (Dec 18, evening, from work)

I started a print remotely over Tailscale while I was at work, about 20 miles away. At 6:51 PM some loose strands started near the middle of the bed. It flagged them at 0.37, paused the print right away, sent the snapshot to my phone (it showed up on my smartwatch too, photo and all), and the Govee app showed the lights at home switched to the Mayday red. This is the whole reason I built it: nobody was home, and the print stopped before it turned into a nest.

![Real catch #2](images/real-catch-2.jpg)

[← Back to README](../README.md)
