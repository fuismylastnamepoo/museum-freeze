# Museum Freeze

Is standing still in front of a statue the same as freezing?

Museum Freeze runs museum visitors through the visual language of a rodent fear-conditioning test. The interface follows ImageFZ (O'Hara & Co. / Miyakawa lab): **Image**, **B/W** silhouette, **XOR** change between samples, **Trace**, and a freezing timeline. When someone freezes, their trace stops following them and writes "EVIL?".

## Open it

`index.html` is self-contained: the three clips and their tracking data are built in. Open it in a browser from disk; it needs no server and no internet. It is best on a computer, as the layout is about 1400 px wide.

## Clips

| Clip | Length | Who | Notes |
|---|---|---|---|
| IMG_4796 | 13 s | Visitor A (backpack), Visitor B (hoodie), standing statue, seated statue | Handheld, follows A across the gallery, then both stand at the seated statue |
| IMG_4797 | 8.4 s | Visitors A (grey coat), B (white outfit), C (long dark hair), seated statue | Three visitors at a white seated statue |
| IMG_4798 | 5.3 s | Visitor A | Near-static camera, one visitor standing |

## How it works

1. **Find the people** (`pipeline/detect.py`): YOLO11m-seg segments and tracks every person, frame by frame, at 540×960. The model also labels statues as "person". They are kept as their own role, `statue`, in pale stone instead of red, and can be toggled with "count the statues too".
2. **Hold the camera still** (`pipeline/stabilize.py`): ORB features on the room, with people masked out, give frame-to-frame shift/rotate/zoom (a partial affine), chained to the last frame. Every frame is mapped onto one fixed canvas, so the room stays put while the phone's view drifts across it.
3. **Package** (`pipeline/package.py`): writes each clip's stabilized black-and-white video over a dimmed, people-free backdrop (median of frames) as `data/<clip>/video.mp4`. It also writes each person's mask per frame, run-length encoded, as `data/<clip>/data.json`.
4. **Measure freezing** (in the page): at the sample rate (default 2 Hz), each person's silhouette is XOR'd with their own silhouette one sample earlier. The changed area is taken as a share of their body area. A sample is frozen when under 15% changed, held for at least 1 s. Both cutoffs have sliders.

Measured at a 0.5 s lag, walking changed 40–200% of the body between samples. Standing at a statue changed 2–15%. The seated statue changed 5–30% although it never moves: visitors passing in front of it alter its outline, plus some leftover stabilization wobble.

Track roles were assigned by hand after looking at the colour-coded tracks:
- IMG_4796: Visitor A = 1, Visitor B = 12 + 10 (10 is B's foot entering the frame), standing statue = 2 + 7, seated statue = 6
- IMG_4797: Visitor A = 2, B = 3, C = 1, seated statue = 4 + 8. Tracks 9 and 13 (a few frames each) were left out.
- IMG_4798: Visitor A = 1

## Re-running the pipeline

Needs Python with `ultralytics`, `opencv-python-headless`, `lap`, `numpy`, `scipy` and `ffmpeg`.

```
python3 pipeline/detect.py clips/original/IMG_4796.MOV v96   # writes v96_rgb.npy, v96_labels.npy
# stabilize: see stabilize.py (estimate, canvas_for) — saves v96_H.npy
python3 pipeline/package.py v96 "IMG_4796 · two visitors at the seated statue" '[{"name":"Visitor A","role":"visitor","ids":[1]}, ...]' out96
```

Run from one folder: the scripts read and write `vNN_*.npy` there. Track ids can differ between runs, so check the tracks before assigning roles.

## Files

- `index.html`: the standalone page
- `design/Main.dc.html`: source of the Claude design-canvas version, which loads the same data from uploaded assets
- `pipeline/`: detection, stabilization, packaging
- `data/<clip>/`: stabilized video and per-person masks used by the page
- `clips/original/`: the iPhone clips as recorded

The clips show real museum visitors, seen from behind. The repository is private.
