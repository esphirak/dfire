# Fire and Smoke Detection project: handoff notes

These notes carry over an earlier conversation with Claude so a new Claude Code
session in VS Code can continue where it left off.

## How to work with me
- I'm a student. Go **one small step at a time**, in plain language. Too much at once overwhelms me.
- Before giving a new step, wait for me to report the result of the last one.
- I work in VS Code on Windows (PowerShell), Lenovo ThinkPad X1 Carbon, Intel Core Ultra 7 256V, no NVIDIA GPU (CPU only).
- Remind me which stage we're in when we move on.

## Project (from my proposal)
Fire and Smoke Detection Using Computer Vision.
Objective: detect early fire hazards from images/videos. Techniques: YOLO, CNN, segmentation.
Dataset: D-Fire (FireNet optional). Extension: real-time emergency alert system.

## Stages
| Stage | What | Status |
|---|---|---|
| 1 | CNN classifier: whole photo is none / smoke / fire / both | **Done** |
| 2 | YOLO detection: boxes around fire and smoke | **Done** |
| 3 | Real-time alert from webcam/video (OpenCV + YOLO, alert after several frames in a row) | **Done** |
| Future work | Segmentation (not done; presented as future work, not as a skipped stage) | Not started |

**Renumbered 2026-12-07:** the real-time alert used to be "Stage 4" with segmentation as "Stage 3". The student asked
to make the alert Stage 3 and move segmentation to future work, so nothing looks skipped. Files were renamed:
`stage4_alert.py` -> `stage3_alert.py`, `stage4_screen.py` -> `stage3_screen.py`, `RUN_STAGE4.txt` -> `RUN_STAGE3.txt`.
Older notes below use the new names. In slides and docs, call the teacher's CNN the "baseline CNN".

## Project folder: `D:\Y3 S1\Project Practicum\dfire`
- `DFire/` original D-Fire download, already split: `train/images`, `train/labels`, `test/images`, `test/labels`. Do not modify.
- `DFire_splits/` official lists `dfire_train.txt`, `dfire_test.txt` (may be missing; optional).
- `Dataset_fire/` built by `build_fire_dataset.py` (version 5) for Stage 1: `train` / `validation` / `test`, each with `none`, `smoke`, `fire`, `both`.
  Counts: train 1530/1530/803/1530, val 270/270/141/270, test 400/400/220/400 (none/smoke/fire/both).
- `Fire_Stage1_CNN.ipynb` teacher's CNN adapted to 4 classes (200x200, 10 epochs, class weights). Saves `models/fire_cnn_stage1.h5`.
- `Fire_Stage1_Improved.ipynb` MobileNetV2 transfer learning (224x224, augmentation, early stopping). Saves `models/fire_mobilenet_stageB.keras`.
- `history/` training logs (CSV, one row per epoch): `history_fire.csv` (baseline CNN), `history_fire_mobilenet_stageA.csv`,
  `history_fire_mobilenet_stageB.csv`. Both Stage 1 notebooks read and write them there (moved here 2026-12-07).
- `graphs/` (laptop only, not in git): presentation graphs and pictures, e.g. Stage 2 `results.png`, `test_BoxPR_curve.png`,
  `test_confusion_matrix.png`, and `beacon_preview.png`. No code reads them. Moved here 2026-12-07.
- `dfire.yaml` YOLO data config (see Stage 2).
- `COMMANDS.txt` plain-language cheat sheet of every command (setup, alert, test video, errors). Keep it updated when commands change.

## Key facts
- D-Fire label files are YOLO format: `class cx cy w h`, normalized 0-1. Empty file = no fire/smoke.
- **Class IDs: 0 = smoke, 1 = fire.** Confirmed by matching published counts (1,164 fire-only, 5,867 smoke-only, 4,658 both) and by checking label files against images.
- Validation for Stage 1 was a random 15% of the training images (D-Fire has no official validation list).
- The "Test accuracy" printed right after training in the baseline notebook is measured on training data. Always report the "Real test accuracy".

## Stage 1 results (1,420 test images)
| Model | Real test accuracy |
|---|---|
| Baseline CNN (teacher's) | 70.14% (overfits: train 97.7%, val ~70%, val loss lowest at epoch 2) |
| MobileNetV2 fine-tuned | 78.87% (much less overfitting) |

Baseline weakest: smoke recall 0.59; often guesses "both". MobileNetV2: smoke recall 0.74, but more smoke photos called "none" (83 vs 49).
Remaining errors: tiny flames at night, faint smoke, ambiguous hazy scenes, possible label noise.
All numbers are also saved in a claude.ai Sheet called "Fire and Smoke Stage 1 Results".

**Project log doc:** "Fire and Smoke Detection Project Log" (https://claude.ai/artifact/FceifSJdXeN6pX3cwn3L8h).
Update it every time a stage finishes: the stage table's status, the stage's own section, and the presentation outline.
**Graph Q&A study doc:** "Presentation Graph Q&A Guide" (https://claude.ai/artifact/Dpu3cPStE3mtf3623MLbSN): every
presentation graph explained (how to read, numbers, likely teacher questions + answers), glossary, big-picture questions.
Note: Ultralytics confusion matrices have columns = TRUE and rows = PREDICTED (the opposite of the Stage 1 matrices).
**Slide deck:** "Fire and Smoke Detection" (https://claude.ai/artifact/GBkf419ZHsmHPHXZiVwtYo), 16 slides built 2026-12-07:
cover, problem, approach (4 stages), data, Stage 1 (CNN overfit, MobileNetV2), Stage 2 (why YOLO, training curves,
test results, confusion matrix, threshold), Stage 3 (alert rule, live demo, tests), limitations, conclusion. Speaker
notes on every slide. Cover still has placeholders [Your name] [Student ID] [Course] [Date].
**The student now edits the deck in Canva: design "Fire Detection" (id DAHdAUhmBVs). Make deck changes there.** Saved 2026-12-07:
"Baseline CNN" wording (slides 5-6); 3 stages on slide 3; alert slides 12-14 and conclusion = Stage 3; segmentation
under "Future work" on slide 15. The speaker notes did not come across into Canva.

## Environments
- TensorFlow work (Stage 1): the environment used for the notebooks (the one with TensorFlow installed).
- YOLO work (Stage 2+): `.venv-yolo` in the project folder, Python 3.14.7, torch 2.15.0+cpu, ultralytics 8.4.211.
  Activate with `.venv-yolo\Scripts\activate`.
- `yolo predict model=yolo26n.pt source=https://ultralytics.com/images/bus.jpg` worked: 4 persons + 1 bus, ~115 ms per image on CPU.

## Where we stopped (Stage 2, step 2-3)
1. Create `dfire.yaml` in the project folder (absolute path needed, since Ultralytics resolves relative paths against its own datasets folder):
   ```yaml
   path: D:/Y3 S1/Project Practicum/dfire/DFire
   train: train/images
   val: test/images
   names:
     0: smoke
     1: fire
   ```
   Note: this uses the test images for validation, so the final test score isn't fully independent. Tighten this before the real training run (e.g. carve a validation set from train).
2. Tiny test run to check everything connects and time one epoch:
   ```
   yolo detect train data=dfire.yaml model=yolo26n.pt epochs=1 imgsz=320 fraction=0.05 batch=16
   ```
   **Done 2026-11-13** (`runs/detect/tiny_test`): pipeline works. 861 train images took ~1 min (~1.1 s per batch of 16), validating 4,302 test images ~1.5 min.
   Scores ~0 as expected (the 5% slice was the first files alphabetically, 859 of 861 empty). Estimate: full epoch ~20 min at imgsz=320, ~80 min at 640 on this CPU.
   YOLO flagged 4 test labels as out-of-bounds (ignored) and re-saved 12 slightly corrupt test JPEGs in place (WEB11243-WEB11323).
3. Decided: full training is too slow on this CPU, so it runs on **Kaggle (free GPU)**. Kaggle already hosts D-Fire, so no upload.
4. **Next: `Stage2_YOLO_Kaggle.ipynb`** (in this repo). Run it on Kaggle: add the D-Fire dataset as input, GPU on, Internet on.
   First with `QUICK = True` (~5 min check), then `QUICK = False` via Save Version → Save & Run All.
   It checks 0 = smoke / 1 = fire against the published counts, keeps 15% of train aside for validation in blocks of 50
   consecutive file names (neighbouring video frames are near-copies), trains yolo26n at 640, tests on the official test set,
   and collects `best.pt` + plots in `/kaggle/working/to_download`. Download `best.pt` to the laptop project folder (git-ignored).
5. **Kaggle QUICK run done 2026-11-21.** Kaggle copy = sayedgamal99/smoke-fire-detection-yolo (GAIA's D-Fire):
   train 14,122 / val 3,099 / test 4,306 (its own val folder is used). Label check matched exactly
   (both 4,658, none 9,838, smoke-only 5,867, fire-only 1,164). 1 epoch on 1,500 images: 41 s on a Tesla T4, mAP50 0.03 (expected for 1 epoch).
   Found: the Kaggle input drive is slow (~8 MB/s) and read-only, so epochs wait on photo reads, and YOLO skipped
   ~0.2% slightly corrupt JPEGs it couldn't repair in place. Added cell 3b: in the full run the dataset is copied
   to `/tmp/dfire_local` first (~10 min), which fixes both.
6. **Full Kaggle run done 2026-11-22** (QUICK = False, with cell 3b). Test results on the 4,306 official test photos:
   | Measure | Smoke | Fire | Overall |
   |---|---|---|---|
   | Precision | 0.841 | 0.726 | 0.783 |
   | Recall | 0.797 | 0.664 | 0.731 |
   | mAP50 | 0.843 | 0.715 | 0.779 |
   | mAP50-95 | 0.520 | 0.376 | 0.448 |
   Fire is harder than smoke (fire boxes are often tiny, e.g. small flames at night). Trained all 60 epochs; val mAP50 plateaued ~0.785
   from epoch ~40 (val 0.787 vs test 0.779, so no leak). Smoke/fire almost never confused (test: 30 fire->smoke, 18 smoke->fire);
   missed: 81 smoke, 172 fire. Confusion-matrix background counts are at conf 0.001, not real false alarms.
   Best F1 0.75 at confidence ~0.34 -> starting threshold for Stage 3. Plots are in the laptop project folder.
7. **Stage 2 finished 2026-11-26.** Trained model is at `models/yolo_stage2/best.pt` (5.3 MB; git-ignored).
   Gotchas met on the way:
   - A `.pt` file is a zip inside: Windows/browser may save it as `best.zip`. Never "Extract All"; just rename to `best.pt`.
   - The project folder was renamed from `DFire_detection` to `dfire`, which broke `.venv-yolo`'s `yolo.exe` launcher
     (hard-coded old path). Fixed with `python -m pip install --force-reinstall --no-deps ultralytics`.
   - Always `cd "D:\Y3 S1\Project Practicum\dfire"` and `.venv-yolo\Scripts\activate` first (another project, D:\risin_ai, has its own .venv).
   Laptop test: random fire test photo chosen with
   `$f = Get-ChildItem DFire\test\labels\*.txt | Where-Object { (Get-Content $_) -match '^1 ' } | Get-Random`,
   then `yolo predict model=models/yolo_stage2/best.pt source="DFire\test\images\$($f.BaseName).jpg" conf=0.34`.
   AoF07894.jpg (night camera frame): tiny distant flame boxed as fire 0.72. Results go to `runs/detect/predict-N`.
8. **Next: Stage 3, real-time alert.** Small Python script: OpenCV reads webcam or a video file, runs `best.pt` each frame
   (conf ~0.34), draws boxes live, raises ALERT only when fire/smoke is seen in several consecutive frames.
   **Written 2026-11-26: `stage3_alert.py`.** `python stage3_alert.py` (webcam) or `--source video.mp4`. Alert rule:
   ALERT when at least 5 of the last 8 frames had fire or smoke (AlertTracker); snapshot saved to `alerts/` (git-ignored)
   when an alert starts; shows FPS; Q quits.
   **First laptop run 2026-11-26: works.** Webcam at 16.7 FPS on CPU. Wildfire video on a phone held to the webcam:
   smoke 0.80, fire 0.34 / 0.36 -> "ALERT: FIRE + SMOKE DETECTED". Fire confidence is low through a phone screen.
   Stop it by clicking the video window and pressing Q (Ctrl+C in the terminal gives a harmless KeyboardInterrupt).
   **Next:** false-alarm test: point the webcam at an ordinary room, a lamp, red/orange objects; it should stay "Monitoring...".
   Other camera: `--source 1` (external webcam is usually 1). Video file: `--source video.mp4`.
   Tall/vertical videos: the window is shrunk to fit (default max 720 px tall, 1280 wide; `--display-height 900` for bigger)
   and can be resized with the mouse; the model still sees the full-size frame. FPS now bottom-left.
   Several videos in a row: put them in `videos\` and run
   `foreach ($v in Get-ChildItem videos\*.mp4) { python stage3_alert.py --source $v.FullName }` (Q = next video, Ctrl+C = stop).
   **`make_test_video.py`** (2026-11-26): builds a 60 s `test_video.mp4` from random D-Fire TEST photos cycling
   none -> smoke -> fire -> both, 5 s each, true answer written under each photo (top 60 px left free for the alert banner).
   `python make_test_video.py [--seed N]`, then `python stage3_alert.py --source test_video.mp4`. Still photos, not moving fire.
   **`stage3_screen.py`** (2026-11-27): screen version. mss grabs the screen, the model runs on it, and a
   transparent, click-through, always-on-top tkinter layer draws the boxes + alert over the screen; the layer is
   excluded from capture (SetWindowDisplayAffinity WDA_EXCLUDEFROMCAPTURE) so the model doesn't see its own boxes.
   Needs `python -m pip install mss` (plain `pip` launcher is broken by the folder rename). Stop: Ctrl+Shift+Q.
   Reuses AlertTracker/CONF/MODEL_PATH from stage3_alert.py. Has a drawn warning beacon left of the alert bar:
   grey when calm, flashing red with light rays only when the alert is on AND fire (not smoke alone) is seen.
   Screen version only. **Ran 2026-12-03: works.** YouTube 4K fireplace: 9.9 FPS full screen, boxes aligned
   (DPI ok), fire up to 0.80, alert + beacon on. One false box (fire 0.39) on a dark empty patch.
   **False-alarm test done 2026-12-03:** room, lamp, bright light, red objects -> stayed "Monitoring...", no fire boxes.
   **Test-video score 2026-12-03: 11 of 12 right (92%).** The student first counted 10/12, but one of the two
   "wrong" ones (AoF07046, foggy night, true answer NONE) was actually correct: fog was not mistaken for smoke.
   The real miss: WEB11250 (true SMOKE), faint distant smoke seen through a car mirror -> stayed "Monitoring...".
   **Stage 3 finished 2026-12-03** (marked Done in the project log).
9. **Next:** ask the teacher whether segmentation (now future work) is required and whether a live demo is expected;
   then build the presentation slide deck from the project log.
   Project also cloned onto a second laptop (Python 3.13.5 via `py`; needs its own .venv-yolo and a copy of best.pt).
