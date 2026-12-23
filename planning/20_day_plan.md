# Soccer Formation Detection: 20-Day Plan

## Context

This turns the [rough project plan](dynamic_soccer_formation_recognition_plan.md) into 20 workdays of 1-1.5 hours each. The goal is to learn CV/ML, then some frontend. Research stays within 2 days and CV/ML gets most of the time. Claude guides, debugs and unblocks, and takes on more of the engineering only if time runs short. Day 1 is the next workday.

**Outcome:** a pipeline that finds player positions in broadcast clips, a model that predicts both teams' formations over time, and a small web app that shows the results.

**Fixed deadline:** the model is finished and ready to present by Day 20. **Flexible:** the frontend. It can move past Day 20, or Claude can build it in one short workday.

## Is 20 days realistic?

**Yes, but it's tight.** The budget is 20-30 hours in total. It works under these conditions:

- Start from pretrained detection and pitch models. Fine-tune one of them; train nothing from scratch.
- Stop perception work on Day 9, or Day 11 at the latest (Path C). SoccerNet's ground-truth positions can stand in for any weak stage.
- Claude writes the plumbing (downloads, file loaders, labelling tool, API scaffold). You write the CV/ML logic.
- The database/accounts/deployment extension probably won't fit in the 20 days. It gets its own list at the end.

## Three paths through the 20 days

Path A is the default. Paths B and C move the frontend after Day 20; the model and README are due on Day 20 on every path.

| Path | Decide on | Choose it when | CV | Formation model | Rest of the 20 days | Frontend |
|---|---|---|---|---|---|---|
| **A. On track** (ideal) | - | Checkpoints are met | Days 3-9 | Days 10-16 | Days 17-20: app and README | Done by Day 20 |
| **B. Model needs work** | Day 16 | The model doesn't beat the template baseline, or fails on clips | Days 3-9 | Days 10-16 | Days 17-19: fix the largest error source. Day 20: README | After Day 20 |
| **C. CV needs longer** | Day 9 | Tracking, teams or pitch mapping isn't usable yet, or you want more time to understand it | Days 3-10 or 3-11 | Days 11-17 or 12-18 | Remaining 1-2 days: model fixes. Day 20: README | After Day 20 |

- **Frontend after Day 20:** you build it in 3-5 days, or Claude builds it in one short workday.
- **Path C is capped at 2 extra days.** After that, GSR ground truth replaces the weak stage. The formation days keep their order and simply move 1-2 days later.
- **Path C leaves less room for model fixes** (2 days after a 1-day extension, 1 day after a 2-day extension), so take only the days you need.

## Decisions and the facts behind them

| Topic | Decision | Why |
|---|---|---|
| Data | Two sources: video clips for CV, tracking data for the formation model | SoccerNet GSR has no formation labels and only 30 s clips. In 8 sampled clips, both teams had 8+ outfield players visible in only 3-52% of frames |
| Classes | 4-4-2, 4-2-3-1, 4-3-3, back three | 19 / 19 / 4 / 10 team-matches. The 2 diamond line-ups are left out unless a labelled window clearly fits a class |
| "Uncertain" | A low-confidence or too-few-players output, not a trained class | It has no consistent shape to learn |
| Labels | Starting formations as rough labels, plus about 150 windows labelled by you | Teams change shape during a match. Two industry providers agreed on only 65% of 2022 World Cup starting formations, so 100% accuracy isn't a sensible target |
| Baseline | Roboflow `sports` soccer demo instead of the SoccerNet GSR baseline | The GSR baseline needs Python 3.9 and an old `mmcv`; installing it could use up a whole day |
| Compute | Colab for GPU work and large files, Mac for everything else | The Mac is an M2 with 8 GB RAM and about 25 GB free |

**Data sizes**
- **SoccerNet GSR:** about 35 GB in full, about 180 MB per clip. Download single clips only, never a full split.
- **SkillCorner:** 20 matches, about 90 MB of tracking each. Players off camera are estimated and flagged with `is_detected`.
- **Bundesliga (DFL/Sportec):** 7 matches, about 2.6 GB in total. Convert on Colab to small Parquet files.

**Fixed test matches (never used for training or tuning):** SkillCorner 1953632, 1959846, 1996435, 1927964; Bundesliga J03WN1, J03WOY. Together they cover all four classes: 4-4-2 ×3, 4-2-3-1 ×4, back three ×3, 4-3-3 ×2.

## How each day works

1. **Start (5 min):** tell Claude "Day N". You get a short concept primer and any starter code.
2. **Build (45-70 min):** you write the core part. If you're stuck for 15 minutes, ask. Hints come first, full code if you want it.
3. **Finish (10 min):** add 3-5 lines to `docs/devlog.md`, commit and push.

If a day overruns, Claude finishes the plumbing and you carry on to the next day. **[You]** marks the learning core; **[Claude]** marks work that can be handed over.

---

## Phase 1: Research and baseline (Days 1-2)

**Day 1: Understand the data**
- Learn: how GSR annotations link boxes, track IDs, teams and pitch positions.
- [Claude] Script that downloads individual GSR clips. [You] Load one clip's labels, draw boxes on a frame, and plot the same players on a 2D pitch.
- Done when: a side-by-side image of frame and pitch is saved and pushed.

**Day 2: Run a baseline and set label rules**
- Learn: the detect → track → team → pitch pipeline.
- [You] Run the Roboflow demo's `RADAR` mode on Colab with one sample video and one GSR clip, and note where it fails. Write one page of labelling rules with a sketch per formation.
- Done when: the output video is reviewed and `docs/labeling_rules.md` exists.

## Phase 2: Player pipeline (Days 3-9)

**Day 3: Player detection**
- Learn: confidence, IoU, non-max suppression, precision and recall.
- [You] Run the pretrained detector on 3-5 GSR clips. Write the IoU matching and compute precision and recall yourself.
- Done when: you have a baseline score table and 5 saved failure examples.

**Day 4: Fine-tune the detector (Colab)**
- Learn: transfer learning, image size, reading training curves, and what a PyTorch training loop does underneath.
- [Claude] Convert about 1 frame per second from the GSR train clips to YOLO format. [You] Train, then compare with Day 3 on validation clips. Save checkpoints to Drive in case Colab disconnects.
- Done when: there's a before/after table and you've picked the detector to keep.

**Day 5: Tracking**
- Learn: Kalman filters, matching detections to tracks, ID switches.
- [You] Add ByteTrack, tune 2-3 settings, and count ID switches and track fragments against ground truth.
- Done when: one clip has stable IDs on video and measured ID switches.

**Day 6: Team assignment**
- Learn: colour spaces, feature extraction, clustering.
- [You] Take jersey crops, extract colour features, run K-means, then vote across each track. Handle goalkeepers and referees separately.
- Done when: team accuracy is measured against GSR labels. If colour fails, try the demo's SigLIP image features.

**Day 7: Pitch mapping, part 1**
- Learn: homographies, keypoints, RANSAC.
- [You] Compute a homography by hand from 4+ clicked points on one frame, then use the pretrained pitch-keypoint model. Project the bottom-centre of each box.
- Done when: projected players look right on several frames.

**Day 8: Pitch mapping, part 2**
- Learn: reprojection error and smoothing over time.
- [You] Measure position error in metres against GSR. Reject bad homographies, smooth across frames, and normalise attacking direction.
- Done when: median error is reported. Target: under 2 m on wide views.

**Day 9: Join the pipeline and catch up**
- [You + Claude] One command turns a clip into `tracks.parquet` (`frame, time, track_id, team, x, y, visible`). Run it on 5 clips. Use the remaining time for the weakest stage.
- **Checkpoint 1:** if the clips give usable positions and teams, go to Day 10. If not, choose one:
  - **Take Path C:** spend 1-2 more days on the weakest stage, usually pitch mapping. Set one measurable goal per extra day, such as "median error under 2 m".
  - **Move on now:** use GSR ground truth for that stage and return to it later if there's time.

## Phase 3: Formation model (Days 10-16)

**Day 10: Tracking data**
- Learn: tracking formats and how average positions reveal shape.
- [Claude] Loaders that convert both sources to the Day 9 format at 2 frames per second. [You] Normalise direction, plot average shapes for one match of each formation, and lock the test matches.
- Done when: all 27 matches are converted and you can see formations by eye.

**Day 11: Label about 150 windows**
- [Claude] A small labelling tool showing a team's average shape over about 60 s, with starting formations hidden so they don't bias you. Windows are split by whether the team has the ball.
- [You] Label about 60 windows from test matches and 90 from training matches, focusing on rare shapes. Relabel 15 at the end to check your consistency.
- Done when: `labels.csv` is committed with your self-agreement rate.

**Day 12: Template-matching baseline**
- Learn: the Hungarian algorithm (optimal assignment).
- [You] Write one template per formation, scale it to the team, match players to template spots, and pick the lowest cost. Compare with the published EFPI method in `unravelsports`.
- Done when: a baseline macro-F1 and confusion matrix exist, using training-match labels only.

**Day 13: Features and classifier**
- Learn: spatial features, grouped cross-validation, class imbalance.
- [You] Build features (width, depth, line gaps, sorted positions, template costs). Train Random Forest, then XGBoost, with cross-validation **grouped by match**. Add jittered synthetic 4-3-3 examples to training folds only.
- Done when: the classifier is compared with the template baseline and you've read the feature importances.

**Day 14: Handle missing players**
- Learn: domain shift, meaning the training data differs from real use.
- [You] Hide players that SkillCorner marks as not detected, and drop others at random, to imitate broadcast video. Retrain, then plot accuracy against number of visible players. Choose the "uncertain" threshold.
- Done when: you know how many visible players a reliable prediction needs.

**Day 15: Formations over time**
- Learn: smoothing versus delay.
- [You] Slide windows across a match, smooth the probabilities, and only report a change once it has lasted a minimum time. Try an HMM only if this fails.
- Done when: a full-match timeline for both teams is plotted, without flicker.

**Day 16: Final evaluation**
- [You] Run once on the locked test matches: accuracy, per-class F1, confusion matrix, false changes per match. Then run on 5-8 GSR clips you label by hand, using both ground-truth positions and your own pipeline's. The gap shows how much error comes from perception.
- **Checkpoint 2:** `docs/results.md` is written, including the small 4-3-3 sample as a stated limitation.

**Decision:** continue to Phase 4 (Path A), or spend Days 17-19 on the model (Path B). On Path B, tune on training matches only, rerun the locked test once at the end, and report both results.

**Presentation package: all in the README, due by Day 20 on every path.** It needs no frontend or slides.
- A short demo GIF with player boxes, 2D pitch and predicted formations
- One full-match timeline and the confusion matrix, as images
- How it works, the main results, and where it fails

## Phase 4: App (Days 17-20 on Path A, after Day 20 on Paths B and C)

**Day 17: API**
- Learn: API basics. [You + Claude] FastAPI serves saved results for matches and clips. Spare time: write a small PyTorch classifier with your own training loop and compare it with Day 13.

**Day 18: React basics**
- Learn: components, props, state, effects.
- [Claude] Vite + Tailwind scaffold. [You] Match/clip picker, video player, and a timeline that follows the current time.

**Day 19: Pitch view**
- [You] SVG pitch with moving players, Team A / Team B / Both toggle, current formation with confidence, and clickable change markers.
- Full matches show pitch and timeline only, because the tracking data has no video.

**Day 20: Finish and present**
- [You] Complete the README presentation package, add data credits, and practise a 2-minute explanation. Fix the top bugs. Run everything from a fresh clone.
- Uploading a new clip is a stretch goal, because processing is slow on the Mac.

## Extension: backend first (after Day 20, or sooner if ahead)

1. Database for matches, clips and predictions (SQLite, then Postgres)
2. Background jobs for uploaded clips
3. Cloud video storage
4. Deployment
5. User accounts

Allow roughly 5-7 more workdays. This starts after the frontend, so on Paths B and C it moves back too.

## If time runs short, cut in this order

1. Clip upload → 2. PyTorch comparison → 3. Frontend by Day 20 (switch to Path B or C) → 4. SigLIP team features → 5. Detector fine-tuning (keep pretrained)

Never cut: match-based splits, the labelled test set, the Day 16 evaluation, or the README presentation package.

---

## Setup today, after approval

1. Save this plan as `planning/20_day_plan.md`; keep the rough plan unchanged.
2. Create the starting structure: `src/formation/`, `scripts/`, `notebooks/`, `tests/`, `docs/devlog.md`, `README.md`, `pyproject.toml`, and a `.gitignore` covering datasets, videos, weights and secrets.
3. Install `uv` and a Python 3.12 environment. The current Python 3.13 also fails HTTPS downloads because it has no root certificates, so the new one gets tested for that.
4. Write `scripts/download_gsr_clips.py`, reusing the single-clip method already tested on the label files, and fetch 2 clips.
5. [You] Create the public GitHub repo and push. [Claude] Run `git init` and connect the folder to the repo. Commits use GitHub's no-reply address so your email isn't public.

**Your part before Day 1:** make sure you can open Colab with a GPU runtime and have about 5 GB free in Google Drive.

## Verification

- **Today:** the environment imports OpenCV and pandas, 2 clips open with 750 frames and labels (some clips are shorter), `git status` shows no data files, and the repo is visible on GitHub.
- **Each day:** the "Done when" item exists and is pushed.
- **Whole project:** from a fresh clone, one command processes a clip, one reproduces the Day 16 metrics, and the app shows both teams' timelines.
