# Dynamic Soccer Tactical Formation Recognition

## Project objective

Build a computer-vision and machine-learning system that analyzes soccer
footage and identifies the tactical formations of **both teams over
time**.

The primary objective is **formation detection**. Game-phase
classification (such as build-up, organized attack, or defensive
transition) is a possible future extension, not a core requirement for
the initial project.

The system should use player locations, player identification/tracking,
and team affiliation to estimate each team's shape and produce a
time-based formation timeline.

------------------------------------------------------------------------

# Part I --- Initial Research and Exploration

*Keep this phase relatively short. The goal is to understand the
available data and establish a workable baseline before committing to
the full implementation.*

### 1. Explore SoccerNet Game State Reconstruction

-   Review the [SoccerNet Game State Reconstruction
    task](https://www.soccer-net.org/tasks/game-state-reconstruction).
-   Understand the available annotations, data format, and baseline
    pipeline.
-   Identify which outputs are useful for this project:
    -   Player detection and locations.
    -   Player identification and tracking across frames.
    -   Team affiliation.
    -   Pitch localization / mapping player positions to the pitch, if
        available.
-   **Out of scope for the initial project:** jersey-number recognition
    and identifying specific player roles.

### 2. Investigate formation recognition

-   Look at existing work on soccer formation detection and tactical
    shape analysis.
-   Determine which formations to support initially (for example, 4-3-3,
    4-4-2, 3-5-2, and 4-2-3-1).
-   Decide how formation labels will be obtained. Do not assume that the
    Game State Reconstruction data includes formation labels; manual
    annotation of selected match intervals may be necessary.
-   Define consistent labeling rules, including how to handle
    transitional or ambiguous shapes. Allow an unknown / uncertain label
    where a formation cannot be identified reliably.

### 3. Establish the technical approach

-   Choose the main tools and frameworks (for example, Python, OpenCV,
    PyTorch or TensorFlow, and a pretrained player detector).
-   Run an existing baseline on a small sample of footage.
-   Check whether the baseline provides sufficiently reliable player
    locations and tracking for the formation task.

**Deliverable:** A small working pipeline or baseline that extracts
player information from a short soccer clip, plus a clear understanding
of the data and labels needed for formation detection.

------------------------------------------------------------------------

# Part II --- Main Computer Vision and ML Development

*This is the highest-priority part of the project. Build and validate
the player-data pipeline first, then use its outputs to recognize
formations.*

## 1. Video processing and player detection

-   Load and process match footage using OpenCV.
-   Use a pretrained player detector (for example, a suitable YOLO model
    or a SoccerNet baseline) to locate players in each frame.
-   Extract bounding boxes and confidence scores.
-   Decide on an appropriate frame-sampling rate to balance temporal
    detail and computational cost.

## 2. Player tracking and team identification

-   Track players across frames so that each player has a persistent
    track ID.
-   Investigate an existing tracker such as ByteTrack or a tracker
    integrated with the chosen detection pipeline.
-   Assign players to Team A or Team B. A practical initial approach is
    to use jersey-color features and clustering, with manual checks
    where necessary.
-   Handle missed detections, ID switches, and uncertain team
    assignments.

The initial project does not need to identify individual players by name
or jersey number.

## 3. Pitch localization and coordinate transformation

-   Map detected player positions from image coordinates to a
    standardized 2D pitch.
-   Investigate pitch-line/keypoint detection and homography-based
    transformations.
-   Normalize attacking direction so that the two teams can be compared
    consistently.
-   Check the accuracy of transformed player positions; formation
    recognition will depend heavily on this step.

## 4. Formation feature engineering

Use the player positions and team assignments to represent each team's
tactical shape.

Potential features include:

-   Player coordinates in normalized pitch space.
-   Team width, depth, and overall spatial spread.
-   Horizontal and vertical spacing between players.
-   Groupings or lines of players based on their positions.
-   Relative positioning between defensive, midfield, and attacking
    lines, without requiring explicit player-role recognition.
-   Optional ball-relative positioning, if reliable ball tracking is
    available.

Start with interpretable spatial features and visualizations. Inspect
whether they distinguish common formations before building a more
complex model.

## 5. Formation classification --- primary ML objective

Train a model to classify the formation of **each team**.

Potential progression:

1.  Build a simple rule-based or nearest-pattern baseline.
2.  Try a conventional classifier such as Random Forest or XGBoost using
    engineered spatial features.
3.  Consider a neural-network approach if the dataset and results
    justify the added complexity.

The model should support both teams because the player-processing
pipeline already extracts information for all players. The frontend can
later let the user display Team A, Team B, or both.

### Temporal consistency

A team's formation should not jump unpredictably from frame to frame.
Use a short sequence of frames or a rolling time window to estimate
shape, then smooth predictions over time.

Possible approaches:

-   Majority voting across nearby predictions.
-   Moving averages or smoothing of class probabilities.
-   More advanced temporal models (such as an HMM, LSTM, or GRU) only if
    simpler methods are insufficient.

The output should be a timeline of formation predictions and detected
changes, rather than only isolated frame-level predictions.

## 6. Evaluation

Evaluate the pipeline and formation model separately.

**Player-processing evaluation** - Player detection quality. - Tracking
consistency and ID switches. - Team-affiliation accuracy. - Accuracy of
pitch-coordinate mapping.

**Formation-model evaluation** - Accuracy. - Per-class precision,
recall, and F1. - Confusion matrix. - Stability of predictions over
time. - Ability to identify genuine formation changes without excessive
false transitions.

Split data by match (rather than randomly splitting adjacent frames from
the same match) to reduce data leakage and test generalization to unseen
matches.

**Deliverable:** A working pipeline that processes footage and produces
a time-based formation timeline for both teams.

------------------------------------------------------------------------

# Part III --- Interactive Frontend

*This is lower priority than the CV/ML model. Build it after the core
model produces useful predictions.*

## 1. Basic application

-   Build a simple frontend, potentially with React and Tailwind.
-   Use a lightweight backend/API layer such as FastAPI to pass video or
    processed data between the frontend and model.
-   Start with local execution; cloud deployment and a database are not
    required.

## 2. Useful user-facing features

-   Upload or select a soccer video.
-   Display synchronized video playback and a formation timeline.
-   Let the user select Team A, Team B, or both.
-   Show the predicted formation at the selected timestamp.
-   Visualize player positions on a 2D pitch.
-   Mark timestamps where the predicted formation changes.

Keep the interface focused on making the model's output understandable.
Avoid spending too much time on frontend polish before the model works.

**Deliverable:** A simple interface for viewing both teams' formation
predictions over the course of a match.

------------------------------------------------------------------------

# Part IV --- Optional Extensions

Only consider these after the core formation-recognition system is
working.

-   **Game-phase classification:** classify phases such as build-up,
    organized attack, organized defense, and transitions. This is a
    separate, more context-dependent task and is not part of the initial
    project objective.
-   Compare formations and tactical shapes between the two teams.
-   Improve robustness across camera angles, matches, and video quality.
-   Add player-specific or role-oriented analysis.
-   Explore more advanced temporal models.
-   Optimize inference speed.
-   Add a database, user accounts, cloud video storage, or deployment.

------------------------------------------------------------------------

# Suggested Effort Allocation

These are rough planning estimates, not fixed requirements.

  -----------------------------------------------------------------------
  Component                                             Approximate share
  ------------------------------ ----------------------------------------
  Initial research and                                                15%
  exploration                    

  Player detection, tracking,                                         30%
  team identification, and pitch 
  mapping                        

  Formation features,                                                 35%
  classification, and evaluation 

  Interactive frontend                                                15%

  Optional infrastructure and                                          5%
  extensions                     
  -----------------------------------------------------------------------

## Priority summary

1.  **Understand and test the SoccerNet GSR pipeline.**
2.  **Build reliable player detection, tracking, team affiliation, and
    pitch-coordinate extraction.**
3.  **Develop and evaluate formation detection for both teams over
    time.**
4.  **Build a lightweight frontend to display the results.**
5.  Treat game-phase classification and backend/database infrastructure
    as optional extensions.

The central goal is a reliable, explainable formation-recognition
model---not a full-stack platform. The frontend should demonstrate the
model, while the bulk of the work and learning should go into the
computer-vision and ML pipeline.
