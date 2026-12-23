# Soccer Formation Detection

Detects both teams' formations over time from soccer footage, using computer vision to find player positions and machine learning to classify team shape.

**Status:** planning complete, development starting. See the [20-day plan](planning/20_day_plan.md) and the [dev log](docs/devlog.md).

## How it will work

1. Detect and track players in broadcast clips
2. Assign each player to a team
3. Map players from the image onto a 2D pitch
4. Classify each team's formation: 4-4-2, 4-2-3-1, 4-3-3, back three, or uncertain
5. Smooth predictions into a formation timeline

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/download_gsr_clips.py --split valid --clips SNGS-043 SNGS-044
```

Each clip is about 180 MB. Everything in `data/` stays out of git.

## Data

- [SoccerNet Game State Reconstruction](https://www.soccer-net.org/tasks/game-state-reconstruction): annotated broadcast clips
- [SkillCorner Open Data](https://github.com/SkillCorner/opendata): broadcast tracking data
- [Bundesliga open data (DFL/Sportec)](https://huggingface.co/datasets/pysport/idsse-data): tracking and event data
