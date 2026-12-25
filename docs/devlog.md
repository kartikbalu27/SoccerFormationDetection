# Dev log

A few lines per workday: what I built, what I learned, what broke, what's next.

## Day 0: Planning and setup

- Wrote the [20-day plan](../planning/20_day_plan.md).
- Set up the repo, the Python environment and the clip download script.
- Next: Day 1, explore the SoccerNet GSR labels.

## Day 1: Understanding Data

- Explored SoccerNet dataset + used opencv/matplotlib to visualy explore data
- Found max/min players in a frame across 30 second clip --> both teams fully visible in only 23% of frames
- Ball coordinates are wrong because mapping onto 2D gets messed up when ball is in the air (not being used for this project so not an issue)
- X-axis moves left to right, Y-axis moves top to bottom
