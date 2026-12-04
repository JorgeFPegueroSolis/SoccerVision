# Evaluation data

I annotated 4 broadcast clips by hand to check the final statistics of the pipeline.

- `ground_truth.csv`: one row per team and clip, with `passes_completed`, `passes_lost`, `possession_s`, `possession_pct`, `clip_s` (clip length) and `labeled_possession_s` (seconds in which I could label who had the ball).
- `possession_intervals.csv`: the time intervals in which each team had the ball.

The pipeline numbers come from `passes.csv` and `possession.json` produced by each run. Teams are matched by jersey color, not by team index. Possession seconds are compared on the time in which the pipeline knew who had the ball.

The clips are copyrighted broadcast video and are not included. The annotations are my own work.
