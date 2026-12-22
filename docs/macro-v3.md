# Youmu Macro V3

`youmu-allchar-macro-v3` uses 100 self floats, 102 environment floats, 55 macros and delays of 0, 1, 2, 4, 8 or 14 active frames. The self vector starts with the existing 77 floats. The environment starts with the existing 91 floats, including the 20 opponent character indicators.

| Self indices (zero-based) | Value in order |
|---|---|
| 77 | Persistent 899 present |
| 78–81 | Myon minus opponent (x, y), then Myon minus Youmu (x, y) |
| 82–83 | Myon velocity (x, y) |
| 84–89 | Idle, 5C, 6C, 2C, 22 variant, spell sequence indicators |
| 90–91 | Object animation frame / 90, projected wall frames to idle / 90 |
| 92–93 | Owner busy byte and nonzero mailbox |
| 94 | Active ground 2C shots / 4 |
| 95–98 | Nearest such shot minus opponent (x, y), then its velocity (x, y) |
| 99 | Active frames since first cancelable contact in this action / 30 |

Distances use x / 1280 and y / 600. X coordinates and world velocities are oriented to Youmu's facing. Velocity uses units of 20 per frame. Missing objects contribute zeros. A ground 2C shot uses the 899/5 spawn parameter 8, active 801/0 collision state and Youmu's object manager. The cancel clock observes every engine frame, including frames skipped between decisions.

| Environment indices | Defender value |
|---|---|
| 91–92 | Nearest wall distance / 1280, distance ≤ 160 |
| 93–98 | Standing correct guard, crouching correct guard, air guard, standing wrong guard, crouching wrong guard, guard crush |
| 99 | In guard actions 150–166, remaining ticks in the character's current pose sequence plus hitstop, divided by 40 |
| 100–101 | Border Escape eligibility, spirit regeneration delay / 120 |

V3 stores its schema, widths and Myon gate setting in dataset and checkpoint metadata. The gate compares each compiled command's release pose with the persistent object's return tick. A write on the return tick is lost. The projection uses current freeze timers and neutral future inputs for state-dependent returns. Later hits or player inputs can change the outcome. The actor rechecks delayed commands at dispatch. A legal macro can have only nonzero delay buckets.

Use `node ml/export-macro-dataset.mjs --schema v3 --replays data/web-collect-rep/soku-top10-high/manifest.json`. The manifest directory and its `replays` directory also work. `--myon-gate false` disables the gate. Existing checkpoints default to their original hold cadence and ungated masks. The V3 executor yields a four-frame hold when a jump opens air attacks or a grounded attack reaches its recovery dispatch.

Use the complete Top-10 manifest with `--limit` for capped exports. The exporter reserves the lowest SHA-256 ranks of sets within each matchup (one quarter, rounded up), then excludes their union from training. BC assigns whole remaining sets to training or validation. Run `node analysis/pressure/eval-pressure-benchmark.mjs` for the two historical checkpoints, or pass model JSON paths for another scorecard. Each model starts with zero recurrent state at the same snapshots. The JSON contains the set, replay, frame, perspective, scripts, individual outcomes and denominators.
