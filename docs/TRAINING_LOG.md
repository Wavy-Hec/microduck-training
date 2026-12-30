# Training log

All runs are on my RTX 5080. `setup_microduck.sh` adds a row here when a run ends.

| Date | Run | Ducks | Iterations | Per iteration | Time | Speed error | Pollen's version | Notes |
|---|---|---:|---|---:|---:|---:|---|---|
| 2026-12-29 | walk1 | 4096 | 0 to 5999 | 1.22 s | 2.0 h | 0.45 m/s | 5cb94acc | Pollen's task |
| 2026-12-29 | slow1 | 4096 | 0 to 5999 | 1.17 s | 1.9 h | 0.42 m/s | 5cb94acc | with slow starts |
<!-- runs -->

The speed error is `error_vel_xy` at the last iteration, over all commands. It hardly shows the difference in slow starts, so there is a test for those below.

## How fast the card is

What `bash setup_microduck.sh speed` printed:

| Ducks | Per iteration | Steps per second | Memory | 6000 iterations |
|---:|---:|---:|---:|---:|
| 2048 | 0.76 s | 65,102 | 2.9 GB | 1 h 16 min |
| 4096 | 1.17 s | 84,237 | 4.8 GB | 1 h 57 min |
| 8192 | 2.49 s | 79,054 | 9.6 GB | 4 h 09 min |

## Slow starts

How many of 64 ducks start walking from a standstill, and in brackets how fast they are on average in the last 3 seconds, in m/s. From `bash setup_microduck.sh starts <policy>`, on 2026-12-29.

| Told to walk at | alpha_walking | velstand | walk1 | slow1 |
|---:|---:|---:|---:|---:|
| 0.05 m/s | 0 (0.00) | 0 (0.00) | 0 (0.00) | 0 (0.00) |
| 0.10 m/s | 0 (0.00) | 1 (0.00) | 2 (0.00) | 64 (0.13) |
| 0.15 m/s | 1 (0.00) | 4 (0.01) | 40 (0.07) | 64 (0.16) |
| 0.20 m/s | 18 (0.05) | 14 (0.06) | 52 (0.12) | 64 (0.18) |
| 0.25 m/s | 40 (0.12) | 31 (0.12) | 56 (0.15) | 64 (0.19) |
| 0.30 m/s | 30 (0.15) | 33 (0.15) | 46 (0.17) | 60 (0.21) |
| 0.40 m/s | 25 (0.19) | 30 (0.20) | 29 (0.20) | 43 (0.21) |

`alpha_walking` and `velstand` are Pollen's [published policies](https://huggingface.co/pollen-robotics/microduck-policies).

## The stick

| Date | Run | Ducks | Iterations | Time | Notes |
|---|---|---:|---|---:|---|
| 2026-12-30 | pick1 | 4096 | 0 to 3999 | 1.4 h | Pollen's task for the movement, `Mjlab-GroundPick-Flat-MicroDuck` |
| 2026-12-30 | grab1 | 4096 | 0 to 3999 | 1.4 h | with a real stick, starts with the policy of pick1 |

How many of 250 ducks still hold the stick at the end, from `grab/measure.py`: 250 with the stick in its usual place, 248 if it lies 5 mm off, 239 at 10 mm and 183 at 15 mm.
