# Training log

One row per run, on an RTX 5080.

- **s/iter:** printed in every iteration summary.
- **Peak VRAM:** watch `nvidia-smi` in the first minutes.
- **microduck_rl commit:** `git -C ~/microduck_rl rev-parse --short HEAD`.

| Date | Run name | microduck_rl commit | Envs | Iterations | s/iter | Peak VRAM | Wall clock | Best checkpoint | Result |
|---|---|---|---:|---:|---:|---:|---|---|---|
| | smoke | | 64 | 5 | | | | model_4.pt | |
| | walk1 | | 4096 | 6000 | | | | | |

## Checkpoint review

For each checkpoint you compare, note what you saw in the browser viewer with a commanded speed (Controls → Commands → Twist):

| Run | Checkpoint | 0.1 m/s from standstill | 0.3 m/s | Turning | Falls? | Penalties all ≤ 0? | error_vel_xy |
|---|---|---|---|---|---|---|---:|
| walk1 | model_3750.pt | | | | | | |
| walk1 | model_4500.pt | | | | | | |
| walk1 | model_5250.pt | | | | | | |
| walk1 | model_5999.pt | | | | | | |

## Notes
