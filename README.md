# Teaching a robot duck to start slowly, and to pick up a stick

![The start test twice, with five ducks on a start line. Above, after the normal training, the two slowest ducks stay where they are. Below, after mine, only the slowest one does](docs/race.webp)

*Above the normal training, below mine. Each duck is told to walk at the speed above it.*

[Microduck](https://github.com/pollen-robotics/microduck) is a 25 cm robot from Pollen Robotics and Hugging Face. It learns to walk in simulation, with thousands of copies practicing at once on a graphics card.

It has trouble starting slowly. Standing still and told to walk at less than about 0.2 m/s, Pollen's September policies mostly just stood there ([issue #59](https://github.com/pollen-robotics/microduck_rl/issues/59)). In this repo I train the duck on my own PC, measure that problem, and try to fix it.

**Result:** told to walk at 0.10 m/s, 64 of 64 ducks now start. With the normal training it was 2 of 64.

And because it has a beak, it also learns to [pick up a stick](#picking-up-a-stick).

## Why a slow start is hard to learn

The duck gets a reward for moving at the speed it is told. That reward forgives an error of about 0.3 m/s, so a slow command is hardly worth moving for:

| Told to walk at | Share of the speed reward for standing still |
|---:|---:|
| 0.05 m/s | 98% |
| 0.10 m/s | 90% |
| 0.15 m/s | 80% |
| 0.20 m/s | 67% |
| 0.30 m/s | 41% |
| 0.40 m/s | 20% |

It also gets little practice: only about 4% of its commands are slow starts from a standstill.

## What I changed

[`slow_start/task.py`](slow_start/task.py) is Pollen's walking task with two additions. Everything else stays the same.

1. **A reward for slow commands.** It pays for the share of the asked speed the duck reaches: nothing for standing still, all of it for the asked speed.
2. **More practice.** Half of the ducks that were standing still are told to walk slowly next. That makes slow starts about 12% of all commands.

Each one can be switched off, to see which of the two matters.

## How I measure it

[`slow_start/measure.py`](slow_start/measure.py) puts 64 ducks on the start line for each of seven speeds. They stand still for 2 seconds, are told to walk, and get 6 seconds. A duck has started if it does at least half of the asked speed in the last 3 seconds without falling. The ducks differ in weight, friction and sensor noise, as in training, but nobody pushes them.

It also makes a film of the race, with the middle duck of each group.

## Results

How many of 64 ducks start walking from a standstill:

| Told to walk at | Pollen's `alpha_walking` | Pollen's `velstand` | Normal training | With slow starts |
|---:|---:|---:|---:|---:|
| 0.05 m/s | 0 | 0 | 0 | 0 |
| 0.10 m/s | 0 | 1 | 2 | **64** |
| 0.15 m/s | 1 | 4 | 40 | **64** |
| 0.20 m/s | 18 | 14 | 52 | **64** |
| 0.25 m/s | 40 | 31 | 56 | **64** |
| 0.30 m/s | 30 | 33 | 46 | **60** |
| 0.40 m/s | 25 | 30 | 29 | **43** |

None of the ducks fell. The last two columns are the fair comparison: both trainings ran on my PC with the same settings, 6,000 rounds with 4,096 ducks, about two hours each. They differ only in the two changes above. Pollen's own two policies were trained earlier, on other versions of the task.

![One duck from close up. It stands, walks slowly, faster, turns, and stops](docs/walk.webp)

What doesn't work yet:

- **At 0.05 m/s nobody starts.** Every duck just stands there.
- **It doesn't keep to its speed.** Told 0.10 m/s it does 0.13, and told 0.40 it only does 0.21. The normal training and Pollen's policies are just as slow at 0.40.
- **I trained each version once.** A second training would show how much of this is luck. I also haven't tested yet which of the two changes matters more.

## Picking up a stick

![The duck opens its beak, bends down to a stick on the floor, closes the beak around it and stands up with it](docs/grab.webp)

The beak has its own motor, but Pollen's policies don't grab anything with it. They do have a training for the movement: bend down until the beak is just above the floor, and stand up again. [`grab/task.py`](grab/task.py) puts a real stick in front of the feet, 2 cm thick and 6 cm long. It weighs 5 to 20 g. The duck learned in two steps, about 1 hour 25 minutes each:

1. **Only the movement,** with Pollen's own task.
2. **The movement with the stick.** The beak opens on the way down and closes at the bottom. The duck earns points for having the beak at the stick, and then for how high the stick is.

After that, 1,000 ducks got one try each. In 750 of the tries, the stick lay a bit off its usual place:

| Stick off by | Still holds it at the end | Dropped it | Never lifted it | Fell over |
|---:|---:|---:|---:|---:|
| 0 mm | **250 of 250** | 0 | 0 | 0 |
| 5 mm | 248 | 1 | 0 | 1 |
| 10 mm | 239 | 0 | 11 | 0 |
| 15 mm | 183 | 3 | 64 | 0 |

What doesn't work yet:

- **It doesn't see the stick.** It always bends down to the same place, so the stick has to lie there. That is why 15 mm are already hard. In training it was at most 7 mm off.
- **The stick is easier than a real one.** Something this small spins so fast in the simulation that the physics breaks down. So it is as hard to turn as a longer stick.
- **The beak's soft pads are plain boxes here,** with a 2 mm lip at the tip. Without the lip, the stick slides out.
- **I trained it once,** so part of this can be luck.

## Run it

You need Ubuntu 22.04 and an NVIDIA card. The [guide](docs/GUIDE.md) explains every step, starting with the driver.

```bash
git clone https://github.com/Wavy-Hec/microduck-training.git ~/microduck-training
cd ~/microduck-training

bash setup_microduck.sh check      # looks at the system and changes nothing
bash setup_microduck.sh install    # downloads Pollen's code and about 4 GB of packages
bash setup_microduck.sh smoke      # trains for a minute, to see that the card works
bash setup_microduck.sh speed      # finds the number of ducks that trains fastest
```

Then two runs that differ only in the task, one after the other. Each one trains in the background and adds itself to the log when it is done.

```bash
bash setup_microduck.sh train walk          # Pollen's task
bash setup_microduck.sh train slow-start    # mine, once the first is done
```

And the start test for each. `runs` lists the folder names, and paths start in `~/microduck_rl`.

```bash
bash setup_microduck.sh runs
bash setup_microduck.sh starts logs/rsl_rl/velocity/<run>/model_5999.pt --film race.mp4
```

The stick needs two trainings, one after the other. The second one starts with the policy of the first:

```bash
cd ~/microduck_rl
uv run train Mjlab-GroundPick-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 4000 --agent.run-name pick
START_FROM=$PWD/logs/rsl_rl/ground_pick/<run>/model_3999.pt uv run python ~/microduck-training/grab/train.py \
    Mjlab-Grab-Flat-MicroDuck --env.scene.num-envs 4096 --agent.max_iterations 4000 --agent.run-name grab
uv run python ~/microduck-training/grab/measure.py logs/rsl_rl/grab/<run>/model_3999.pt --film grab.webp
```

## What is where

| File | What it does |
|---|---|
| [`setup_microduck.sh`](setup_microduck.sh) | Every step from an empty PC to a trained policy |
| [`slow_start/task.py`](slow_start/task.py) | The changed task |
| [`slow_start/measure.py`](slow_start/measure.py) | The start test |
| [`slow_start/race.py`](slow_start/race.py) | Draws the ducks on the start line |
| [`slow_start/film.py`](slow_start/film.py) | The films on this page |
| [`grab/task.py`](grab/task.py) | The stick, the beak's pads and the rewards for lifting |
| [`grab/measure.py`](grab/measure.py) | How many ducks still hold the stick at the end |
| [`grab/movie.py`](grab/movie.py) | The film of one duck with its stick |
| [`grab/test_beak.py`](grab/test_beak.py), [`grab/test_task.py`](grab/test_task.py) | Can the beak hold the stick at all, and are the rewards right? |
| [`tools/speed_test.py`](tools/speed_test.py) | Time and memory for different numbers of ducks |
| [`tools/log_run.py`](tools/log_run.py) | Adds a finished run to the log |
| [`docs/GUIDE.md`](docs/GUIDE.md) | What each step does and what to do when it fails |

The simulation, the walking task and the robot come from Pollen's [microduck_rl](https://github.com/pollen-robotics/microduck_rl), which `install` downloads separately. The robot in the films is their 3D model, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and so are the films.
