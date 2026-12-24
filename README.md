# Teaching a robot duck to start slowly

![Seven Microducks on a start line, each told to walk at a different speed, from 0.05 to 0.40 m/s](docs/start-line.png)

[Microduck](https://github.com/pollen-robotics/microduck) is a 25 cm robot from Pollen Robotics and Hugging Face. It learns to walk in simulation, with thousands of copies practicing at once on a graphics card.

It has trouble starting slowly. Standing still and told to walk at less than about 0.2 m/s, Pollen's September policies mostly just stood there ([issue #59](https://github.com/pollen-robotics/microduck_rl/issues/59)). In this repo I train the duck on my own PC, measure that problem, and try to fix it.

**Status:** the training, the start test, the film and the log have been run from start to end with a few ducks on a CPU. The full training runs on my RTX 5080 come next, and their results go in the [training log](docs/TRAINING_LOG.md).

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

## What is where

| File | What it does |
|---|---|
| [`setup_microduck.sh`](setup_microduck.sh) | Every step from an empty PC to a trained policy |
| [`slow_start/task.py`](slow_start/task.py) | The changed task |
| [`slow_start/measure.py`](slow_start/measure.py) | The start test |
| [`slow_start/race.py`](slow_start/race.py) | The film of the start test |
| [`tools/speed_test.py`](tools/speed_test.py) | Time and memory for different numbers of ducks |
| [`tools/log_run.py`](tools/log_run.py) | Adds a finished run to the log |
| [`docs/GUIDE.md`](docs/GUIDE.md) | What each step does and what to do when it fails |

The simulation, the walking task and the robot come from Pollen's [microduck_rl](https://github.com/pollen-robotics/microduck_rl), which `install` downloads separately. The robot in the picture is their 3D model, licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), and so is the picture.
