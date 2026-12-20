# F1 simulator

## 0. In short

The drivers for my F1 Racer v3 environment, rebuilt from scratch: TQC agents that learn to race entirely on the GPU, first alone and then in fields of up to 22 cars with every race rule. Trained on an A100, the Middle driver finished 85% of its 50-lap races alone, against 53% for the version before.

## 1. The problem

![A replay of a race on eval track 1 in which all 22 cars are driven by the Middle driver after 5.5 million steps of stage B, following car 5 through the first corners.](docs/images/race-replay.jpg)

Version 2 of this simulator trained TD3 drivers on the F1TENTH gym, on the CPU, at about 3,500 car-steps a second, and its Middle driver finished 53% of its races alone and 36% in a season, with 28% of its cars out on lap 1. The F1 Racer v3 environment (f1env) runs whole 22-car races on the GPU in JAX, with tyres, weather, pit stops and race control, so the drivers had to be rebuilt to learn there too, without sending every step back to the CPU. The question was whether one driver could learn to race cleanly in traffic with every rule switched on, not only to lap alone.

This repository is the F1 simulator in my four F1 projects, and its main branch is now version 3, the drivers for the F1 Racer v3 environment, started at the end of October 2026. Version 2 is on the `v2` branch, which Race the AI still uses; the F1TENTH racing sim came before both.

## 2. What I built

A training repository for the drivers of F1 Racer v3: one TQC brain, four driving styles, and a staged plan from one car alone to full race weekends.

- TQC (Truncated Quantile Critics) in plain JAX, checked first on the pendulum swing-up
- A training loop that stays on the GPU: f1env's races, the driver, a float16 replay memory and the gradient steps run together in one jitted loop
- Four profiles, Middle, Aggressive, Smooth and Defensive, which differ in how careful their critics are, how far ahead they look and their reward weights
- Rewards with every term logged: progress at the reference pace, overtakes and qualifying, and costs for crashes, warnings, tyre wear and close calls
- Stages A to D, each judged by eval weekends against a frozen copy of where it started, and `f1sim-season`, a 24-race season that checks the results against v2
- `f1sim-watch` to watch any driver live or as an HTML replay, and SLURM scripts for an A100 cluster

## 3. How it works

![How the v3 drivers train: inside one jitted loop on the GPU, f1env's races feed the TQC actor, every step goes into a replay memory, and four critics learn from it; training then runs in stages A to D, each keeping its best driver by eval weekends against a frozen copy of where it started.](docs/images/how-it-trains.svg)

Each call to the training loop runs 1,000 steps inside one jitted `lax.scan`. f1env moves every race forward, the actor chooses steering, throttle, brake, DRS and ERS for every learning car 10 times a second, each step goes into a replay memory on the GPU, and the critics and the actor take their gradient steps, so nothing returns to the CPU until the log line. On the A100, stage A runs 256 one-car races at once and stages B to D run 16 races of 22 cars, on tracks from f1env's generator that rotate every 100,000 steps so the driver can't learn one circuit by heart.

TQC keeps four critics, each guessing 25 points of how much reward is still to come, and the target drops the highest `d` × 4 of those 100 guesses, so a bigger `d` makes a more careful driver. That is the main dial between the profiles, together with how far ahead each looks (5 to 8.3 seconds in stage A, 5 seconds more from stage B) and its reward weights. The actor and every critic have four layers of 1,024 units with LayerNorm, and the 50 lidar beams go through a small 1D convolution.

Training follows a fixed plan. In stage A Middle drives alone from scratch, with a crash cost a tenth of the full one so it doesn't learn to crawl; in B it races fields of 6 to 22 cars with every rule and pit stops, against frozen copies of its own best; in C it also obeys random team orders; and in D Aggressive, Smooth and Defensive branch off Middle. Each stage's eval is a qualifying session and a race on 5 eval tracks against a frozen copy of the driver the stage started from, and a new best has to be safer first, then go further, faster and score more.

## 4. Results

These come from the Middle driver's stage A and stage B runs on an A100 in December 2026. Stages C and D haven't run yet, so there are no results for the other three profiles or for the season comparison with v2.

| What was measured | Result | Compared with |
|---|---|---|
| TQC check on the pendulum swing-up | −131 per episode | −1,200 for random moves |
| Environment speed on a laptop RTX 3050 Ti | up to about 95,000 car-steps a second | v2 on the F1TENTH gym: about 3,500 |
| Stage A, Middle alone: races finished (20 races of 50 laps on the eval tracks) | 85% | v2's Middle alone: 53% |
| Stage A, Middle alone: crashes per lap | 0.30% (3 incidents in about 4,900 km) | v2's Middle alone: 1.39% |
| Stage B eval weekends: crashes and black flags per 100 km, best driver after 5.5 million steps | 3.4 | 168 for the frozen stage A driver in the same races |
| Stage B: share of its cars out on lap 1 | 61% | 92 to 98% for the frozen stage A driver in the logged evals; v2's season: 28% |
| Stage B: time for a clean lap | 1.73 times the frozen stage A driver's | the frozen stage A driver |

![Stage B evals over the first 2.5 million steps: the learning Middle driver's crashes and black flags per 100 km fell from about 156 to between 2 and 18 in the last six evals, while the frozen stage A driver's stayed mostly between 100 and 220, and the share of its cars out on lap 1 fell from 95% to between 47% and 76%.](docs/images/stage-b-evals.png)

Stage A gave a driver that laps alone far more reliably than v2's, on tracks it had never seen. Stage B made it about 50 times safer in traffic than where it started, but mostly by slowing down: its clean laps took 1.73 times as long as the frozen driver's, and in the evals on record its cars finished at most 7% of the races. The newest commit, from 15 December 2026, pays Middle for pace and position in stage B to bring the speed back.

## 5. What I learned and what's next

Keeping the whole loop on the GPU made the environment about 27 times faster than v2's, but it turned every detail into a training decision: tracks rotate on the GPU without recompiling, the replay stores its inputs in float16, and 7-step returns are worked out when a batch is sampled. Stage B showed that an eval which asks for safety first can be passed by simply driving slowly, so the reward now pays for pace and position too. Next are stage B with those rewards, stages C and D for team orders and the three other profiles, and the 24-race season against v2; after that, Race the AI moves to these drivers.

## Run it yourself

Needs Python 3.11+, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU to train (the tests and watching run on the CPU). f1env is pinned to a commit in `pyproject.toml` and is a private repository, so installing it takes a GitHub SSH key with access to it. Version 2, TD3 on the F1TENTH gym, is on the `v2` branch with its own instructions.

### Install

```bash
uv venv
uv pip install -e ".[cuda,dev,live]"     # leave out cuda for CPU only; live: f1sim-watch's window
```

Working on f1env at the same time? Install your local copy over the pinned one: `uv pip install -e ../f1env`.

### Quick start

```bash
f1sim-check-tqc                                   # TQC on the pendulum swing-up: a few minutes, should pass
f1env-tracks --out tracks --train 500 --eval 10 --width 22 --no-wide   # the track pool: every track 22 m wide (once)
f1sim-train --tracks tracks                       # A: Middle alone, from scratch -> runs/middle/stage-a/best.npz
f1sim-train-b --stage b --tracks tracks           # B: Middle in a field, every rule, pit stops (from A's best)
f1sim-train-b --stage c --tracks tracks           # C: Middle obeying random team orders (from B's best)
f1sim-train-b --stage d --tracks tracks           # D: Smooth, Aggressive, Defensive, each from Middle's C best
f1sim-train-b --stage b --tracks tracks --resume  # after a stop: carry on from this stage's latest.npz
f1sim-eval --checkpoint runs/middle/stage-a/best.npz --tracks tracks --laps 50
f1sim-season --tracks tracks                      # Phase 2's evaluation and the comparison with v2
python -m f1sim.drivers.plot runs --out runs/curves.png
                                                  # the newest stage's curves (several run directories: overlaid)
```

Without a pool, `--generate N` makes N training tracks on the spot (and the eval tracks from their seeds), for small runs: `f1sim-train --generate 4 --eval-tracks 2 --steps 20000`.

`pytest -q` runs the tests (about 3 minutes); `pytest -m slow` adds the pendulum check.

### On a cluster

On a SLURM cluster with one GPU: `bash scripts/cluster_setup.sh` once (clone, install, CPU tests; on the login node), then three commands: `sbatch scripts/cluster_check.slurm` (the checker: each stage's speed on that GPU and how many 24-hour jobs it needs, saved to runs/benchmark-*), `bash scripts/cluster_tracks.sh` (the track pool on the CPU, no job) and `sbatch scripts/cluster_train.slurm a` (then b, c, d: one job per stage, until its time limit or its steps; start it again with `--export=ALL,CONTINUE=1` to carry on from its latest.npz, or `FROM=<checkpoint>` to start from one).

### Watching a driver

```bash
f1sim-watch --tracks tracks                          # Middle's current best, alone, on eval track 0, live
f1sim-watch --tracks tracks --cars 22 --track 3      # the same driver in all 22 cars
f1sim-watch --tracks tracks --save                   # also save the race as runs/watch/<profile>-<track>.html
f1sim-watch --tracks tracks --no-window              # no window (on the cluster): only the HTML replay
f1sim-watch --profile smooth --tracks tracks         # any profile; or --checkpoint <file>
f1sim-watch --tracks tracks --profiles middle,aggressive,defensive --save   # 22 cars, car k drives profile k mod 3,
                                                     # each car labelled with its profile (tower, log, followed car)
```

A window shows the race as it runs, in real time: f1env's track drawing with the cars on it, following one car, and a side panel with that car's place, lap, speed, tyres, ERS and DRS, and the timing tower. Keys: space pauses, f switches between following a car and the whole track, n / p pick the next / previous car, + / - zoom, up / down change the speed (`--speed` to start at another). `--save` also records the race and writes f1env's HTML replay page when the window is closed (play, scrub, zoom, follow any car, the race log); `--no-window` only writes that. `--laps` and `--seconds` shorten the race.

The window needs the `live` extra (matplotlib and PyQt6). It uses Qt's generic theme: Qt's GTK 3 theme loads the system's GTK 3, which aborts on GNOME 50. It runs on the CPU by default (`--device gpu` to change), where one race is quick (about 1 ms a step alone, 4 ms with 22 cars), so it doesn't queue behind a training run on the GPU.

The default driver is the profile's newest best checkpoint along the plan (stage D's, else C's, B's, A's, else stage A's latest). It uses the mean action, the default car and the training principal; add `--respawn` to let crashed cars rejoin.

### The brain: TQC

SAC's stochastic actor and automatic entropy tuning, with **4 critics × 25 quantiles = 100 atoms**. The critics' target pools all 100 atoms of the target critics, sorts them and drops the top **d × 4**: more dropped makes the critic more pessimistic, so the driver avoids risk (`src/f1sim/tqc.py`). Settings are in `configs/drivers.toml`.

| Part | Setting |
|---|---|
| Inputs | f1env's driver inputs: the 50-beam lidar (edge and barrier, each on a log scale) through a 1D conv (32 and 64 filters), the other inputs through an MLP (128), joined; one encoder shared by the critics |
| Actor | 4 × 1024 with LayerNorm, a tanh-squashed Gaussian over 5 actions; the mean action in evals |
| Critics | 4 × 1024 with LayerNorm each, the 4 batched with `vmap`, the action joined after the encoder |
| Training | Adam (3e-4 in stage A; 5e-5 for the critics and 3e-5 for the actor from stage B), batch 512 on the laptop and 4,096 on the cluster, Polyak 0.005, 7-step returns, gradients clipped at 10, bfloat16 dense layers |
| Decisions | 10 a second: each holds its inputs for two 20 Hz physics steps |
| Actions | steer; throttle and brake, each on above 0; DRS and ERS asked for above 0 |

Older checkpoints with fewer inputs or one layer fewer still load (`checkpoint.load(..., cfg)`): new inputs start at zero weight and missing layers are added as identity layers, so they drive exactly as before.

### The four profiles

`configs/profiles/*.toml`; the shared settings and the machine presets are in `configs/drivers.toml`.

| Profile | d (atoms dropped of 100) | Target entropy | gamma per 0.1 s decision (horizon) | Starts from |
|---|---|---|---|---|
| Middle | 2 (8) | −2.0 | 0.988 (8.3 s) | scratch |
| Aggressive | 1 (4) | −1.5 | 0.980 (5 s) | Middle's stage C best |
| Smooth | 3 (12) | −2.5 | 0.988 (8.3 s) | Middle's stage C best |
| Defensive | 2 (8) | −2.0 | 0.984 (6.3 s) | Middle's stage C best |

From stage B every profile looks 5 s further ahead and its target entropy is 3 lower, reached over the first 500,000 steps.

### The training environment

`src/f1sim/drivers/env.py`: f1env races, batched as races × cars and jit-compiled, with everything a step needs on the GPU (the env step, the replay and the gradient steps run together in one `lax.scan`, `src/f1sim/loop.py`).

- **Track rotation** (`Rotation` in `tracks.py`): the GPU holds two sets of tracks (20 per set on the laptop, 100 on the cluster) and new races draw from the newer set. Every 100,000 steps the older set is swapped for the next block of the shuffled pool, so a run works through every track before any comes back; each race gets at least a full interval to finish, and only races still on the swapped set restart (their last step is marked as cut in the replay). The track data is padded to fixed sizes, so a swap doesn't recompile the training step.
- Each race: a random track of the active set, 5 laps up to the full 305 km (half of them long enough to need a pit stop), a random grid slot, a standing start, f1env's weather (rain in 20% of races).
- Stages B to D: each session draws its field, 6, 12, 18 or 22 cars, and half the races start with the cars spread around the lap at 0.6 to 0.9 times the reference pace instead of a standing start on the grid. 20% of sessions are short qualifying sessions.
- Every car gets random upgrade levels each race (each category 0 to 10, per car).
- Sensor noise in training (`[env] sensor_noise`, 0.05): every step each sensed distance and speed is off by up to 5%, so a driver can't count on exact readings; "nobody there" stays exact and the evals see everything exact.
- **The training principal** (`principal.py`) boxes each stint at a tyre life drawn from 8 to 12%, for the next-harder compound; wets a lap before rain, slicks a lap before the track is dry enough; pace normal, no team orders, ERS "deploy".
- A crash ends the episode and the car is out for the rest of its race (`[env] respawn = false`). A race that's over, or past 2.5 times its lap-simulation time, restarts at once on a new track, inside the compiled step; the cars still going are cut there (bootstrapped). In stages B to D only the learning cars keep a race going: once they're all out it restarts, rather than waiting for the frozen cars.
- The replay stores each step once per car (inputs in float16) with whether the driver was in control and how the step ended; n-step returns and the next inputs are found when sampling (`src/f1sim/replay.py`).

Only Middle learns until stage D, then the personalities branch off it.

- **A** (`train.py`, `f1sim-train`): Middle alone, one car per race on the pool's 22 m tracks, from scratch, with a crash cost of −250 and no time cost, until the eval (50 laps alone on each eval track) stops improving for 3 evals once cars finish races.
- **B** (`stage_b.py --stage b`): Middle in fields of 6 to 22 cars with every rule (overtaking, contact, the safety car, flags, pit stops, rain), against a pool of 8 frozen snapshots of its own earlier bests, from its A best.
- **C** (`--stage c`, `[stage_c]`): B's races plus a random principal giving Middle team orders every 30 to 90 s (pace push or save, hold position, let the team-mate past, defend, ERS deploy or save; "no order" half the time), paid by the order reward terms; from its B best.
- **D** (`--stage d`, `[stage_d]`): C's races with Smooth, Aggressive and Defensive learning, each from Middle's C best.

Stages B to D start from a checkpoint, so each fills part of its replay and trains the critics alone first (`[warm_start]`). Their eval is a weekend on each of 5 eval tracks, twice: a one-lap qualifying then the race (in C and D with orders for every car) against a reference field, the stage's starting driver, frozen, so a best means better than where the stage started. Each profile has its own order of checks for a new best (`[stage_b.best_order]`); Middle's is incidents, then incidents against the best so far, distance, pace and points. Details: `stage_b.py`'s docstring and the comments in `configs/drivers.toml`.

### Evaluation

`f1sim-season` (`src/f1sim/drivers/season.py`) runs Phase 2's tests on the 10 fixed eval tracks with the default car (no upgrades) and each profile's newest best checkpoint (stage D, else C, B, A; Middle's for a personality with none yet), driving the actors' mean actions:

| Test | What's measured | v2 to beat |
|---|---|---|
| Alone, 50 laps per profile | distance completed, reward per step (the profile's weights), finish rate, crashes per lap, lap time against the lap simulation, laps per stint, km per tyre set | finished 53%, crashes 1.39% per lap |
| A 24-race season: f1env's eval calendar and round keys, full weekends (Q1, Q2, Q3 decide the grid, 305 km races, points), 5 to 6 cars per profile, no respawn | points per race, finish rate, out on lap 1, crashes per lap, titles | Middle 36% finished, 28% out on lap 1 |
| Style, from the season's races | overtakes per race, attacks held (a spell with a rival within 1 s behind that ends without losing the place), km per tyre set at the profile's race speed, time in wheelspin or lock-up | |

It checks Phase 2's done criteria (every profile beats v2 Middle alone; fewer cars out on lap 1 than 28%; Aggressive makes the most overtakes, Defensive holds the most attacks, Smooth's tyres last longest at a race speed within 2% of the median, Middle scores the most points or within 5% of the best) and writes `runs/results/phase2-<date>.md` and `.json`. f1env's `F1Env` runs the weekends (sessions, knockouts, the grid, points, standings); this code drives every session in jitted chunks. A full season is about 4 million steps, mostly the 305 km races; `--seasons 4` runs four in parallel at almost no extra cost. `--rounds`, `--race-km` and `--alone-laps` give a quicker look.

### Rewards

`src/f1sim/drivers/rewards.py`. Each term is measured in its own unit and weighted by its base value (`[rewards]` in `configs/drivers.toml`) times the profile's multiplier for style terms; the sum is multiplied by `scale` (0.1), so the critics see a crash as −250. Every term is logged separately (`runs/<profile>/<stage>/log.jsonl`).

| Term | Base | Middle | Aggressive | Smooth | Defensive |
|---|---|---|---|---|---|
| Progress, on the track, against the reference pace (the lap simulation's speed there, or the speed limit if lower) | +1 per step at reference pace | | | | |
| Crash (ends the episode and the car's race); every car in a contact crash pays it in full, whoever was to blame | −2500 | | −2000 | | −3000 |
| Black flag (the 4th warning; ends the car's race) | −2500 | | | | |
| Warning: the 1st, 2nd and 3rd cost 25%, 50% and 75% of a black flag | −625 / −1250 / −1875 | | | | |
| Time, per step racing in a race, so finishing sooner pays | 0 | −0.35 | −0.4 | | −0.3 |
| Sector: each third of a lap driven on the track this race (once each) | +10 | | | | |
| Closer than 0.5 s behind the car ahead with the safety car called or out | −5 per s | | | | |
| Blue flag shown (being lapped, or owing a place gained under the safety car) | −10 per s | | | | |
| Bump (under 20 km/h) | −2 | | | | |
| Pit lane entered on a call | +5 | | | | |
| Dead tyre | −2 per s | | | | |
| Finish | +50 | | | | |
| Off the track (the car's centre); its progress doesn't count either | −2 per s | | | | |
| Standing still (under 1 m/s on the track, not queuing behind a moving car) | −20 per s | | | | |
| Overtake (held 2 s) | +20 | 1× | 2× | 0.5× | 0.5× |
| Place lost | −25 | 1× | 0.6× | 1× | 1.8× |
| Holding under attack | +1 per s | 1× | 0.5× | 0.5× | 2× |
| Inside line, under attack | +2 per s | 0 | 0 | 0 | 1× |
| Tyre wear beyond the compound's rated wear | −10 per % of life | 0.3× | 0.3× | 6× | 0.3× |
| Smoothness: input changes / wheelspin, lock-ups and sliding past the tyres' peak | −0.05 / −0.5 per unit | 1× (slip −0.17) | 0.5× (slip −0.17) | 1.5× | 1× (slip −0.17) |
| Qualifying place: 21 points for P1 down to 0 for P22 | +1 per point | | | | |
| Qualifying: in the top 16 / in the top 10 | +3 / +5 | | | | |
| Qualifying: a new personal best lap | +3 | | | | |
| Car close call: seconds at its level, 1 − time to contact / 0.4 s, from every other car's gap and closing speed | −20 per s | 1× | 0.5× | 1.5× | 2× |
| Barrier close call: the same to the nearest barrier | −20 per s | 1× | 1× | 1.5× | 1.5× |

Since 15 December 2026 Middle has its own values for racing in stage B: +20 per mini-sector of about 200 m at the lap simulation's pace (0 at three times its time), +8 per second in P1 down to 0 in last place, +170 per overtake and −100 per place lost. Stage B had driven at 2.3 to 2.9 times the lap simulation's time, where the time cost breaks even, so driving paid next to nothing. Smooth has no time cost and is paid for tyre life saved against the rated wear (+60 per %).

The qualifying terms are paid as the standing changes, not at the flag: a car gets a place's points when its lap puts it there and gives them back when another car's lap pushes it down while it's out on track, so over a session it collects what its final place is worth.

A contact crash costs every car in it the full amount, whoever was to blame. A red flag on laps 1 to 3 restarts the race from the grid (f1env), so starts get practised more.

Choices made while building:

- **No farming by swapping places:** an overtake pays only for a place better than the best one already paid this episode, so two cars can't gain by passing each other back and forth.
- **No corner cutting:** f1env has no track limits (run-off only has less grip) and progress is measured along the centreline, so Middle learned to cut the inside of esses across the run-off. Progress made with the car's centre off the track doesn't count, and each second off costs 2 more; evals and the season report show the share of time off.
- **The pit term has only its "+" side:** f1env's autopilot takes every car with a committed call into the pit lane, so a driver can't miss a called stop (other than by crashing first).

### Speed

A step costs about the same whatever it carries, so the presets fill each step with many races; the gradient steps are the rest of the cost.

| | Steps/s | Per second |
|---|---|---|
| The environment alone on the laptop RTX 3050 Ti, 8 to 256 one-car races | about 370 | up to about 95,000 car-steps (v2: about 3,500) |
| The season eval on the laptop, 22 cars, four drivers | about 450 | the same for 4 parallel seasons; a full season about 2.5 hours |
| Stage B on the A100, 16 races × 22 cars, 16 of each race's cars learning, each step sampled 16 times | about 54 | about 19,000 car-steps |

The trainers let JAX use 92% of the GPU (`XLA_PYTHON_CLIENT_MEM_FRACTION`; JAX stops at 75% by default): about 3.4 GB of the laptop's 4. Keep the peak in use well under that: with two sets of 32 tracks stage A peaked at 3.43 GB and ran out after an hour. `nvidia-smi` shows JAX's whole pool, not what's in use; JAX's own `jax.devices()[0].memory_stats()["peak_bytes_in_use"]` does. Set the fraction lower for a card shared with a display.

### What's where

| Path | What |
|---|---|
| `src/f1sim/nets.py` | the networks in plain JAX (input branches, actor, critic ensemble) |
| `src/f1sim/tqc.py` | TQC: truncation, quantile Huber loss, actor and temperature updates |
| `src/f1sim/replay.py` | the GPU replay buffer and n-step sampling |
| `src/f1sim/loop.py` | collect-and-learn, jit-compiled over many steps |
| `src/f1sim/revive.py` | remakes hidden units that no longer fire, at a run's start |
| `src/f1sim/pendulum.py` | the pendulum check (`f1sim-check-tqc`) |
| `src/f1sim/checkpoint.py` | checkpoints as .npz plus a JSON record |
| `src/f1sim/drivers/` | the training environment, principal, rewards, configs, tracks, stage A (`train.py`) and stages B to D (`stage_b.py`) training, evals, the season and the viewer |
| `configs/` | shared settings, machine presets, the four profiles |
| `scripts/` | the cluster jobs and setup, and a speed benchmark |
| `tests/` | unit tests for each part |
| `docs/images/` | the pictures in this README |

## Built with

Python, JAX, Optax, NumPy, f1env (the F1 Racer v3 environment), matplotlib and PyQt6 for the live window, SLURM, uv, pytest
