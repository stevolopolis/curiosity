# CurioJEPA: Enabling JEPA to Explore by Itself

Most world models built on joint-embedding predictive architectures (JEPAs) learn from
trajectories that people or simple heuristics collected offline. Here a pretrained JEPA world
model collects its own training data, with no task and no reward. After a short warm-up of
scripted contact play, it plans actions that maximize a curiosity objective (prediction error,
ensemble disagreement or novelty), carries them out in a simulated block-pushing world, and keeps
training on what it observes. We compare these curiosity policies with a scripted contact
heuristic and with random actions, by how often the trained model reaches held-out goals when it
plans.

- [REPRODUCE.md](REPRODUCE.md): the commands behind each figure and table of the report.
- [EXPERIMENTS.md](EXPERIMENTS.md): every experiment, by the question it answers.
- [AGENTS.md](AGENTS.md): how the code is laid out, and how to contribute.

## Installation

```bash
git clone https://github.com/stevolopolis/curiosity.git
cd curiosity
conda env create -f environment.yaml
conda activate ts
```

## Released Checkpoints and Eval Data

Download AdaJEPA's released
[checkpoints and data](https://drive.google.com/drive/folders/11IVDIrVDU6W47txR_ku1RkhRUj9F4ybs?usp=sharing)
into `checkpoints/` and `data/` at the repo root. The online runs start from
`checkpoints/pushobj_shape_shift`, except the report's square_circle runs, which start from a
trained run ([REPRODUCE.md](REPRODUCE.md)). They need nothing from `data/`. The medium-maze data,
linked in [AdaJEPA's README](https://github.com/agentic-learning-ai-lab/adajepa), is separate.

## Get started with a contact policy baseline

Scripted contact play in the square's never-reset world, with AdaJEPA adapting on what it
collects: 2000 steps, a checkpoint every 200, each scored by MPC on the square's 150 eval goals.
From the repo root, on a GPU, with the
[released checkpoint](#released-checkpoints-and-eval-data) in place.

```bash
RUN=eval_outputs/online/contact-baseline/contact-square_seed0

# 1. the online phase (a rerun into an existing $RUN fails: remove it or change seed)
python online_train.py policy=contact environment=square updater=full \
  +experiment=exploration/adapting steps=2000 eval.every=200 wandb.group=contact-baseline \
  ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift

# 2. in a second shell, on a GPU: MPC success at steps 0, 200, ..., 2000 as each checkpoint lands
until [ -f $RUN/.hydra/config.yaml ]; do sleep 10; done
python online_eval.py run_dir=$RUN step=watch

# 3. the success table: per step, the mean log margin and against step 0 (paired sign test)
python online_eval.py run_dir=$RUN step=null

# 4. the stream as a video, a frame per env step (its trajectory)
python analysis/readout.py video contact.mp4 $RUN --chart contact
```

- Success lands in `$RUN/success/step<k>.npz` (per goal: success, log margin; the eval's rows)
  and as `success/*` in the run's wandb page (group `contact-baseline`), beside `train/*`.
- Each checkpoint plans 150 goals, so the watcher keeps scoring after training ends.
- `WANDB_MODE=disabled` runs without wandb.

## How a run goes

```bash
# the online phase: one run = environment x policy x seed, into
# eval_outputs/online/<wandb.group>/<policy>-<environment>_seed<seed>
python online_train.py ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift \
  environment=square policy=prederror +experiment=exploration/adapting steps=2000
# beside it: each checkpoint's MPC success, as it is saved
python online_eval.py run_dir=<run dir> step=watch
```

In pseudocode:

```python
# online_train.py
wm = load_model(ckpt)                             # plan.py
buffer = instantiate(cfg.buffer)                  # conf/online/buffer/ -> online/buffer.py
updater = instantiate(cfg.updater, wm=wm)         # conf/online/updater/ -> planning/adajepa.py
policy = instantiate(cfg.policy, wm=wm)           # conf/online/policy/ -> online/explorers/
validate(cfg.environment)                         # online/environment.py
targets = stream_targets(environment.goals)       # online/stream.py: its train pairs, shuffled
obs = env.prepare(seed, targets[0].start)         # never reset: the world starts once
write(heldout/step0.npz, heldout_losses())       # online/prediction_eval.py; stage means to wandb
save(checkpoints/model_step0.pth)                 # not with eval.every null
for step in 1..steps:
    if a new target starts: policy.set_task(render(target.goal))  # every chunks_per_target
    for _ in range(frameskip):                    # one chunk = 5 env steps
        obs, info = env.step(clip_to_arena(policy.act(env, obs)))
        for each object that escaped: put it back # an intervention
    buffer.clear() if the chunk had an intervention else buffer.add(chunk)
    policy.observe(*buffer.chunks())              # the policy's newest transition
    if step % update_every == 0:
        terms = updater.finetune(*buffer.batch()) # AdaJEPA: adapt the world model
        log(train/*, policy/*)                    # wandb: its forward's terms, the policy's losses
    if step % eval.every == 0 or step == steps:   # never with eval.every null
        write(heldout/step<step>.npz, heldout_losses())
        save(checkpoints/model_step<step>.pth)
    rows.append(the step's row)                   # states, actions, contacts, kicks, CEM's call
    every 500 steps: write(trajectory/steps<first>-<last>.npz, rows)  # online/trajectory.py
touch(done)

# online_eval.py step=watch, beside it
while not (done and every checkpoint scored):
    for each new checkpoints/model_step<k>.pth:
        success = frozen MPC on the eval goals    # online/success_eval.py -> plan.py
        write success/step<k>.npz; log it into the training's wandb run
```

Afterwards: [Analysis](#analysis).

## Configs

Hydra composes `online_train.py`'s config from `conf/online/train.yaml`, then the overlay, then
the command line:

```
conf/online/train.yaml               root: steps, update_every, chunks_per_target, reset,
│                                    eval.every, video, wandb, seed
├─ policy:   policy/<name>.yaml      policy=<name>; _target_ is the policy class
│   ├─ contact@contact               the warm-up policy, nested under policy.contact
│   └─ plan_cfg: conf/adajepa_plan_cem_pushobj.yaml   loaded by the policy: its CEM settings
├─ environment: environment/<name>.yaml   environment=<name>; the world, and beside it its
│                                    goals (<name>.goals.json) and held-out segments
│                                    (<name>.heldout.json)
├─ buffer:   buffer/adajepa.yaml     buffer=<name>; _target_: online.buffer.UpdateBuffer;
│                                    updater=full picks buffer/stream_replay_hanqi.yaml
├─ updater:  updater/full.yaml       updater=<adajepa|full>; online/updaters.py
└─ +experiment=exploration/<frozen|adapting>   @package _global_ overlay; adapting includes frozen
<ckpt_base_path>/hydra.yaml          the released model's own config (env, frameskip, encoder);
                                     read at runtime, copied into the run dir
```

`online_eval.py` reads `conf/online/eval.yaml` (its MPC: `plan_cfg` plus planner and objective
overrides, and CEM's seed), the run's saved `.hydra/config.yaml` (environment, steps, wandb), the
environment's goals file and the run's `hydra.yaml` (the model).

## Adding an environment

An environment is one yaml, `conf/online/environment/<name>.yaml`, with five parts; its goal and
held-out files sit beside it, in JSON. `AGENTS.md` has the file formats.

- `setup`: the world at step 0, e.g. `objects: [{shape: square}]` or `square_circle`'s
  `[{shape: square}, {shape: circle}]`. An object's `kick: {p, distance}` has the env move it
  distance px in a random direction over an env step, with probability p at each env step after
  one in which the agent touched it (`square_circle_kick`'s circle).
  `teleport: {marker: [x, y], to: [x, y]}` (px) draws a green 30 px square at `marker`: a block
  pushed onto it lands at `to`, and the agent moves by the same vector (`square_teleport`).
- `curriculum`: changes to the world at fractions of `steps`, each `{at, change, object, ...}`;
  a stage is the world between two; `[]` gives one stage. `grow` (with a `seed`) attaches an
  equilateral triangle to its object on a seeded edge, as in `square_growing`; `reshape` (with a
  `shape`) rebuilds its object as that shape, as `square_circle_triangle` turns its circle into a
  triangle.
- `collector`: the heuristic policy (`conf/online/policy/`) that collects its goal pairs and
  held-out segments; `recipe` (`warmup`, `pair_steps`) sets its play for `online/collect.py`.
- `goals`: per stage, (start, goal) state pairs, split train (the stream's targets) and eval
  (the success eval's goals), no episode in both.
- `heldout`: per stage, segments (a start state and env actions) for the held-out losses.

A state is the agent's xy, then x, y and angle per object, then the agent's velocity. Per stage,
`online/environment.py: validate` asks for a train pair per target (one every
chunks_per_target steps and at the stage's change), 150 eval pairs and 100 held-out segments,
every state inside the walls with the agent and the other objects at most 5 px into an object,
and no pair whose start already meets its goal.
`online_train.py` and `online_eval.py` run it first.

```bash
# the goal pairs and held-out segments: per stage, the collector's play by the yaml's recipe
# from seeded random rests, into <name>.goals.json and <name>.heldout.json
python -m online.collect <name> conf/online/environment/<name>
# every environment against the standard (CPU)
python -m pytest tests
```

## Analysis

`analysis/readout.py` reads the npz logs (`online/trajectory.py`'s loader) and needs no GPU. Its
docstring has each readout in full.

```bash
# the suite figure: a column per environment, a curve per policy, six rows
python analysis/readout.py figure <out> <policy>:<env>=<run dir> [...] \
  [released:<env>=<dir>] [oracle:<env>=<dir>] [pending:<env>=<note>]
# one run's or one eval's video: a frame per env step, --scale of the full size
python analysis/readout.py video <out.mp4> <run dir | success .npz>[=<title>] \
  [--cem] [--goal] [--chart contact|distance] [--steps <first>-<last>] [--window <loop steps>] \
  [--scale <x>] [--part <k>/<n>]
```

```python
# analysis/readout.py video
t = online.trajectory.load(arg)                   # a table, a row per model step
frames = run:  (L, j) for L in steps for j < frameskip      # row L's states[j]
         eval: (g, s) for g in goals for s <= max_iter * frameskip  # a fixed slot per goal,
                                                  # holding its last row's end after it
for each frame:
    env = the state placed in its row's stage's world  # no physics step; the fixed target hidden
    --cem: the row's CEM candidates' paths by score percentile; the plan's marks
           (a row CEM did not plan: the agent's executed path over the next 25 env steps)
    --goal: the goal's outlines; a green border from the reaching row's end to the episode's end;
            a green square at the header's top right in all of a successful goal's frames
    a red border for 25 env steps after a kick
    --chart contact: right of the env, as tall: per object, the share of touching env steps
            over the trailing --window, x from 0 to the run's configured steps, drawn up to
            the frame's state alone (parts rendered apart join into one video)
            distance: below the env: the agent's and objects' distance and angle to the goal,
            and the latent distance (goal_latent_dist) where the eval holds it; a cursor
write the frames as .mp4 (H.264, CRF 28)
```

## Acknowledgement

This repo is a fork of [AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa)
([paper](https://arxiv.org/abs/2606.32026)), which builds on
[temporal-straightening](https://github.com/agentic-learning-ai-lab/temporal-straightening) and
[DINO-WM](https://github.com/gaoyuezhou/dino_wm). We thank their authors for the code and the
released checkpoints.
