# Curiosity: online exploration with AdaJEPA

Which exploration policy teaches a JEPA world model best (issue #12)? The pretrained model
explores a never-reset world with a curiosity policy, adapts on what it collects, and is scored
by MPC on held-out goals. The AdaJEPA README follows below.

## Get started with a contact policy baseline

Scripted contact play in the square's never-reset world, with AdaJEPA adapting on what it
collects: 2000 steps, a checkpoint every 200, each scored by MPC on the square's 150 eval goals.
From the repo root, on a GPU; `<release>` is the AdaJEPA release (`checkpoints/`; see
[Released Checkpoints and Eval Data](#released-checkpoints-and-eval-data)).

```bash
RUN=eval_outputs/online/contact-baseline/contact-square_seed0

# 1. the online phase (a rerun into an existing $RUN fails: remove it or change seed)
python online_train.py policy=contact environment=square updater=full \
  +experiment=exploration/adapting steps=2000 eval.every=200 wandb.group=contact-baseline \
  ckpt_base_path=<release>/checkpoints/pushobj_shape_shift

# 2. in a second shell, on a GPU: MPC success at steps 0, 200, ..., 2000 as each checkpoint lands
until [ -f $RUN/.hydra/config.yaml ]; do sleep 10; done
python online_eval.py run_dir=$RUN step=watch

# 3. the success table: per step, the mean log margin and against step 0 (paired sign test)
python online_eval.py run_dir=$RUN step=null

# 4. the stream as a video, a frame per env step (its trajectory), and the behaviour table
python analysis/behaviour_video.py contact.mp4 $RUN --chart contact
python analysis/behaviour.py --table $RUN=contact
```

- Success lands in `$RUN/success/step<k>.json` (per goal: success, final state, log margin) and
  as `success/*` in the run's wandb page (group `contact-baseline`), beside
  `explore/contact_steps` and `train/*`.
- Each checkpoint plans 150 goals, so the watcher keeps scoring after training ends.
- `WANDB_MODE=disabled` runs without wandb.

## How a run goes

```bash
# the online phase: one run = environment x policy x seed, into
# eval_outputs/online/<wandb.group>/<policy>-<environment>_seed<seed>
python online_train.py ckpt_base_path=<release>/checkpoints/pushobj_shape_shift \
  environment=square policy=disagree +experiment=exploration/adapting steps=2000
# beside it: each checkpoint's MPC success, as it is saved
python online_eval.py run_dir=<run dir> step=watch
```

In pseudocode:

```python
# online_train.py
wm = load_model(ckpt)                             # plan.py
buffer = instantiate(cfg.buffer)                  # conf/online/buffer/ -> online/buffer.py
updater = instantiate(cfg.updater, wm=wm)         # conf/online/updater/ -> planning/adajepa.py
policy = instantiate(cfg.policy, wm=wm)           # conf/online/policy/ -> online/curiosity.py, ...
validate(cfg.environment)                         # online/environment.py
targets = stream_targets(environment.goals)       # online/stream.py: its train pairs, shuffled
obs = env.prepare(seed, targets[0].start)         # never reset: the world starts once
log(heldout_losses())                             # online/evals.py
save(checkpoints/model_step0.pth)                 # not with eval.every null
for step in 1..steps:
    if a new target starts: policy.set_task(render(target.goal))  # every chunks_per_target
    for _ in range(frameskip):                    # one chunk = 5 env steps
        obs, info = env.step(clip_to_arena(policy.act(env, obs)))
        record(info["n_contacts"], info["agent_contacts"], info["block_contacts"], info["kicks"])
        for each object that escaped: put it back # an intervention
    buffer.clear() if the chunk had an intervention else buffer.add(chunk)
    policy.observe(*buffer.chunks())              # the policy's newest transition
    if step % update_every == 0:
        updater.finetune(*buffer.batch())         # AdaJEPA: adapt the world model
    log(train/*, explore/contact_steps)           # updates.jsonl + wandb
    if step % eval.every == 0 or step == steps:   # never with eval.every null
        log(heldout_losses())
        save(checkpoints/model_step<step>.pth)
    if the target ends: append its stream.jsonl row   # actions, states, contacts, kicks, ...
touch(done)

# online_eval.py step=watch, beside it
while not (done and every checkpoint scored):
    for each new checkpoints/model_step<k>.pth:
        success = frozen MPC on the eval goals    # online/success.py -> plan.py
        write success/step<k>.json; log it into the training's wandb run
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
├─ updater:  updater/full.yaml       updater=<adajepa|full_layers|full>; online/updaters.py
└─ +experiment=exploration/<frozen|adapting>   @package _global_ overlay; adapting includes frozen
<ckpt_base_path>/hydra.yaml          the released model's own config (env, frameskip, encoder);
                                     read at runtime, copied into the run dir
```

`online_eval.py` reads `conf/online/eval.yaml` (its MPC: `plan_cfg` plus planner overrides, and
CEM's seed), the run's saved `.hydra/config.yaml` (environment, steps, wandb), the environment's
goals file and the run's `hydra.yaml` (the model).

## Adding an environment

An environment is one yaml, `conf/online/environment/<name>.yaml`, with five parts; its goal and
held-out files sit beside it, in JSON. `AGENTS.md` has the file formats.

- `setup`: the world at step 0, e.g. `objects: [{shape: square}]` or `square_circle`'s
  `[{shape: square}, {shape: circle}]`. An object's `kick: {p, distance}` has the env move it
  distance px in a random direction over an env step, with probability p at each env step after
  one in which the agent touched it (`square_circle_kick`'s circle).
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

Both scripts take run dirs and need no GPU.

```bash
# behaviour.py: numbers from each run's stream.jsonl (+ updates.jsonl for the loss plots)
python analysis/behaviour.py [--window <tasks>] <run dir> [...]       # a JSON summary per run
python analysis/behaviour.py --table <run dir>[=<title>] [...]        # a markdown table
python analysis/behaviour.py --parts <run dir>[=<title>] [...]        # contacts per part, stage
python analysis/behaviour.py --plot <out.png> --col=<title> <run dir>=<title> [...]
python analysis/behaviour.py --plot-loss | --plot-disagreement | --plot-novelty \
  | --plot-empowerment <out.png> --col=<title> ...           # a column of updates.jsonl
# env: STEPS=<k> reads each run's first k steps; WINDOW=<k> sets the plots' window (50)

# behaviour_video.py: a video from trajectories (online/trajectory.py), a column per argument
python analysis/behaviour_video.py <out.mp4|.gif> <run dir>[=<title>] [...] [--cem] [--goal] \
  [--chart contact] [--steps <first>-<last>] [--window <loop steps>]     # runs, in sync
python analysis/behaviour_video.py <out.mp4|.gif> <run dir>/success/step<k>.trajectory.npz \
  [...] [--cem] [--goal] [--chart distance]                # evals, their goals back to back
# --part <k>/<n>: the k-th of n frame ranges alone, to render in parallel and join
```

```python
# analysis/behaviour.py
for run in runs:
    rows = <run>/stream.jsonl                     # a row per target; STEPS=<k>: the first k steps
    per env step, from the states (agent xy | per block: xy, angle | agent v) and actions:
        block_moves = for any block, |Δ xy| > 0.5 px or |Δ angle| > 0.01 rad
        at_wall, in_corner = a block (or the agent) within 60 px of one wall, of two
        |a|, distance to the nearest block, PD target on the arena's edge
        agent_contacts[i] > 0, block_contacts > 0 # the agent touches block i; two blocks touch
    interventions = len(row["interventions"]) summed
    kicks = per block, len(row["kicks"]) summed
    arena coverage = per block, the share of a 10 x 10 grid's cells its centre enters
    print(summary over the stream)                # default
    print(a row per window of n tasks)            # --window n
--table: a row per run: mean |a|, mean |a| on steps 101-200, block-moves fraction,
         wall pushes, the step from which the agent stays parked at a corner, contact steps
         per block and between blocks, kicks of contact steps per block, each block's arena
         coverage
--plot, --plot-loss, --plot-disagreement, --plot-novelty, --plot-empowerment: curves over
         WINDOW-step windows, from stream.jsonl (|a|, block motion) or updates.jsonl (one-step
         loss, policy/disagreement, policy/novelty, policy/empowerment)

# analysis/behaviour_video.py
cols = [online.trajectory.load(arg) for arg in args]  # a table, a row per model step
frames = runs:  (L, j) for L in steps for j < frameskip   # row L's states[j]
         evals: (g, s) for g in goals for s <= R * frameskip  # a column that stopped holds its end
for each frame, for each column:
    env = the state placed in its row's stage's world  # no physics step; the fixed target hidden
    --cem: the row's CEM candidates by score percentile: end dots, paths; the plan's marks
           (a row CEM did not plan: the agent's executed path over the next 25 env steps)
    --goal: the goal's outlines; a green border from the reaching row's end to the episode's end
    a red border for 25 env steps after a kick
    --chart contact: per object, the share of touching env steps over the trailing --window
            distance: the agent's and objects' distance and angle to the goal; a cursor
write the frames as .mp4 (H.264, CRF 28) or .gif
```

# AdaJEPA: An Adaptive Latent World Model

**Abstract:** Latent world models enable planning from high-dimensional observations by predicting future states in a compact latent space. However, these models are typically kept frozen at test time: when their predictions become inaccurate, planning can fail, especially under test-time distribution shift. To address this, we propose AdaJEPA, an adaptive latent world model that performs test-time adaptation within the closed loop of model predictive control (MPC). After training, AdaJEPA plans and executes the first action chunk, uses the observed next-state transition as a self-supervised adaptation signal, and replans with the updated model. This closed-loop update continuously recalibrates the world model without additional expert demonstrations. Across a range of goal-reaching tasks, AdaJEPA substantially improves planning success with as few as one gradient step per MPC replanning step.

<p align="center">
  &#151; <a href="https://agenticlearning.ai/adajepa/"><b>View Paper Website</b></a> &#151;
  <a href="https://arxiv.org/abs/2606.32026"><b>View Paper</b></a> &#151;
</p>

![main_loop](assets/main_loop.png)


## Getting Started

1. [Installation](#installation)
2. [AdaJEPA](#adajepa)
3. [Released Checkpoints and Eval Data](#released-checkpoints-and-eval-data)
4. [Evaluation](#evaluation)

## Installation

```bash
git clone https://github.com/agentic-learning-ai-lab/adajepa.git
cd adajepa
conda env create -f environment.yaml
conda activate ts
```

The environment is identical to [temporal-straightening](https://github.com/agentic-learning-ai-lab/temporal-straightening)'s; see its README for details. MuJoCo is only needed for the maze environments — PushT/PushObj evaluation works without it.

## AdaJEPA

This repository contains the AdaJEPA code on top of [temporal-straightening](https://github.com/agentic-learning-ai-lab/temporal-straightening) (itself built on [DINO-WM](https://github.com/gaoyuezhou/dino_wm)). The major changes are summarized below.

| Component | What it does |
|---|---|
| `planning/adajepa.py` | `AdaJEPATrainer`: adapts the predictor (and optionally the encoder) using latent prediction loss |
| `planning/adajepa_mpc.py` | `AdaJEPAMPCPlanner`: per-episode MPC with adaptation plugged into the replan loop |
| `planning/image_corruption.py` | Eval-time visual shifts: blur / salt-and-pepper / dark applied to observations in code, plus env-rendered color shifts via `env_kwargs_override` |
| `env/pointmaze/maze_model.py` | Eval-time dynamics shifts: `density_scale` / `damping_scale` kwargs rebuild the maze MJCF with scaled body density (mass) and joint damping, injected via `env_kwargs_override` |
| `datasets/diverse_maze_goals.py` | Eval-time layout shifts: BFS distance-controlled (start, goal) sampling on held-out maze layouts, each eval episode built with its own maze |


## Released Checkpoints and Eval Data

Download the released [checkpoints and data](https://drive.google.com/drive/folders/11IVDIrVDU6W47txR_ku1RkhRUj9F4ybs?usp=sharing) (medium-maze data is hosted [separately](https://drive.google.com/drive/folders/1qbPO9MK7LwX2GBQq-fP_xXoy82wYlkde?usp=sharing)) and put them in `checkpoints/` and `data/` at the repo root. All released checkpoints include a decoder for visualization (see [Visualization](#visualization)). To train these world models yourself, use the training code in [temporal-straightening](https://github.com/agentic-learning-ai-lab/temporal-straightening).

## Evaluation

The default adaptation setting (used in the paper): one gradient step per MPC iteration on the predictor's last transformer layer and the encoder's head, with learning rates `adapt.lr=5e-4` / `adapt.encoder_lr=1e-5` and a `recent5` replay buffer of executed segments. Each evaluation sample adapts independently from the pretrained weights. All knobs live under the `planner.adapt` block of the config: `adapt.{lr,steps,optimizer,finetune_every,replay_buffer,finetune_encoder,encoder_lr,last_layer_only,encoder_last_layer_only}`. These defaults are a good starting point, but you may want to tune them to your setting (e.g. a larger test-time shift may need a larger lr and/or more steps).

For the frozen baseline, use `planner._target_=planning.mpc.MPCPlanner '~planner.adapt'`, which skips adaptation and plans all samples in one batch (setting `planner.adapt.lr=0 planner.adapt.steps=0` is equivalent but slower).

Run from the repo root:

```bash
REPO=$(pwd)

# shape shift: pick one of val_{T,L,Z,+,I,small_tee,square}
python plan.py --config-name adajepa_plan_gd_pushobj.yaml \
    ckpt_base_path=$REPO/checkpoints/pushobj_shape_shift \
    eval_data_path=$REPO/data/pushobj_eval/val_I/plan_targets.pkl \
    +wandb_logging=false

# visual shift: corruption conditions on val_T
python plan.py --config-name adajepa_plan_gd_pushobj.yaml \
    ckpt_base_path=$REPO/checkpoints/pusht_visual_shift \
    eval_data_path=$REPO/data/pushobj_eval/val_T/plan_targets.pkl \
    ood_corruption=blur +wandb_logging=false    # blur | snp1 | dark (+ood_level=0.9)

# visual shift: color conditions on val_T
python plan.py --config-name adajepa_plan_gd_pushobj.yaml \
    ckpt_base_path=$REPO/checkpoints/pusht_visual_shift \
    eval_data_path=$REPO/data/pushobj_eval/val_T/plan_targets.pkl \
    '++env_kwargs_override.agent_color=Red' +wandb_logging=false
# red block: ++env_kwargs_override.color=Red ; red anchor: ++env_kwargs_override.goal_color=Red

# dynamics shift: default and modified dynamics on medium maze
python plan.py --config-name adajepa_plan_gd_maze.yaml \
    ckpt_base_path=$REPO/checkpoints/mediummaze_dynamics_shift \
    eval_data_path=$REPO/data/point_maze_medium +wandb_logging=false
# low density:  ++env_kwargs_override.density_scale=0.2
# high damping: ++env_kwargs_override.damping_scale=20

# layout shift: BFS distance-controlled goals on held-out maze layouts
python plan.py --config-name adajepa_plan_gd_diversemaze.yaml \
    ckpt_base_path=$REPO/checkpoints/diversemaze_layout_shift \
    eval_data_path=$REPO/data/diverse_maze +wandb_logging=false
```

CEM planning uses `--config-name adajepa_plan_cem_<env>.yaml` with the same arguments.

The multi-layout maze setting follows [PLDM](https://arxiv.org/abs/2502.14819): the world model is trained on a set of maze layouts and evaluated on held-out ones. To generate the full dataset, follow the [PLDM codebase](https://github.com/vladisai/PLDM) (`pldm_envs/diverse_maze`).

### Visualization

We additionally train a decoder for interpretability: the *Simulator* row shows real environment frames, the *Decoder* row shows the decoded imagination, and the *Goal* column shows the target (tags are red for AdaJEPA runs, blue for frozen). Enable it with `decode_for_viz=true`. The provided `pusht_visual_shift` ckpt was trained without a decoder, so it ships a probe decoder trained post-hoc on frozen in-distribution PushT latents.

The shape and maze checkpoints ship the VQVAE decoder that was co-trained with the world model. The decoder reconstructs observations toward the structure it saw during training: e.g. the unseen I shape is rendered as training-like shapes in the Decoder row below.

<p align="center">
  <img src="assets/shape_shift_adajepa.gif" width="49%" />
  <img src="assets/shape_shift_frozen.gif" width="49%" />
</p>
<p align="center">
  <i>Planning with an unseen I shape: AdaJEPA (left, red) reaches the goal; the frozen one (right, blue) does not.</i>
</p>

## Online Phase

This fork adds an online phase, `online_train.py`: AdaJEPA adapts on a stream of targets in
Push-T and is never reset, while a data-collection policy picks its actions. See `AGENTS.md` for
the layout, the commands and the contribution process.

```bash
python online_train.py policy=goal environment=square reset=per_task \
    ckpt_base_path=$REPO/checkpoints/pushobj_shape_shift
```

## Acknowledgement

This repository builds on [temporal-straightening](https://github.com/agentic-learning-ai-lab/temporal-straightening) and [DINO-WM](https://github.com/gaoyuezhou/dino_wm). We are grateful to the authors for sharing open-source implementations.

## Citation

If you find this repo useful, please cite:

```
@article{wang2026adajepa,
  title={AdaJEPA: An Adaptive Latent World Model},
  author={Wang, Ying and Bounou, Oumayma and LeCun, Yann and Ren, Mengye},
  journal={arXiv preprint arXiv:2606.32026},
  year={2026}
}

@article{wang2026temporal_straightening,
  title={Temporal Straightening for Latent Planning},
  author={Wang, Ying and Bounou, Oumayma and Zhou, Gaoyue and Balestriero, Randall and Rudner, Tim GJ and LeCun, Yann and Ren, Mengye},
  journal={ICML},
  year={2026}
}
```
