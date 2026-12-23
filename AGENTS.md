# AGENTS.md

The guide for anyone working in this repo, people and coding agents alike. Codex reads this file;
Claude reads it through `CLAUDE.md`. `README.md` is the run-it guide.

The process below is shared. To change it, open a `docs/` PR against this file; it is reviewed
and merged like any other change.

## What this is

- A fork of AdaJEPA (Wang, Bounou, LeCun, Ren, arXiv 2606.32026): a JEPA world model that adapts
  at test time inside MPC. The released checkpoints pair a trained small ResNet encoder with a
  ViT predictor. Built on temporal-straightening and DINO-WM.
- Here: how an agent should collect its own data while its world model keeps learning online.
- Remotes: `origin` = github.com/stevolopolis/curiosity (trunk `main`); `upstream` =
  github.com/agentic-learning-ai-lab/adajepa (public). Push nothing to `upstream`.

## Layout

- `plan.py`: planning evals (Hydra; `conf/adajepa_plan_{cem,gd}_{pushobj,maze,diversemaze}.yaml`).
- `train.py`: world-model training (`conf/train.yaml`).
- `online_train.py`: the online phase. AdaJEPA adapts on a stream of targets and is never reset
  (Hydra; `conf/online/train.yaml`). An environment, `conf/online/environment/<name>.yaml`, is
  the world, its goals and its held-out segments ([Adding an
  environment](#adding-an-environment)); its train goals are the stream's targets, one every
  `chunks_per_target` steps. A policy, `conf/online/policy/<name>.yaml`, picks each env action.
  The run lasts `steps` loop steps, a chunk of one model step each. The buffer
  (`conf/online/buffer/`) takes every chunk; every `update_every` steps the updater
  (`conf/online/updater/`; `online/updaters.py`) runs once on its batch. A new buffer keeps
  `chunks()`: policies' `observe` reads it. Per update it logs to wandb the loss terms of the
  forward its optimizers step on (`train/*`) and its policy's own training losses (`policy/*`).
  At step 0, every `eval.every` steps and at the last (the `eval` block), it writes the loss terms
  on each stage's held-out segments, a row per segment model step, to `heldout/step<k>.npz`, logs
  their per-stage means (`heldout/stage<s>/*`) and saves a checkpoint in the released format;
  `eval.every: null` keeps step 0's held-out terms alone. It writes its trajectory, a row per loop
  step, to `trajectory/steps<first>-<last>.npz`: about 0.5 GB per 10k steps of a CEM policy with
  CEM's candidates (`record_trajectory`, on by default), about 55 MB for contact, 47 MB of it
  each state's latents (`z_visual`, `z_proprio`, float16, every policy). The last
  `probe.rows` (100) of every `probe.every` (1,000) loop steps are probe rows (`mapped`): there
  alone a CEM policy logs its score map, and an exploration CEM also the true score map, its
  score map's plans run in copies of the env over the job's CPUs (`online/env_copies.py`; give
  the job ~16), and its candidates extended to 20 model steps, about 25 MB more per 1,000
  steps. A run dir holds
  these npz files, `success/` (`online_eval.py`), `checkpoints/`, its yaml files (`cem.yaml`:
  the exploration CEM's settings), `online_train.log`, `done` and `wandb/`;
  `online/trajectory.py`'s docstring is the format.
  `reset` picks how the world runs:
  `never` (the default) runs one world, each target starting where the last ended; there the
  loop clips each action into the arena and puts back a block pushed out through a wall.
  `per_task` restarts the env at each target's start state and empties the buffer.
  An experiment's settings are `conf/online/experiment/<experiment>/<name>.yaml`, run as
  `+experiment=<experiment>/<name>`, e.g. `+experiment=exploration/frozen policy=prederror
  environment=square`.
- `online_eval.py`: frozen-MPC success of one checkpoint step of an online run on its
  environment's eval goals for the stage current at the step, to
  `<run_dir>/success/step<k>.npz` and into the training's wandb run, while it trains or after;
  one job per step, or with `step=watch` one job that scores each checkpoint as it is saved
  until the run is done (Hydra; `conf/online/eval.yaml`). The file keeps every goal's success
  and log margin, and the eval's rows, a row per replan, each state's latent distance to the
  goal as the planner scores it (`goal_latent_dist`) and the latents of each state and of the
  goal (`z_*`, float16, 10-16 MB a file); CEM's candidates only with
  `record_trajectory=true`. `step=backfill` adds `goal_latent_dist` to the run's eval files
  written without it, from a replay of their rows with their checkpoints. `variant=<name>` scores settings other than the defaults (`seed`,
  `plan_cfg`, `planner`, `objective`, `goal_set`, `record_trajectory`) into
  `success/<name>/step<k>.npz`, beside those settings (`config.yaml`); other settings under the
  same name are refused, and an `objective` that an older `config.yaml` lacks reads as the
  default.
  `goal_set` picks the eval pairs: `contact` (the default), the environment's `goals` file's;
  `oracle_short`, its `oracle_short_goals` file's, under `variant=oracle-short-goals`;
  `oracle_long`, its `oracle_long_goals` file's, under `variant=oracle-long-goals`.
  A run saved before a goal set (its saved environment lacks the set's key) is scored on the
  file the checkout's yaml of its environment names; that key alone is read from the checkout,
  the world stays the run's. A launch
  scores a checkpoint on the contact and the short oracle goals with two calls: `step=<k>`,
  then `step=<k> goal_set=oracle_short variant=oracle-short-goals`. With `step=null` it prints
  the run's table:
  successes and the mean margin per step, with a paired sign test against step 0.
- `online/`: their plug-ins and helpers.
  - `explorers/`: the data-collection policies, a module each. Every explorer plays `warmup`
    (100) steps of contact first and learns from them as from its own rollouts.
    - `base.py`: `_ChunkPolicy`, the policies' base, and the arena's action side. In a
      never-reset world, `clip_to_arena` clips each action, and `arena_projection` makes CEM
      plan only the actions the env executes. `max_action` (px; null, the default, is off) caps
      each env action a planning policy samples or plans (`cap_projection`, before the arena
      clip); the eval stays uncapped.
    - `goal.py`: `GoalPolicy`, CEM toward the target's goal frame. `random.py`:
      `RandomPolicy`. `contact.py`: `ContactPolicy`, scripted contact play: pick an object, go
      behind it, push it, repeat.
    - `curiosity.py`: exploration policies, CEM on a learned intrinsic score, after the
      contact-play warm-up (`warmup`). `PredErrorPolicy` regresses the log one-step error on the
      visual dims. `EnsembleDisagreePolicy` (Plan2Explore) scores the variance, on the visual
      dims, of randomly initialized copies of the predictor's architecture, which train after
      each update on its batch, with its loss and optimizer: `disagree` at Plan2Explore's lr,
      6e-4, `disagree_wm_lr` at the predictor's.
      `online_train.py` passes each chunk to a policy's `observe`, and each update's batch to its
      `update`, and logs what they return (the members' loss; prederror's head loss, and the log
      error of the transition recorded at the chunk's start beside the head's estimate of it
      before training on it). Their CEM, novelty's and empowerment's (`_ScoreCEM` and its
      subclasses) replay each rollout from a CUDA graph on a GPU, captured once per input shape
      (`_rollout`). Each is the plan config's sub_planner with the keys `policy.cem` overrides
      (`_score_cem`), e.g. `+policy.cem.horizon=100` (env steps, a multiple of frameskip)
      `+policy.cem.var_scale=4`; the eval's CEM keeps the plan config's. `_ScorePolicy`, their
      base and novelty's, scores real paths as its CEM scores imagined ones (`_real`): the true
      score map's and the executed first step's.
      `policy.execute_steps=k` executes each plan's first k model steps, then replans (after a
      jump or a put-back, at once): 1, the default, replans every chunk; the horizon in model
      steps (`horizon / frameskip`), the most, executes the whole plan. Novelty's memory and
      prederror's head still update at every chunk start.
    - `empowerment.py`: `EmpowermentPolicy`, CEM maximizing the model's empowerment summed over
      the rollout: per step, the Gaussian-channel capacity from the action to the predicted next
      token, by water-filling on its exact Jacobian, under the warm-up's one-step error as
      noise; after contact play. `observe` returns the empowerment of the newest real
      transition.
    - `novelty.py`: CEM maximizing episodic novelty, each predicted token's visual distance to
      the stream's chunk-start frames, re-encoded under the current encoder each chunk.
      `NoveltyPolicy` (`novelty_kth`): the distance to the k-th nearest of them all (Proto-RL's
      form). `NoveltyURLBPolicy` (`novelty`): APT's bonus as URLB implements it, log(1 + the mean
      distance to the k nearest of a batch of `knn_batch` frames drawn each chunk.
    - `ngu.py`: NGU's bonus, novelty's times min(max(alpha, 1), 5), alpha = 1 + (err -
      mean) / std over the run's real transitions: `NoveltyPredErrorPolicy`
      (`novelty_prederror`; err: prederror's raw error) and `NoveltyDisagreePolicy`
      (`novelty_disagree`; err: the ensemble's variance).
  - `env_copies.py`: `EnvCopies`, worker processes that run plans in copies of the stream's
    env from where it stands and render their frames, for the true score map.
  - `buffer.py`: the update buffer, AdaJEPA's merged recent-N chunks (`buffer.replay_buffer`).
  - `updaters.py`: what each updater trains. `adajepa`: AdaJEPA's update (`AdaJEPATrainer`);
    `full` (`FullFinetuner`, the default): every module pretraining trained, on the world
    model's own loss, with `train.py`'s optimizers started fresh at a hundredth of its lrs, on 64
    windows drawn from the whole stream per update (`buffer/stream_replay_hanqi.yaml`, its frames
    kept on the GPU). The decoder never trains.
  - `environment.py`: the environment standard: reads an environment's goal and held-out files,
    and `validate`, which `online_train.py` and `online_eval.py` run first. In a never-reset
    world, `put_back` moves each object pushed out through a wall back.
  - `collect.py`: writes an environment's goal and held-out files from its collector's play.
  - `collect_oracle_goals.py`: writes an environment's oracle goals, one of two sets (`--set`):
    per stage, 150 eval pairs drawn at random and kept when the oracle (`OracleMPC`) reaches
    them within 80 env steps (`oracle_long`) or 25 (`oracle_short`), with their tags; and the
    oracle's plays, in the eval's success format, to `eval_outputs/oracle_goals/<env>/`
    (`oracle_short`: `eval_outputs/oracle_short_goals/<env>/`): `parts/`, every pair it tried,
    50 a file (and, in a
    world with a teleport, the reached pairs' plays without it), and `success/stage<k>.npz`,
    the kept pairs.
  - `stream.py`: the stream's targets, drawn from the environment's train goals, and the
    held-out segments' replay.
  - `prediction_eval.py`: the world model's loss terms on the update buffer (without the frozen
    decoder's forward, as the update skips it) and on held-out segments, and the held-out
    latents' std and effective rank.
  - `trajectory.py`: the run logs, npz files of rows, a row per model step (states, actions, the
    goal check, contacts, kicks, put-backs, CEM's candidates, plan and score map; the held-out
    loss terms): the training's trajectory, the held-out and the success files; their writers,
    their loader (`load`, `load_steps`) and the held-out means per stage (`heldout_means`). Its
    docstring is the format. With the run's config, a row's `start` and `seed` replay the env bit
    for bit.
  - `success_eval.py`: the success eval's workspace on (start, goal) state pairs; per goal,
    success, the final state and the log margin; each state's `goal_latent_dist`, live or from a
    replay of an older eval's rows; and the paired sign test against step 0.
- `oracle_eval_hanqi.py`: the oracle, the eval's MPC with the simulator as the model, per stage
  of an environment, to `<dir>/<env>/success/stage<k>.npz` beside its settings (`config.yaml`,
  the worlds keyed by stage); unknown future kicks go to the variant `success/kicks-unknown/`.
  `heldout_eval_hanqi.py`: a checkpoint's held-out terms on any held-out file of an
  environment, to `<out>/<file stem>.npz` in the held-out format.
- `analysis/readout.py`: the readouts of runs, evals and the oracle, from their npz files
  through `online/trajectory.py`'s loader, a subcommand each (its docstring has the details).
  Its outputs go under `results/` (gitignored): figures in `results/figures/`, training videos
  in `results/videos/<policy>/train/steps<a>-<b>/<env>/seed<s>.mp4`, eval videos in
  `results/videos/<policy>/eval/step<k>/<env>/goal<NNN>.mp4`, one per goal.
  - `figure`: the environment suite's figure, a column per environment and a curve per policy
    (`<policy>:<env>=<run dir> ...`), in six rows, each point on its step's stage. Per
    checkpoint: MPC success, beside the released model's level and the oracle's success per
    stage (`oracle:<env>=<dir>`); the held-out visual prediction error. Per window of 100 loop
    steps: the mean and the std of the agent's movement per env step; and its contact ratio
    with object 1 and with object 2: the fraction of the window's env steps in which it touches
    the object.
  - `video`: one run's or one eval's video (a policy in an environment), a frame per env
    step: the env (placed states, the fixed target hidden), with `--cem` each row's CEM
    candidates and plan, with `--goal` the goal and its reach (a green square in every frame of
    a goal the eval counts as success), kicks in red,
    `--chart contact` right of the env (x over the run's configured steps, the curve drawn up
    to the frame alone) and `--chart distance` below; `--part k/n` renders a part, for
    parallel jobs, and a run's parts join into one video. An eval gives each goal a fixed slot,
    its replan limit's states, so evals rendered apart stay in sync.
  - `scoremap`: whether an explorer's world model predicts what it tracks: per probe window,
    the gap between its predicted and true score maps per model step (log y), and the distance
    between their best cells; a curve per arm of every family in one environment, its seeds in
    a band, each family in its policy's colour.
- `analysis/paper/`: the report's figures. `figures.py` draws them from the runs' logs and
  `readout.py`'s path statistics and score-map accuracy, to `results/paper-figures/`, each beside
  a json of its values; `heatmaps.py` holds the heatmap section's numbers.
- `launch/`: the report's runs on Slurm. `train-evals.sbatch` trains one run of
  `conf/online/experiment/report.yaml` and scores its checkpoints; `check_success.py` checks a
  run's success files.
- `REPRODUCE.md`: per figure and table of the report, its runs and the commands to train, score
  and draw them. `EXPERIMENTS.md`: every experiment, by question, with its results, configs, run
  folder and sweep tag.
- `planning/`:
  - `adajepa.py`: `AdaJEPATrainer`, the test-time update. Each `finetune` call builds a fresh
    optimizer, unless `persistent_optimizer` keeps one across calls until `reset()`.
  - `adajepa_mpc.py`: `AdaJEPAMPCPlanner`, MPC with the update in the replan loop. It resets the
    weights before every eval sample.
  - `mpc.py`, `cem.py`, `gd.py`: the frozen planners. CEM scores all goals' samples in batched
    rollouts (`rollout_batch` samples per call). `MPCPlanner` can step the envs on from where
    they stand instead of replaying every action from the start (`replay_env: false`), and
    replan only the goals not yet reached (`skip_done: true`). CEM's `plan(project=)` maps each
    sampled plan to the one the env executes.
  - `evaluator.py`, `objectives.py`, `image_corruption.py`.
- `models/`: `visual_world_model.py`, `encoder/resnet.py` (the released checkpoints' encoder),
  `vit.py` (the predictor), `vqvae.py` and `decoder/`, `dino.py` (a DINOv2 encoder).
- `env/`: `pusht/` (Push-T and the PushObj shapes), `pointmaze/`, `wall/`, `deformable_env/`.
- `datasets/`: dataset loaders, one per env.
- `tests/`: CPU tests, `python -m pytest tests` from the repo root: every environment meets the
  standard.
- Checkpoints go in `checkpoints/`, data in `data/`, outputs in `eval_outputs/`, readouts in
  `results/`; all are gitignored. `README.md` links the downloads.
- Explorer arms renamed in [#116](https://github.com/stevolopolis/curiosity/pull/116) (the Python
  classes kept their names). Runs from before it keep the old names in their run dirs,
  `eval_outputs/`, `results/` and wandb; an old `novelty-*` run is `novelty_kth`, not today's
  `novelty`. `analysis/arm_names.py` reads a stored run's arm as its name now:

  | old name | name now |
  |---|---|
  | `disagree_ensemble_p2e_lr` | `disagree` |
  | `disagree_ensemble_p2e_lr_plan20_do5`, `..._do20` | `disagree_plan20_do5`, `..._do20` |
  | `disagree_ensemble` | `disagree_wm_lr` |
  | `novelty_urlb` | `novelty` |
  | `novelty` | `novelty_kth` |
  | `disagree_ensemble_h*`, `novelty_h*` (`explorer_cem_horizon_grid`) | `disagree_wm_lr_h*`, `novelty_kth_h*` |

## Running

- Env: `conda env create -f environment.yaml` (Python 3.9).
- Eval, from the repo root:

  ```bash
  python plan.py --config-name adajepa_plan_cem_pushobj.yaml \
      ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift \
      eval_data_path=$PWD/data/pushobj_eval/val_I/plan_targets.pkl \
      model_name=pushobj_shape_shift +wandb_logging=false
  ```

  - Set `model_name`: the configs default it to `null`, which breaks Hydra's run dir.
  - The frozen baseline: `planner._target_=planning.mpc.MPCPlanner` plus
    `'hydra.run.dir=eval_outputs/${model_name}/cem_frozen_seed${seed}'` (`gd_` for the GD
    configs). `MPCPlanner` drops the `adapt` block through `**kwargs`. Do not delete the block
    with `~planner.adapt`, as AdaJEPA's README does: the run-dir templates read it, so Hydra fails
    with `InterpolationKeyError`.
  - A frozen eval runs faster with `planner.replay_env=false planner.skip_done=true`; the envs
    are deterministic, so stepping on reaches the states a replay would. `AdaJEPAMPCPlanner`
    needs the replay.
  - An AdaJEPA eval of 50 samples takes about 30 min on one GPU and up to 13 GB of host RAM.
- An online run, from the repo root:

  ```bash
  python online_train.py policy=goal environment=square reset=per_task \
      ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
  ```

  It logs in wandb's shared mode, so later jobs can log into the same run;
  `WANDB_MODE=disabled` or `offline` turns that off.
- `plan.py`'s `load_ckpt` builds a DINOv2 encoder on every load, though no released checkpoint
  uses one. `models/dino.py` pins the hub load to commit `81b2b64`: hub `main` uses
  `float | None` annotations, which fail on Python 3.9. Keep the pin.

## Adding an environment

An environment is one yaml, `conf/online/environment/<name>.yaml`, with its goal and held-out
files beside it, in JSON. It has five parts, and two more, `oracle_long_goals` and
`oracle_short_goals`: every environment made from 2026-12-07 on has the short set (the older
ones may lack both):

```yaml
name: square
setup:                        # the world at step 0: its objects, each of PushT's shapes
  objects: [{shape: square}]  # (square, T, circle, ...), at scale 40, e.g. square_circle's
                              # [{shape: square}, {shape: circle}]
curriculum: []                # changes to the world at fractions of `steps`
collector: contact            # the heuristic policy (conf/online/policy/) that collects its
                              # goal pairs and held-out segments
goals: square.goals.json      # per stage: (start, goal) state pairs, split train / eval
heldout: square.heldout.json  # per stage: segments, a start state and env actions
oracle_long_goals: square.oracle_long.goals.json  # per stage: eval pairs drawn at random,
                                                  # kept when the oracle reaches them, their tags
oracle_short_goals: square.oracle_short.goals.json  # the same, reached within 25 env steps
```

- A stage is the world between two curriculum changes; `[]` gives one stage. A change is
  `{at: <fraction in (0, 1)>, change: <type>, object: <index in setup.objects>, ...}`. It lands
  at loop step ceil(at x `steps`), where a target starts too, so a target lies in one stage.
  `stage_world(env_cfg, k)` is stage k's world, the same in every run. The types:
  - `grow` (with `seed: <int>`): attach an equilateral triangle outward on a boundary edge of
    the object, the edge drawn by `random.Random(seed)` among those whose triangle overlaps and
    touches the object nowhere else. The triangle is one more part of the same body (mass at its
    density, centre of gravity and moment updated); the body frame, and so every old part,
    stays put. A never-reset run grows the object in place; if the triangle crosses a wall, the
    object is shifted back, and if the agent then sinks more than 5 px into it, the agent is
    moved out (an intervention). e.g. `square_growing`: three growths, at 0.25, 0.5 and 0.75.
  - `reshape` (with `shape: <a shape of PushTEnv.add_shape>`): rebuild the object as the shape
    at angle 0, keeping its position and velocity; growths go, and the mass and moment are the
    shape's, as a reset builds it (mass 1 for every shape, so the circle keeps its mass). A
    never-reset run reshapes it in place; if the new outline crosses a wall, the object is
    shifted back; if it then sinks more than 5 px into another object, it moves by the smallest
    translation that also clears the others by 1 px; an agent more than 5 px in is moved out
    (an intervention). e.g. `square_circle_triangle`: the circle becomes an equilateral
    triangle of its area (side 121.6 px) at 0.5.
- At a change, the stream row's `change` records it: its type, object, what it made, the shift,
  the agent's move and the states before and after.
- An object may carry a kick, `{p, distance}`, e.g. `square_circle_kick`'s circle,
  `{shape: circle, kick: {p: 0.1, distance: 80}}`. At the start of each env step after one in
  which the agent touched the object (after a reset: when the start state touches it), the env
  draws from its own RNG: with probability p it drives the object distance px in a uniformly
  random direction within that env step (distance / 9 px in each of its last 9 substeps, the
  solver resolving its contacts); the env's damping (0: no momentum) drops the kick's velocity
  at the step's last substep, so the object ends the step with what its contacts give it, as any
  object does. No kick outlives its env step: a state saved at a step's end holds none in flight.
  The RNG is seeded by the env's seed and its start state, so a replay of a start state and
  actions repeats its kicks; collect.py and the held-out replay prepare with `EPISODE_SEED`.
  The step's info and the trajectory's `kicks` log each kick: env step, object, direction (rad)
  and speed (px/s).
- A world may carry a teleport, `setup.teleport: {marker: [x, y], to: [x, y]}` (px), e.g.
  `square_teleport`'s. The marker is a 30 x 30 px square (the agent's diameter) centred at
  `marker`, drawn on the floor under the bodies in a dark green, (0, 160, 60); nothing collides
  with it. At the start of each env step, before the step's PD target, a block whose footprint
  overlaps the marker moves to `to`, and the agent by the same vector; both are left at rest
  and the block keeps its angle. So a block that ends a step on the marker starts the next at
  `to`, and that step's relative action acts from there. `PushTEnv._clear_contacts` runs it,
  which `PushTEnv.step` and the oracle's `sim_step` both call first. It is not a put-back: the
  loop's `jumped` stays false, and the world model trains on the jump.
- A world may carry a rotated control, `setup.rotated_control: {x: <px>, amplitude: <deg>}`,
  e.g. `square_rotated_control`'s `{x: 255.5, amplitude: 60}` (the arena's midline). While the
  agent's x exceeds x at an env step's start, the step's relative action turns by amplitude x
  sin(4 phi), phi the first block's angle (rad): a square looks the same every 90 deg, so the
  turn is a function of what the frame shows. Left of x the action is the agent's own. The turn
  keeps the action's norm, so `max_action` caps it as before; nothing is drawn. The turned PD
  target is clipped into ARENA (the loop's `clip_to_arena` acts on the action before the turn),
  so the agent stays inside the walls; the trajectory stores the action the policy commanded.
  `PushTEnv._target`, the step's PD target, applies both, and `PushTEnv.step` and the oracle's
  `sim_step` both call it.
- A state is the agent's xy, then x, y and angle per object, then the agent's velocity: 7
  numbers for one object, 10 for two, as the env's state. A grown object's pose is its body
  frame's, the setup object's own. The success check (`eval_state`) asks every object within
  20 px of its goal xy (the agent's xy counted with it) and 20° of its goal angle; a circle's
  angle is free, a triangle's counts. An object whose outline turns into itself is checked up
  to that turn (`block_symmetry`, from its polygons, its growths included): its angle modulo the
  period (a square or + 90°, a triangle 120°, an I, a Z or a square grown on two opposite sides
  180°), its xy at the centre it turns about (a Z's centre of mass, 20 px from its origin).
  Beside success it returns the log margin, log max(joint / 20 px, angle / 20°), maxed over the
  objects (a circle's angle left out): < 0 iff success, a continuous score of how far the goal
  is missed.
- `goals`: `{"stages": [{"train": [...], "eval": [...]}]}`, each pair `{"start": <state>,
  "goal": <state>}`. Train pairs are the stream's targets; eval pairs are `online_eval.py`'s
  goals. No episode gives pairs to both.
- `heldout`: `{"stages": [{"segments": [...]}]}`, each segment `{"start": <state>, "actions":
  [[x, y], ...]}` in env units; the held-out losses replay them.
- `oracle_long_goals`, `oracle_short_goals` (the same fields): `{"stages": [{"eval": [...],
  "eval_tags": [...]}]}`, each pair as the goals
  file's, each tag `{"moved": [<the objects whose goal pose is not their start pose>],
  "teleport": <bool: the oracle reaches the goal with the world's teleport and, in 3 plays of
  80 env steps on other CEM seeds, never without it>}`, and in a world with a rotated control
  `"half": "left" | "right"`, the side of its x the agent and each moved object lie on at both
  ends. The contact collector's
  goals favour the contact arm; no policy draws these. `online_eval.py`'s goals under
  `goal_set=oracle_long` and `goal_set=oracle_short`.
- `validate` asks each object for known fields (`shape`, `kick`) and a kick for p in (0, 1]
  and distance > 0; a teleport for finite `marker` and `to`, the marker's square inside the
  walls, and every object landing at `to`, at any angle, inside the walls and clear of the
  marker; a rotated control for a finite x between the walls' inner faces and a finite
  amplitude in (0, 180], in a world without a teleport (the oracle goals' teleport pairs ignore
  the halves). Per stage, it asks for:
  - at least one train pair in a stage with targets (one every `chunks_per_target` steps and
    at its change). A run with more targets than pairs repeats them, each pass in a new order
    (`stream_targets`); the policies that ignore targets play the same either way;
  - eval pairs >= 150, the n that separated arms in the October noise study;
  - held-out segments >= 100;
  - every state in the setup's layout, loading into the stage's world with each object inside
    the walls (at most the walls' 4 px thickness past an inner face), no two objects more than
    5 px into each other, and the agent at most 5 px into any (contact);
  - no eval pair sharing a state with a train pair, and finite (T, 2) held-out actions;
  - no pair whose start already meets its goal by the env's success check (`eval_state`): such
    a goal is trivial and inflates success;
  - with `oracle_long_goals` or `oracle_short_goals`, the same of its eval pairs (>= 150,
    states, no train state, none
    trivial), a tag per pair: `moved` the objects whose goal pose differs from their start
    pose, `teleport` a bool, true only in a world with a teleport, `half` (a world with a
    rotated control alone) the side the pair lies in, left or right; and the split over the sets
    of objects the pairs move (`oracle_split`; of two or more objects' pairs, the long set: 25
    move every object and the others split evenly over the other sets; the short set: each
    pair moves one object, split evenly over the objects).
- Collect the goal pairs and held-out segments with the collector, then name the files under
  `goals` and `heldout`. The yaml's `recipe` sets the play, e.g. `{warmup: 50, pair_steps: 25}`.
  Per stage, from seeded random rests (every object at a random pose 20 px inside the walls,
  clear of the others and of a teleport's marker, and the agent at rest at a random spot clear
  of them all), the collector
  plays `warmup` env steps to the start, then `pair_steps` to a pair's goal, or 25 (the
  release's) for a held-out segment's actions. An episode is drawn again when its start or end
  fails the state check or its start already meets its end; each split draws from its own seed:

  ```bash
  python -m online.collect <name> conf/online/environment/<name> \
      [--train 100 --eval 150 --heldout 100 --seed 0]  # <name>.goals.json, <name>.heldout.json
  ```

- Collect the oracle goals (CPU, many cores; the oracle needs no model, only the release's
  `hydra.yaml`), both sets, then name each file under `oracle_long_goals` or
  `oracle_short_goals`. The long set first; the short set's changes follow. Per stage, the
  objects start at
  seeded random rests, and each goal moves a set of them by a uniform shift of at most 150 px
  and a turn of at most 45° (a circle's angle is free), the others kept at their start poses.
  The agent starts within 150 px of the centre of an object the pair moves, and its goal is
  within 150 px of the goal centre of one (two move: the two picks are independent); the oracle
  seldom reaches a pair whose agent is far from them. One object: all 150 pairs move it. Two
  or more: 25 pairs move every object and the other 125 split evenly over the other sets of
  objects, the earlier sets taking the remainder (square_circle: 63 the square alone, 62 the
  circle alone, 25 both; the oracle reaches about 2% of its both-move pairs, 25 of the first
  1,350 drawn, so 50 of them would cost about 270 CPU-h and keep the easiest 2%).
  A pair is kept when the eval's MPC with the simulator as the model reaches it within 16 replans
  (80 env steps, 20 under the eval's 100). In a world with a teleport (square_teleport), no
  object starts or ends on the marker, and 50 of the 150 are teleport pairs, the last kind,
  drawn by the recipe in the sampler's `TELEPORT`: the block starts within 100 px of the
  marker, the agent beside it (15 to 40 px from its footprint) and behind it as the marker
  sees it (within 60°); the goal has the block within 10 px of where the teleport lands it,
  turned at most 10°, the agent beside it. There the oracle plays each pair it reached again
  without the teleport, on 3 CEM seeds, for 16 replans (80 env steps) in both sets: the pair's
  tag is `teleport: true` when none reaches it, and a teleport pair is kept only then. A kind's
  pairs are tried in parts of 50, each from its own seed stream and kept on disk, so
  `--kind <k>` plays one kind as a job of its own (in parallel, or carried on by a second job;
  `--parts <first> <end>` plays a span of its parts, for a kind the oracle seldom reaches), and
  the run without it plays what is missing and writes the files.
  `oracle_short` puts the goal one planning horizon away (25 env steps, CEM's horizon), as
  DINO-WM's and AdaJEPA's goals and the contact goals are; the long set's pairs take the oracle
  a median of 35 env steps. It is the long set with three changes: a pair is kept when the
  oracle reaches it within 5 replans (25 env steps); the agent is 15 to 40 px from the
  footprint of an object the pair moves and within 60° of straight behind its push, at the
  start (the start footprint) and at the goal (the goal footprint); and no pair moves two
  objects, the pairs split evenly over the objects (square_circle: 75 the square, 75 the
  circle). The shift, the turn and the teleport pairs' recipe are the long set's. A short
  pair is one the oracle reached once within 25 env steps, not every time: square_teleport's
  101 reached ordinary pairs, played again on 3 other CEM seeds in the world without its
  teleport, are reached that soon 43, 49 and 49 times (the summary's
  `reached_without_teleport_within_replans`, over every reached pair of the parts read, kept
  or not; `reached_without_teleport` is the same within 80 env steps: 100, 100, 101).
  In a world with a rotated control (square_rotated_control), each kind splits over the halves,
  left and right of its x (square_rotated_control: 75 and 75, kinds 0 and 1): a pair is drawn
  again until the agent and each moved object lie on its half's side at both ends, the objects
  40 px or more from x, so the turn is off, or on, at both ends; the path between may cross x.

  ```bash
  python -m online.collect_oracle_goals <name> --set oracle_long|oracle_short \
      --ckpt-base-path <release model dir> [--seed 0 --workers 32 --kind <k> --parts <first> <end>]
  # plays into eval_outputs/oracle_goals/<name>/ (oracle_short: oracle_short_goals/<name>/);
  # without --kind, writes <name>.<set>.goals.json
  ```

- Run the test: `python -m pytest tests`. It validates every environment with
  `conf/online/train.yaml`'s `steps` and `chunks_per_target`.

## Process

### Branches and worktrees

- One change per branch, named `<type>/<area>-<change>`: lowercase words joined by hyphens, one
  slash. It says what the branch does to a reader who never saw the plan: no plan codes, dates
  or versions.

  | type | for |
  |---|---|
  | `feat/` | a new capability: a policy, a planner option, an eval |
  | `fix/` | a bug fix |
  | `refactor/` | the same behaviour in less or reorganized code |
  | `exp/` | the configs an experiment launches from, named for its question |
  | `analysis/` | analysis and plotting scripts that leave training alone |
  | `docs/` | docs only |
  | `test/` | tests only |

- `<area>` is the package the change touches (`online`, `planning`, `models`); leave it out when
  the type says it.
- Work in a worktree per branch, beside the checkout, so parallel work never shares a checkout.
  A worktree a running job uses stays until the job ends.

### Commits

- Stage by path; never `git add -A` or `git add .`.
- Never amend, rebase or force-push a pushed commit. Merge commits only: no squash, no rebase.
- The subject is `<area>: <what is true after this commit>`, in plain words, e.g. `online: the
  stream logs each held-out shape's loss terms`. The body says why, and anything a reviewer
  would not guess from the diff.

### Pull requests

- One concern per PR; its type is its branch type.
- **Merging:** a PR merges after one approving review from someone other than its author; then
  the author merges it. Agents never merge.
- Open the PR as soon as the code imports, so review starts early. Then run its checks in
  parallel:
  - one agent review (e.g. Codex) of the whole diff, which reports and edits nothing; answer
    each finding in the body. Small fixes after it are reviewed by hand;
  - a check only where a mistake would silently corrupt results and not show in a run (e.g. a
    simulated path against the env's, a closed-form score): one CPU script if it can be, at
    most one short GPU run;
  - a negative control only where a pass could be vacuous (an equality that may compare a thing
    with itself).

  What a run shows (finite losses, a policy acting) is read off the real runs, not checked on
  its own. A path that is off by default is checked by reading its diff. The committed tests,
  `tests/`, check every environment against the standard; a PR runs them in its checks (there is
  no CI).
- The body follows `.github/pull_request_template.md`: `## What`, `## Changes`,
  `## Notes for review` (each review finding and what was done about it) and `## Checks`. An
  experiment's PR adds `## Results`; a PR that adds or changes an environment ticks the
  template's environment checklist.
- A fix after review is a new commit on top.
- Stack a PR on an unmerged branch rather than wait for a merge. A stacked PR merges into the
  branch below it, not `main`: retarget it to `main` right after the one below merges.
- Figures shown in a PR body live in a `fig/` tag's commit, not on the branch.
- After a merge, the branch and its worktree are deleted; an unmerged branch's tip is tagged
  `archive/<type>-<slug>` before it goes.

### Experiments, split into PRs

- The code an experiment needs lands first, as `feat/` PRs, one per capability (a policy, an
  eval, a planner option), each usable on its own and off by default.
- The experiment is an `exp/` PR: its configs, `conf/online/experiment/<experiment>/<arm>.yaml`,
  and its results. Analysis scripts are `analysis/` PRs.
- In a plan, each metric gets a hypothesis (what you expect) and how each outcome bears on the
  question. A metric with neither may not need running.
- Never launch a sweep without the go of the person who owns the experiment.
- Launch from a pushed commit and tag it `sweep/<date>-<name>`. The launch is the smoke: a dry
  run first (the scheduler's test mode and each arm's composed config), then read every arm's
  log in its first minutes (finite losses, the policy acting) and stop the sweep if one fails.
- Log to wandb, project `curiosity`, with your own entity (`wandb.entity`). A wandb group is
  one experiment, named for its `exp/` branch; every launch of the experiment shares it.
- Keep a journal entry per launch and per readout: what, why, the job IDs, where the results
  land.
- `## Results` is there from the start. While the runs go it says `Pending`, with the sweep tag
  and the job IDs. Then it holds:
  1. one line naming the main metric and its reduction (split, step, n, seeds, the selection
     rule);
  2. a few bullets of findings, in words;
  3. the experiment's key figures;
  4. a link to the wandb group and the `fig/` tag.
- An exploration experiment's PR shows how its arms behave: a video of each arm's stream
  (`analysis/readout.py video <out> <run dir> --cem --chart contact`), one video per policy.
- Every number in a readout is checked at its source: the intended run, checkpoint and metric,
  recomputed. A scheduler's COMPLETED is not proof: check the exit code and the job's log.
- Once an experiment PR merges, its body keeps `## What` and `## Results`; GitHub's edit
  history keeps the rest.

### The results log

[Issue #12](https://github.com/stevolopolis/curiosity/issues/12) is the project's results log. Its
body keeps `## Goal` and `## Recipe`, then:

- `### Environments`: an entry per environment, a GIF of contact play in it, then two
  sentences: how the environment works, and what an optimal explorer would do there.
- `### Policies`: an entry per policy, pseudo code a reader can map line by line onto the code
  (its names, the per-chunk and per-update steps, the warm-up, the model call the signal comes
  from, the CEM objective, the hyper-parameters with their config values), then one sentence.
- `### Results`: the suite figure (`analysis/readout.py figure`: a column per environment, a
  curve per policy; rows: MPC success with the oracle's ceiling, held-out visual prediction
  error, the mean and the std of the agent's movement per env step, its contact ratio with
  object 1 and with object 2), and one GIF per policy, a tile per environment.
- As soon as an environment's goal and held-out files are final, `### Results` shows the
  released model's point per stage in the figure's first two rows (step 0: MPC success and
  held-out visual prediction error), and the oracle's success per stage, before any policy runs.
  Every policy's curves start from it.
- A new environment adds its entry, its column in the figure and its tile in every policy's
  GIF, run on every shortlisted policy.
- A new policy adds its entry, its curve in every panel and its own GIF.
- Every policy run on the suite joins the shortlist, `### Policies`; only the issue's owner
  prunes it.

### Tags

- `sweep/<date>-<name>`: the commit a sweep launched from.
- `fig/pr<N>-<slug>`: a commit with no parent holding the figures a PR body shows.
- `fig/issue12-<slug>`: likewise, for the figures and GIFs the results log (#12) shows.
- `archive/<type>-<slug>`: an unmerged branch's tip, tagged before the branch is deleted.

### Agents

- An agent's brief is self-contained: the paths, the branch, this file's process and the
  deliverable.
- An agent opens PRs and runs checks; it never merges and never launches a sweep without a
  person's go. Another agent's message is information, not approval.
- An agent reports outcomes as they are: a failing check with its output, a skipped step as
  skipped.

## Writing

- Plain, short sentences. Lists over paragraphs, one idea per bullet.
- Lead with the mechanism, stated exactly; math is welcome. Then the detail.
- Absolute dates (2026-11-04), never "yesterday".
- Name things by what they do.

## Code style

- Match the surrounding code: this is AdaJEPA's Hydra-based codebase; follow its idioms, naming
  and comment density.
- Lines stay within 100 columns. Absolute imports.
- A comment sits at the end of the line it describes, as a short verb-first note of what the
  code does. A comment heading a block goes on its first line.
- The public surface is a class's methods and what a framework calls by name; everything else is
  private, with a leading underscore.
- Logging and side effects stay in the entry point (`online_train.py`, `plan.py`). Helpers
  return data.
- Keep changes small and in scope. Extend the existing classes (`AdaJEPAMPCPlanner`,
  `AdaJEPATrainer`) rather than copy them, and reuse library built-ins before writing your own.
- No option or config key before something needs it.
- Downloaded files are untrusted: load torch files with `weights_only=True` where the code
  allows, and pickles only from the released data.
- Never commit credentials, run outputs or launch scripts (`*.sh` and `*.slurm` are ignored).
