# AGENTS.md

The guide for anyone working in this repo, people and coding agents alike. Codex reads this file;
Claude reads it through `CLAUDE.md`. `README.md` is AdaJEPA's own run-it guide.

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
  (Hydra; `conf/online/train.yaml`). A scenario, `conf/online/scenario/<name>.yaml`, lists
  blocks of targets by shape; a policy, `conf/online/policy/<name>.yaml`, picks each env action.
  The run lasts `steps` loop steps, a chunk of one model step each. The buffer
  (`conf/online/buffer/`) takes every chunk; every `update_every` steps the updater
  (`conf/online/updater/`; `online/updaters.py`) runs once on its batch. A new buffer keeps
  `chunks()`: policies' `observe` reads it. Per step it logs the update's loss terms on its batch
  and the env steps with a contact (`explore/contact_steps`), and on held-out segments of every
  shape every `heldout.every` steps; it saves checkpoints in the released format every
  `checkpoint_every` steps and at the last, and video clips of the stream. The scenario's `reset` picks the
  world: `per_task` restarts the env per target and empties the buffer; `never` runs one world
  of one shape, each target starting where the last ended (`square_continuous.yaml`). There the
  loop clips each action into the arena and puts back a block pushed out through a wall.
  An experiment's settings are `conf/online/experiment/<experiment>/<name>.yaml`, run as
  `+experiment=<experiment>/<name>`, e.g. `+experiment=exploration/frozen policy=infogain
  scenario=square_continuous`.
- `online_eval.py`: frozen-MPC success of one checkpoint step of an online run on the goals the
  stream left out, to `<run_dir>/success/step<k>.json` and into the training's wandb run, while
  it trains or after; one job per step, or with `step=watch` one job that scores each checkpoint
  as it is saved until the run is done (Hydra; `conf/online/eval.yaml`). With `step=null` it
  prints the run's table: successes per step and shape group, with a paired sign test against
  step 0.
- `online/`: their plug-ins and helpers.
  - `policies.py`: the data-collection policies: `GoalPolicy` (CEM toward the target's goal
    frame), `RandomPolicy`, `ContactPolicy` (scripted contact play: go behind the block, push
    it, repeat). In a never-reset world, `arena_projection` makes CEM plan only the actions the
    env executes.
  - `curiosity.py`: exploration policies, CEM on a learned intrinsic score (`PredErrorPolicy`,
    `DisagreePolicy`; `PredictionDisagreePolicy` and `ProgressPolicy`, whose heads read the
    predictor's predicted next token), after an optional contact-play warm-up (`warmup`).
    `ProgressPolicy` (gamma-Progress) regresses learning progress, the log error of an EMA of
    the predictor less the current one's; it needs an adapting model. `online_train.py` passes
    each chunk to a policy's `observe`, and logs what it returns (the disagreement, the
    progress).
  - `infogain.py`: `InfoGainPolicy`, CEM maximizing the information gain of a linear-Gaussian
    belief over the input of the predictor's last feed-forward layer (the layer AdaJEPA adapts),
    less an action prior (`action_prior`), after contact play. The belief assumes a frozen
    model.
  - `empowerment.py`: `EmpowermentPolicy`, CEM maximizing the model's empowerment summed over
    the rollout: per step, the Gaussian-channel capacity from the action to the predicted next
    token, by water-filling on its exact Jacobian, under the warm-up's one-step error as noise;
    after contact play. `observe` returns the empowerment of the newest real transition.
  - `buffer.py`: the update buffer, AdaJEPA's merged recent-N chunks (`buffer.replay_buffer`).
  - `updaters.py`: what each updater trains. `adajepa`: AdaJEPA's update (`AdaJEPATrainer`);
    `full_layers`: the same on the whole predictor and encoder; `full` (`FullFinetuner`, the
    default): every module pretraining trained, with `train.py`'s optimizers, lrs and saved
    optimizer states, on the world model's own loss. The decoder never trains.
  - `stream.py`: the target pools and draws, and segment replay. The eval goals' and the
    held-out segments' episodes stay out of the stream.
  - `evals.py`: the world model's loss terms on the update buffer and held-out segments, and the
    held-out latents' std and effective rank.
  - `video.py`: the stream's clips, with the task's goal drawn in.
  - `success.py`: the success eval's workspaces, and the paired sign test against step 0.
- `analysis/`: scripts that read online runs' outputs (run dirs given as arguments):
  - `behaviour.py`: each run's behaviour from `stream.jsonl` (block motion, ‖a‖, wall pushes,
    corner parking) as a markdown table, and figures of sliding-window ‖a‖, block motion, the
    one-step prediction error and the disagreement (`updates.jsonl`) over the stream;
  - `behaviour_gif.py`: an animated grid of the runs' streams from their video clips.
  - Both read runs still training: `STEPS=<k>` limits every run to its first k steps.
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
- Checkpoints go in `checkpoints/`, data in `data/`, outputs in `eval_outputs/`; all are
  gitignored. `README.md` links the downloads.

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
    with `~planner.adapt`, as README.md suggests: the run-dir templates read it, so Hydra fails
    with `InterpolationKeyError`.
  - A frozen eval runs faster with `planner.replay_env=false planner.skip_done=true`; the envs
    are deterministic, so stepping on reaches the states a replay would. `AdaJEPAMPCPlanner`
    needs the replay.
  - An AdaJEPA eval of 50 samples takes about 30 min on one GPU and up to 13 GB of host RAM.
- An online run, from the repo root:

  ```bash
  python online_train.py policy=goal scenario=square \
      ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift data_root=$PWD/data/pushobj_eval
  ```

  It logs in wandb's shared mode, so later jobs can log into the same run;
  `WANDB_MODE=disabled` or `offline` turns that off.
- `plan.py`'s `load_ckpt` builds a DINOv2 encoder on every load, though no released checkpoint
  uses one. `models/dino.py` pins the hub load to commit `81b2b64`: hub `main` uses
  `float | None` annotations, which fail on Python 3.9. Keep the pin.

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
  its own. A path that is off by default is checked by reading its diff. There is no committed
  test suite.
- The body follows `.github/pull_request_template.md`: `## What`, `## Changes`,
  `## Notes for review` (each review finding and what was done about it) and `## Checks`. An
  experiment's PR adds `## Results`.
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
- An exploration experiment's PR shows how its arms behave: a GIF grid of the arms' whole
  streams, contact (the baseline) in the leftmost column (`analysis/behaviour_gif.py <gif>
  stream ...`); under it a table of their behaviour (`behaviour.py --table ...`); a figure of
  each arm's sliding-window mean ‖a‖ and block motion over the stream (`behaviour.py --plot
  ...`); and, for the arms with disagreement heads, their disagreement over the stream
  (`behaviour.py --plot-disagreement ...`).
- Every number in a readout is checked at its source: the intended run, checkpoint and metric,
  recomputed. A scheduler's COMPLETED is not proof: check the exit code and the job's log.
- Once an experiment PR merges, its body keeps `## What` and `## Results`; GitHub's edit
  history keeps the rest.

### The results log

Issue #12 is the program's results log. Its body keeps `## Goal` and `## Recipe`, then:

- `### Environments`: an entry per environment, a GIF of contact play in it, then two
  sentences: how the environment works, and what an optimal explorer would do there.
- `### Policies`: an entry per policy, pseudo code a reader can map line by line onto the code
  (its names, the per-chunk and per-update steps, the warm-up, the model call the signal comes
  from, the CEM objective, the hyper-parameters with their config values), then one sentence.
- `### Results`: the MPC success figure (a panel per environment, a curve per policy), the
  held-out prediction-error figure in the same layout, and one GIF per policy, a tile per
  environment.
- As soon as an environment's goal and held-out files are final, `### Results` shows the
  released model's point per stage in both figures (step 0: MPC success and held-out visual
  prediction error), before any policy runs. Every policy's curves start from it.
- A new environment adds its entry, its panel in both figures and its tile in every policy's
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
