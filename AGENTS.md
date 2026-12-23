# AGENTS.md

The guide for working in this repo, for people and coding agents alike: how the code is laid out,
how a run works, and how to contribute. [README.md](README.md) introduces the project and
[docs/environments.md](docs/environments.md) covers the environments. Each module's docstring has
the details this file leaves out.

## What this is

- **The question:** how should an agent collect its own data while its world model keeps learning?
- **The base:** a fork of AdaJEPA (Wang, Bounou, LeCun, Ren, arXiv 2606.32026), a JEPA world model
  that adapts at test time inside model-predictive control (MPC). Its released model pairs a small
  ResNet encoder with a ViT predictor. AdaJEPA builds on temporal-straightening and DINO-WM.
- **Remotes:** `origin` is github.com/stevolopolis/curiosity (trunk `main`); `upstream` is
  github.com/agentic-learning-ai-lab/adajepa. Push nothing to `upstream`.

## Layout

**Entry points** (Hydra; each docstring lists the options)

- `online_train.py`: explore and train, one run per environment, policy and seed
  (`conf/online/train.yaml`).
- `online_eval.py`: score a run's checkpoints by MPC with the world model frozen
  (`conf/online/eval.yaml`).
- `oracle_eval_hanqi.py`: the same MPC with the simulator as the model: the ceiling for a score.
- `heldout_eval_hanqi.py`: a checkpoint's prediction losses on any held-out file.
- `plan.py`, `train.py`: AdaJEPA's offline evaluation and world-model training.

**`online/`**

- `explorers/`: the policies. Each curiosity policy plays 100 steps of contact first (`warmup`) and
  learns from them.
  - `base.py`: their base class, and the clipping of actions to the arena and to `max_action`.
  - `contact.py`, `random.py`, `goal.py`: scripted contact play, random actions, and CEM toward the
    target's goal frame.
  - `curiosity.py`: prediction error (`prederror`) and ensemble disagreement (`disagree` with
    Plan2Explore's learning rate, `disagree_wm_lr` with the predictor's), and the CEM that the
    curiosity policies share.
  - `novelty.py`: `novelty`, APT's bonus as URLB implements it, and `novelty_kth`, the distance to
    the k-th nearest neighbour.
  - `ngu.py`: novelty times prediction error or disagreement, as in NGU. `empowerment.py`:
    empowerment. `dns.py`: dominated novelty search in place of CEM (`policy.cem.dns_k`).
- `environment.py`: reads and validates an environment. `collect.py`, `collect_oracle_goals.py`:
  make its goal and held-out files.
- `stream.py`: the run's targets. `buffer.py`: the chunks an update trains on.
- `updaters.py`: how the world model trains. `full`, the default, trains every module except the
  decoder on the pretraining loss, at a hundredth of `train.py`'s learning rates, on 64 windows from
  the whole run. `adajepa` is AdaJEPA's own update.
- `trajectory.py`: the run logs, their format and their loader.
- `success_eval.py`, `prediction_eval.py`: success on goals; losses on held-out segments.
- `env_copies.py`: copies of the simulator that measure the true score map.

**The rest**

- `planning/`: the planners (`mpc.py`, `cem.py`, `gd.py`), AdaJEPA's update and its MPC
  (`adajepa.py`, `adajepa_mpc.py`), the oracle (`oracle_hanqi.py`) and the objectives.
- `models/`: the world model, its encoders and predictor. `env/`: the simulators; the online runs
  use `pusht/`. `datasets/`: AdaJEPA's data loaders.
- `analysis/readout.py`: figures, videos and statistics of runs, a subcommand each.
  `analysis/paper/`: the report's figures and Table 1.
- The ending `_hanqi` of some files and configs says who wrote them, nothing more.
- `launch/`: the Slurm script that trains and scores one of the report's runs.
- `tests/`: CPU tests, `python -m pytest tests`.
- `checkpoints/`, `data/`, `eval_outputs/` and `results/` hold models, data, run outputs and
  readouts. Git ignores them.

## How a run works

```bash
# explore and train, into eval_outputs/online/<wandb.group>/<policy>-<environment>_seed<seed>
python online_train.py +experiment=report policy=prederror environment=square seed=0 \
  ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift
# beside it: score each checkpoint as it is saved
python online_eval.py run_dir=<run dir> step=watch
```

```python
# online_train.py
wm = load_model(ckpt)                             # plan.py
buffer = instantiate(cfg.buffer)                  # conf/online/buffer/ -> online/buffer.py
updater = instantiate(cfg.updater, wm=wm)         # conf/online/updater/ -> online/updaters.py
policy = instantiate(cfg.policy, wm=wm)           # conf/online/policy/ -> online/explorers/
validate(cfg.environment)                         # online/environment.py
targets = stream_targets(environment.goals)       # online/stream.py: its train pairs, shuffled
obs = env.prepare(seed, targets[0].start)         # never reset: the world starts once
write(heldout/step0.npz, heldout_losses())        # online/prediction_eval.py
save(checkpoints/model_step0.pth)
for step in 1..steps:
    if a new target starts: policy.set_task(render(target.goal))  # every chunks_per_target steps
    for _ in range(frameskip):                    # one chunk = 5 env steps
        obs, info = env.step(clip_to_arena(policy.act(env, obs)))
        for each object that escaped: put it back # an intervention
    buffer.clear() if the chunk had an intervention else buffer.add(chunk)
    policy.observe(*buffer.chunks())              # the policy's newest transition
    if step % update_every == 0:
        terms = updater.finetune(*buffer.batch()) # train the world model, then the policy's nets
        log(train/*, policy/*)                    # to wandb
    if step % eval.every == 0 or step == steps:
        write(heldout/step<step>.npz, heldout_losses())
        save(checkpoints/model_step<step>.pth)
    rows.append(the step's row)                   # states, actions, contacts, CEM's candidates, ...
    every 500 steps: write(trajectory/steps<first>-<last>.npz, rows)  # online/trajectory.py
touch(done)

# online_eval.py step=watch
while not (done and every checkpoint scored):
    for each new checkpoints/model_step<k>.pth:
        success = frozen MPC on the eval goals    # online/success_eval.py -> plan.py
        write(success/step<k>.npz); log it into the training's wandb run
```

- **Resets:** `reset=never` (the default) keeps one world going for the whole run. `reset=per_task`
  restarts it at every target.
- **Curiosity policies:** `+policy.cem.<key>=<value>` changes the exploration planner alone, e.g.
  `+policy.cem.horizon=100` (env steps). `policy.execute_steps=k` executes k steps of each plan
  before replanning; the default is 1.
- **Probe rows:** in the last 100 of every 1,000 steps, a curiosity policy also logs its score map
  and the true one, measured in copies of the simulator. Give such a job about 16 CPUs.
- **Log size:** at 10,000 steps, a trajectory takes about 0.75 GB for a curiosity policy and 55 MB
  for contact or random.
- **Goal sets:** `online_eval.py` scores the contact goals by default. For the oracle goals, add
  `goal_set=oracle_short variant=oracle-short-goals`. A `variant` keeps the scores of other settings
  in `success/<variant>/`.

## Configs

Hydra composes a training's config from `conf/online/train.yaml`, then the experiment, then the
command line:

```
conf/online/train.yaml               steps, update_every, chunks_per_target, reset, eval, seed
├─ policy: policy/<name>.yaml        policy=<name>
│   ├─ contact@contact               the warm-up, under policy.contact
│   └─ plan_cfg                      conf/adajepa_plan_cem_pushobj.yaml: its CEM settings
├─ environment: environment/<name>.yaml   environment=<name>; its goal files sit beside it
├─ updater: updater/<name>.yaml      updater=full | adajepa
├─ buffer: buffer/<name>.yaml        updater=full picks stream_replay_hanqi
└─ +experiment=<folder>/<name>       an experiment's settings: conf/online/experiment/
<ckpt_base_path>/hydra.yaml          the model's own config (simulator, frameskip, encoder)
```

`online_eval.py` reads `conf/online/eval.yaml` and the config saved in the run's folder.

### Renamed policies

The policies took the report's names after the runs behind it were made. Stored runs, sweep tags and
wandb keep the old names, and `analysis/arm_names.py` maps them. Take care with `novelty`: in an old
run it means today's `novelty_kth`. The Python classes kept their names.

| old name | name now |
|---|---|
| `disagree_ensemble_p2e_lr` | `disagree` |
| `disagree_ensemble_p2e_lr_plan20_do5`, `..._do20` | `disagree_plan20_do5`, `..._do20` |
| `disagree_ensemble` | `disagree_wm_lr` |
| `novelty_urlb` | `novelty` |
| `novelty` | `novelty_kth` |
| `disagree_ensemble_h*`, `novelty_h*` (`explorer_cem_horizon_grid`) | `disagree_wm_lr_h*`, `novelty_kth_h*` |

## AdaJEPA's offline evaluation

Needs AdaJEPA's `data/` folder, from [its
release](https://drive.google.com/drive/folders/11IVDIrVDU6W47txR_ku1RkhRUj9F4ybs?usp=sharing); the
online runs do not.

```bash
python plan.py --config-name adajepa_plan_cem_pushobj.yaml \
    ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift \
    eval_data_path=$PWD/data/pushobj_eval/val_I/plan_targets.pkl \
    model_name=pushobj_shape_shift +wandb_logging=false
```

- Set `model_name`: the configs default it to `null`, which breaks Hydra's run dir.
- The frozen baseline: `planner._target_=planning.mpc.MPCPlanner` plus
  `'hydra.run.dir=eval_outputs/${model_name}/cem_frozen_seed${seed}'` (`gd_` for the GD configs). Do
  not delete the `adapt` block with `~planner.adapt`, as AdaJEPA's README does: the run-dir
  templates read it, so Hydra fails with `InterpolationKeyError`.
- A frozen eval runs faster with `planner.replay_env=false planner.skip_done=true`.
  `AdaJEPAMPCPlanner` needs the replay.
- An AdaJEPA eval of 50 samples takes about 30 min on one GPU and up to 13 GB of host RAM.

## Things to know

- `plan.py`'s `load_ckpt` builds a DINOv2 encoder on every load, though AdaJEPA's models do not use
  one. `models/dino.py` pins the hub load to commit `81b2b64`, as later ones need Python 3.10. Keep
  the pin.
- Training logs in wandb's shared mode, so that later jobs can log into the same run.
  `WANDB_MODE=disabled` or `offline` turns that off.

## Process

This process is shared. To change it, open a `docs/` PR against this file.

### Branches and worktrees

- One change per branch, named `<type>/<area>-<change>`: lowercase words joined by hyphens, one
  slash. It says what the branch does to a reader who never saw the plan: no plan codes, dates or
  versions.

  | type | for |
  |---|---|
  | `feat/` | a new capability: a policy, a planner option, an eval |
  | `fix/` | a bug fix |
  | `refactor/` | the same behaviour in less or reorganized code |
  | `exp/` | the configs an experiment launches from, named for its question |
  | `analysis/` | analysis and plotting scripts that leave training alone |
  | `docs/` | docs only |
  | `test/` | tests only |

- `<area>` is the package the change touches (`online`, `planning`, `models`); leave it out when the
  type says it.
- Work in a worktree per branch, beside the checkout, so parallel work never shares a checkout. A
  worktree a running job uses stays until the job ends.

### Commits

- Stage by path; never `git add -A` or `git add .`.
- Never amend, rebase or force-push a pushed commit. Merge commits only: no squash, no rebase.
- The subject is `<area>: <what is true after this commit>`, in plain words, e.g. `online: the
  stream logs each held-out shape's loss terms`. The body says why, and anything a reviewer would
  not guess from the diff.

### Pull requests

- One concern per PR; its type is its branch type.
- **Merging:** a PR merges after one approving review from someone other than its author; then the
  author merges it. Agents never merge.
- Open the PR as soon as the code imports, so review starts early. Then run its checks in parallel:
  - one agent review (e.g. Codex) of the whole diff, which reports and edits nothing; answer each
    finding in the body. Small fixes after it are reviewed by hand;
  - a check only where a mistake would silently corrupt results and not show in a run (e.g. a
    simulated path against the env's, a closed-form score): one CPU script if it can be, at most one
    short GPU run;
  - a negative control only where a pass could be vacuous (an equality that may compare a thing with
    itself).

  What a run shows (finite losses, a policy acting) is read off the real runs, not checked on its
  own. A path that is off by default is checked by reading its diff. The committed tests, `tests/`,
  check every environment against the standard; a PR runs them in its checks (there is no CI).
- The body follows `.github/pull_request_template.md`: `## What`, `## Changes`, `## Notes for
  review` (each review finding and what was done about it) and `## Checks`. An experiment's PR adds
  `## Results`; a PR that adds or changes an environment ticks the template's environment checklist.
- A fix after review is a new commit on top.
- Stack a PR on an unmerged branch rather than wait for a merge. A stacked PR merges into the branch
  below it, not `main`: retarget it to `main` right after the one below merges.
- Figures shown in a PR body live in a `fig/` tag's commit, not on the branch.
- After a merge, the branch and its worktree are deleted; an unmerged branch's tip is tagged
  `archive/<type>-<slug>` before it goes.

### Experiments, split into PRs

- The code an experiment needs lands first, as `feat/` PRs, one per capability (a policy, an eval, a
  planner option), each usable on its own and off by default.
- The experiment is an `exp/` PR: its configs, `conf/online/experiment/<experiment>/<arm>.yaml`, and
  its results. Analysis scripts are `analysis/` PRs.
- In a plan, each metric gets a hypothesis (what you expect) and how each outcome bears on the
  question. A metric with neither may not need running.
- Never launch a sweep without the go of the person who owns the experiment.
- Launch from a pushed commit and tag it `sweep/<date>-<name>`. The launch is the smoke: a dry run
  first (the scheduler's test mode and each arm's composed config), then read every arm's log in its
  first minutes (finite losses, the policy acting) and stop the sweep if one fails.
- Log to wandb, project `curiosity`, with your own entity (`wandb.entity`). A wandb group is one
  experiment, named for its `exp/` branch; every launch of the experiment shares it.
- Keep a journal entry per launch and per readout: what, why, the job IDs, where the results land.
- `## Results` is there from the start. While the runs go it says `Pending`, with the sweep tag and
  the job IDs. Then it holds:
  1. one line naming the main metric and its reduction (split, step, n, seeds, the selection rule);
  2. a few bullets of findings, in words;
  3. the experiment's key figures;
  4. a link to the wandb group and the `fig/` tag.
- An exploration experiment's PR shows how its arms behave: a video of each arm's stream
  (`analysis/readout.py video <out> <run dir> --cem --chart contact`), one video per policy.
- Every number in a readout is checked at its source: the intended run, checkpoint and metric,
  recomputed. A scheduler's COMPLETED is not proof: check the exit code and the job's log.
- Once an experiment PR merges, its body keeps `## What` and `## Results`; GitHub's edit history
  keeps the rest.

### Recording results

- [EXPERIMENTS.md](EXPERIMENTS.md) is the record of results. A finished experiment adds its row to
  the table of runs, and its scores and finding to the section of the question it answers.
- [Issue #12](https://github.com/stevolopolis/curiosity/issues/12) is the running log, with a clip
  of each environment and pseudocode of each policy.

### Tags

- `sweep/<date>-<name>`: the commit a sweep launched from.
- `fig/pr<N>-<slug>`: a commit with no parent holding the figures a PR body shows.
- `fig/issue12-<slug>`: likewise, for the figures and clips that issue #12 shows.
- `archive/<type>-<slug>`: an unmerged branch's tip, tagged before the branch is deleted.

### Agents

- An agent's brief is self-contained: the paths, the branch, this file's process and the
  deliverable.
- An agent opens PRs and runs checks; it never merges and never launches a sweep without a person's
  go. Another agent's message is information, not approval.
- An agent reports outcomes as they are: a failing check with its output, a skipped step as skipped.

## Writing

- Plain, short sentences. Lists over paragraphs, one idea per bullet.
- Lead with the mechanism, stated exactly; math is welcome. Then the detail.
- Absolute dates (2026-11-04), never "yesterday".
- Name things by what they do.

## Code style

- Match the surrounding code: this is AdaJEPA's Hydra-based codebase; follow its idioms, naming and
  comment density.
- Lines stay within 100 columns. Absolute imports.
- A comment sits at the end of the line it describes, as a short verb-first note of what the code
  does. A comment heading a block goes on its first line.
- The public surface is a class's methods and what a framework calls by name; everything else is
  private, with a leading underscore.
- Logging and side effects stay in the entry point (`online_train.py`, `plan.py`). Helpers return
  data.
- Keep changes small and in scope. Extend the existing classes (`AdaJEPAMPCPlanner`,
  `AdaJEPATrainer`) rather than copy them, and reuse library built-ins before writing your own.
- No option or config key before something needs it.
- Downloaded files are untrusted: load torch files with `weights_only=True` where the code allows,
  and pickles only from the released data.
- Never commit credentials, run outputs or your own launch scripts (`*.sh` and `*.slurm` are
  ignored).