# CurioJEPA: Enabling JEPA to Explore by Itself

Steven Tin Sui Luo, Hanqi Xiao

Code for the report *CurioJEPA: Enabling JEPA to Explore by Itself*.

Most world models built on joint-embedding predictive architectures (JEPAs) learn from trajectories
that people or simple heuristics collected offline. Here a pretrained JEPA world model collects its
own training data, with no task and no reward. In a simulated block-pushing world that never resets,
it plans the actions that maximize a curiosity objective, carries them out, and keeps training on
what it observes. We then measure how often the trained model reaches held-out goals when it plans.

![Paths of the agent and the objects under each policy](assets/exploration_paths.png)

*What each policy does: paths of the agent and the objects over the last 1,000 of 10,000 training
steps (one seed).*

## Method

At every training step, a policy picks the next five actions, the simulator runs them, and the world
model takes one gradient step on data drawn from the whole run so far. We compare five policies:

| Policy | Config name | How it picks actions |
|---|---|---|
| Prediction error | `prederror` | plans to where a learned estimate of the world model's error is highest |
| Disagreement | `disagree` | plans to where an ensemble of predictors disagrees most ([Plan2Explore](https://arxiv.org/abs/2005.05960)) |
| Novelty | `novelty` | plans to latent states far from those already seen ([APT](https://arxiv.org/abs/2103.04551)) |
| Contact heuristic | `contact` | scripted: picks a push, moves behind the block and pushes it |
| Random | `random` | draws random actions |

The three curiosity policies plan with the cross-entropy method (CEM), after a warm-up of 100 steps
of the contact heuristic. The report uses three environments: `square` (one block), `square_circle`
(two blocks) and `square_teleport` (a block pushed onto a marker jumps across the arena).

## Results

![Planning success of each policy over training](assets/planning_success.png)

*Share of held-out goals that the trained model reaches with model-predictive control (MPC): 150 per
environment, and in (d) the 50 that need the teleport. Mean of three seeds, the range shaded. A goal
is a target pose for the blocks and the agent, one that a planner using the true simulator can reach
within 25 actions ("oracle goals"). Top: an example of each task, the goal outlined in orange.*

- Novelty and disagreement improve planning in `square` and `square_teleport`. On the goals that
  need the teleport (d), all three curiosity policies end above the contact heuristic, novelty by
  the most.
- The contact heuristic remains the best policy in `square` and `square_circle`.
- Prediction error helps little elsewhere, and training on random actions makes the model worse.

[EXPERIMENTS.md](EXPERIMENTS.md) has the numbers, and every experiment that the report leaves out.

## Installation

You need Linux, conda and an NVIDIA GPU that PyTorch 2.3 (CUDA 12.1) supports, which excludes the
RTX 50 series and the B200. We used L40S, A100 and H200 cards, with 16 CPUs and 96 GB of memory per
run.

```bash
git clone https://github.com/stevolopolis/curiosity.git
cd curiosity
conda env create -f environment.yaml
conda activate ts
```

### Pretrained world model

Training starts from the PushObj model released with
[AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa). From [its release
folder](https://drive.google.com/drive/folders/11IVDIrVDU6W47txR_ku1RkhRUj9F4ybs?usp=sharing),
download only `pushobj_shape_shift` (400 MB) and place it like this:

```
checkpoints/pushobj_shape_shift/hydra.yaml
checkpoints/pushobj_shape_shift/checkpoints/model_latest.pth
```

- You need no dataset: the environments and their goals are in `conf/online/environment/`.
- The first run needs internet access. The model loader also fetches DINOv2 through Torch Hub,
  although this model does not use it.

## Quick start

Train the world model for 2,000 steps on data from one policy, then score its checkpoints on 150
goals. Run from the repo root, on a GPU:

```bash
POLICY=contact  # or prederror, disagree, novelty, random
RUN=eval_outputs/online/quickstart/$POLICY-square_seed0
export WANDB_MODE=disabled  # remove this line to log to your Weights & Biases account

# 1. explore and train; saves a checkpoint every 500 steps
python online_train.py +experiment=report policy=$POLICY environment=square seed=0 \
  steps=2000 eval.every=500 wandb.group=quickstart \
  ckpt_base_path=$PWD/checkpoints/pushobj_shape_shift

# 2. score every checkpoint with MPC, then print the table of successes per step
python online_eval.py run_dir=$RUN step=watch goal_set=oracle_short variant=oracle-short-goals

# 3. render the exploration as a video
python analysis/readout.py video $POLICY.mp4 $RUN --chart contact
```

- A run's folder holds its checkpoints, its trajectory and its scores, here in
  `success/oracle-short-goals/`.
- Step 2 can also run beside step 1, to score each checkpoint as it is saved. Start it once training
  has begun, in a second shell with the same three variables. Both fit on one 48 GB GPU.
- To repeat a run, change `seed` or `wandb.group`, or delete its folder first.
- The warning that the `point_maze` environments are unavailable is harmless.

## Reproducing the report

[REPRODUCE.md](REPRODUCE.md) has the commands behind every figure and table. The main comparison is
45 runs of 10,000 steps (5 policies, 3 environments, 3 seeds). Our run logs and trained checkpoints
are not included, so train the runs first.

## Repository structure

| Path | Contents |
|---|---|
| `online_train.py`, `online_eval.py` | explore and train; score the checkpoints |
| `online/` | the policies (`explorers/`), environments, data stream, model updates and run logs |
| `conf/online/` | configs: policies, environments and their goals, experiments |
| `planning/`, `models/`, `env/` | the planners, the world model and the simulators |
| `analysis/`, `launch/` | figures, videos and tables; the Slurm script for the report's runs |
| `tests/` | CPU tests: `python -m pytest tests` |
| `plan.py`, `train.py`, `datasets/` | AdaJEPA's offline evaluation, training and data loaders |

More documentation:

- [REPRODUCE.md](REPRODUCE.md): the report's figures and tables, with their commands.
- [EXPERIMENTS.md](EXPERIMENTS.md): every experiment, by the question it answers.
- [docs/environments.md](docs/environments.md): the environments, and how to add one.
- [AGENTS.md](AGENTS.md): how the code works, and how to contribute.

## Acknowledgements

This repo is a fork of [AdaJEPA](https://github.com/agentic-learning-ai-lab/adajepa)
([paper](https://arxiv.org/abs/2606.32026)), which builds on
[temporal-straightening](https://github.com/agentic-learning-ai-lab/temporal-straightening) and
[DINO-WM](https://github.com/gaoyuezhou/dino_wm). We thank their authors for the code and the
released models.

## License

[MIT](LICENSE).