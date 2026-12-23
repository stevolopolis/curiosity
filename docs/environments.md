# Environments

An environment is a simulated world, the goals the trained model is scored on, and the held-out play
that measures its prediction error. It is one yaml file, `conf/online/environment/<name>.yaml`, with
its goal and held-out files beside it in JSON. All of them are square arenas in which a round agent
pushes blocks, built on Push-T.

| Name | World | Used in |
|---|---|---|
| `square` | one square block | the report |
| `square_circle` | a square and a circle | the report |
| `square_teleport` | a square, and a marker that moves it across the arena | the report |
| `square_rotated_control` | a square; in the right half, the agent's actions are rotated | [EXPERIMENTS.md](../EXPERIMENTS.md) |
| `square_growing` | a square that grows a triangle at 25%, 50% and 75% of the run | [EXPERIMENTS.md](../EXPERIMENTS.md) |
| `square_circle_kick` | a square, and a circle that sometimes shoots off when touched | [EXPERIMENTS.md](../EXPERIMENTS.md) |
| `square_circle_triangle` | a square, and a circle that turns into a triangle halfway | [EXPERIMENTS.md](../EXPERIMENTS.md) |

## The yaml file

```yaml
name: square
setup:                        # the world at step 0
  objects: [{shape: square}]  # one entry per block: square, T, circle, ...
curriculum: []                # changes to the world during the run
collector: contact            # the scripted policy that collects the goals and held-out segments
recipe: {warmup: 50, pair_steps: 25}  # how it collects them, in env steps
goals: square.goals.json      # (start, goal) pairs: train and eval
heldout: square.heldout.json  # held-out segments: a start state and actions
oracle_short_goals: square.oracle_short.goals.json  # eval pairs an oracle reaches in 25 env steps
oracle_long_goals: square.oracle_long.goals.json    # the same, in 80 env steps
```

The two oracle files are optional. `square` itself has no `recipe`, as its contact goals come from
AdaJEPA's release. Distances are in pixels of the 512 x 512 arena. An env step is one agent action;
a training step is five of them.

### Changes during a run: `curriculum`

Each change is `{at: <fraction of the run>, change: <type>, object: <index>, ...}`. The world
between two changes is a *stage*; `[]` gives one stage. A change applies in place, without a reset.

- `grow` (with a `seed`): attach an equilateral triangle to one of the block's outer edges, which
  the seed picks. The triangle becomes part of the same body.
- `reshape` (with a `shape`): rebuild the block as that shape, at angle 0, keeping its position and
  velocity.

If the new shape crosses a wall or sinks into another object, it is shifted out, and so is an agent
caught inside it. The run's log records the change and every shift.

### Special dynamics: `setup`

- **Kick**, on an object: `kick: {p: 0.1, distance: 80}`. At each env step after one in which the
  agent touched the object, the object moves `distance` in a random direction with probability `p`.
- **Teleport**: `teleport: {marker: [x, y], to: [x, y]}`. The marker is a green 30 x 30 square on
  the floor. A block that overlaps it at the start of an env step moves to `to`, and the agent moves
  by the same vector.
- **Rotated control**: `rotated_control: {x: 255.5, amplitude: 60}`. While the agent is right of
  `x`, its action turns by `amplitude * sin(4 * phi)` degrees, where `phi` is the first block's
  angle. Nothing marks the region in the image, and it cannot be combined with a teleport.

## States and success

A state is a list of numbers: the agent's x and y; x, y and angle for each object; then the agent's
velocity. That is 7 numbers for one object and 10 for two.

A goal is reached when, for every object, both hold:

- **Position:** the agent's and the object's offsets from their goal positions, taken together as
  one 4-dimensional distance, are under 20 px.
- **Angle:** the object is within 20 degrees of its goal angle, up to the shape's symmetry: a square
  turned by 90 degrees matches, and a circle's angle is ignored.

The rule is `eval_state` in `env/pusht/pusht_wrapper.py`. It also returns a log margin,
`log(max(distance / 20 px, angle / 20 degrees))` over the objects, which is negative exactly when
the goal is reached and otherwise measures how far the miss was.

## Goal and held-out files

Each file has one entry per stage:

| File | Contents of `{"stages": [...]}` |
|---|---|
| `<name>.goals.json` | `{"train": [pair, ...], "eval": [pair, ...]}`, a pair being `{"start": state, "goal": state}` |
| `<name>.heldout.json`, `<name>.oracle.heldout.json` | `{"segments": [{"start": state, "actions": [[x, y], ...]}, ...]}` |
| `<name>.oracle_short.goals.json`, `<name>.oracle_long.goals.json` | `{"eval": [pair, ...], "eval_tags": [tag, ...]}` |

- **Contact goals** (`goals`) come from the scripted contact policy, so they favour a model trained
  on contact play. The train pairs serve as targets for goal-directed policies; the eval pairs are
  the default goals of `online_eval.py`.
- **Oracle goals** are drawn at random and kept when a planner that uses the simulator itself
  reaches them. No policy collected them, and the report scores on the short set
  (`goal_set=oracle_short`).
- A tag says which objects the pair moves (`moved`), whether it needs the teleport (`teleport`) and,
  with rotated control, its side of the arena (`half`).

## Adding an environment

1. Write `conf/online/environment/<name>.yaml` as above.
2. Collect the contact goals and the held-out segments, on CPU:

   ```bash
   python -m online.collect <name> conf/online/environment/<name>
   ```

3. Collect the oracle goals, on a machine with many CPU cores. Repeat with `--set oracle_long` for
   the long set, if you want it:

   ```bash
   python -m online.collect_oracle_goals <name> --set oracle_short \
     --ckpt-base-path checkpoints/pushobj_shape_shift
   ```

   Of the checkpoint, it reads the config alone. `--kind` and `--parts` split the work over several
   jobs. The docstring of `online/collect_oracle_goals.py` has the sampling recipe.
4. Collect the held-out segments that the report's configs read, `<name>.oracle.heldout.json`. The
   oracle planner plays them, not the contact policy:

   ```bash
   python -m online.collect_oracle_hanqi <name> --ckpt-base-path checkpoints/pushobj_shape_shift
   ```

5. Name the files of steps 2 and 3 in the yaml, then run `python -m pytest tests`, which checks
   every environment.

`validate` in `online/environment.py` makes these checks, also at the start of every run. Each stage
needs:

- at least 1 train pair if the run sets a target in it (pairs repeat when it needs more), 150 eval
  pairs and 100 held-out segments. With fewer eval pairs, the noise of the score hides the
  differences between policies;
- valid states: every object inside the walls, and no two bodies more than 5 px into each other;
- no pair whose start already meets its goal, and no state shared by the train and eval pairs;
- in the oracle files, a tag per pair and a fixed split. In the short set, each pair moves one
  object, and the pairs split evenly over the objects. In the long set of a world with several
  objects, 25 pairs move all of them, and the rest split evenly over the other combinations.
