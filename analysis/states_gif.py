"""An animated grid of online runs' streams, redrawn from stream.jsonl's states with the goal
hidden: the agent and the block alone. The model's own frames also show the env's fixed goal
marker (with_target), which an exploration arm never plans toward.

A tile per run, side by side in argument order (contact first, to put it on the left). Each
shows one frame per STRIDE steps (32 by default: a 64000-step stream in 2000 frames) at FRAME_MS
ms a frame (100: 10 frames a second), up to the shortest run's last step. A tile is labelled with
the run's title (its arm, or <run dir>=<title>), where its actions come from (SOURCES: cem,
planned with the live world model; heuristic, a scripted rule; random draws; contact during a
policy's warm-up, from policy.warmup), and the step. A run without a complete stream.jsonl
line yet is left out. behaviour_gif.py plays the run's video clips instead, which draw
the task's goal in.

Each env state is set (PushTEnv._set_state, one physics substep) and rendered. Runs on a node
with libGL, which cv2 needs.

usage: python states_gif.py <out gif> <run dir>[=<title>] [...]
"""

import json
import os
import sys
from pathlib import Path

import cv2
import gym
import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root, for env
import env  # noqa: E402,F401  registers the gym ids

STRIDE = int(os.environ.get("STRIDE", 32))  # steps per shown frame
FRAME_MS = int(os.environ.get("FRAME_MS", 100))  # ms per shown frame
HEADER, COLORS = 34, 64  # px of text above each frame; the GIF's palette size
SOURCES = {"contact": "heuristic", "random": "random", "random_hanqi": "random"}  # else cem
INK = (11, 11, 11)


def _config(run):
    with open(run / ".hydra" / "config.yaml") as f:
        return yaml.safe_load(f)


def _states(run):
    """The stream's env states in order: each target's after its first, which is the last one's
    end (the first target's start kept). A partial last line, from a run still training, is
    left out."""
    states, row = [], None
    with open(run / "stream.jsonl") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                break
            states += row["states"] if not states else row["states"][1:]
    return states, row and row["shape"]


def _env(run, shape):
    """The run's env, as online_train.py makes it, with the goal drawn white on white."""
    with open(run / "hydra.yaml") as f:
        model_cfg = yaml.safe_load(f)
    e = gym.make(model_cfg["env"]["name"], *model_cfg["env"]["args"], **model_cfg["env"]["kwargs"])
    e = e.unwrapped
    e.update_env({"shape": shape, "goal_color": "White"})
    e.reset()
    return e, model_cfg["frameskip"]


def _tile(e, state, lines):
    e._set_state(np.asarray(state))
    img = e._render_frame("rgb_array")
    head = np.full((HEADER, img.shape[1], 3), 255, np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(head, text, (4, 14 + 15 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, INK, 1,
                    cv2.LINE_AA)
    return np.concatenate([head, img])


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    out, args = argv[0], argv[1:]
    runs = []
    for a in args:
        run = Path(a.split("=", 1)[0])
        cfg = _config(run)
        arm = cfg["policy"]["name"]
        title = a.split("=", 1)[1] if "=" in a else arm
        states, shape = _states(run)
        if not states:
            print(f"{run}: no complete stream.jsonl line yet, left out", file=sys.stderr)
            continue
        e, frameskip = _env(run, shape)
        source = SOURCES.get(arm, "cem")
        runs.append((title, source, cfg["policy"].get("warmup", 0), states, e, frameskip))
    if not runs:
        sys.exit("no run has a complete stream.jsonl line yet")
    last = min((len(states) - 1) // frameskip for _, _, _, states, _, frameskip in runs)
    frames = []
    for step in range(0, last + 1, STRIDE):
        tiles = []
        for title, source, warmup, states, e, frameskip in runs:
            how = "contact (heuristic)" if step < warmup else source
            tiles.append(_tile(e, states[step * frameskip], [f"{title}: {how}", f"step {step}"]))
        row = Image.fromarray(np.concatenate(tiles, axis=1))
        frames.append(row.quantize(colors=COLORS, method=Image.Quantize.FASTOCTREE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=FRAME_MS, loop=0)
    print(f"{out}: {len(frames)} frames, steps 0-{last} every {STRIDE}")


if __name__ == "__main__":
    main(sys.argv[1:])
