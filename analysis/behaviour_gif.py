"""An animated grid of how each arm plays: a tile per run, 4 per row, each playing the first
FRAMES env steps of the run's video clip that ends at env step <env_step>, every STRIDE-th frame.

With `stream` in place of <env_step>, each run's whole stream plays instead, from its
consecutive clips, one shown frame per STREAM_STRIDE env steps (5: one step) at 10 steps a
second, the tiles in argument order, up to COLS per row (4; contact first, to put it on the
left), each with a last line, `step k` (k = ceil(env step / FRAMESKIP)). A run given as
<run dir>@<first> plays from step first + 1 instead, first a multiple of 200 (the clips' 1000
env steps), so a run can fill a row early and a row late. STEPS=<k> plays each run's k steps
from there alone (its first k without @), for runs still training: k a multiple of 200, and
every run's clips up to it written. STREAM_FRAME_MS sets the ms per shown frame.

Each tile is labelled with the arm and where its actions come from: (cem) planned with the live
world model, (heuristic) a scripted rule. A run whose policy has a contact warm-up
(policy.warmup in its .hydra/config.yaml) plays contact for its first warmup steps, labelled as
such: contact (heuristic). A run given as <run dir>=<title> gets the title as a first line,
naming the run when the arm does not.
The arm is the run dir's name up to its first '-' (<policy>-<scenario>[-<label>]).

usage: python behaviour_gif.py <out gif> <env_step | stream> <run dir>[@<first>][=<title>] [...]
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image

FRAMES, STRIDE, SCALE, COLORS = 400, 2, 0.4, 64
COLS = int(os.environ.get("COLS", 4))  # tiles per row
FRAME_MS = 400  # per shown frame: in clip mode, half the clip's 10 fps (2 env steps a frame)
CLIP = 1000  # env steps per clip
STREAM_STRIDE = int(os.environ.get("STREAM_STRIDE", 5))  # env steps per shown stream frame
STREAM_FRAME_MS = int(os.environ.get("STREAM_FRAME_MS", 20 * STREAM_STRIDE))  # 10 steps a second
STEPS = int(os.environ.get("STEPS", 0))  # stream mode: STEPS steps from each run's first (0: all)
FRAMESKIP = 5
NAMES = {"infogain": "info gain"}
SOURCE = {"random": "heuristic", "contact": "heuristic", "goal": "cem", "prederror": "cem",
          "disagree": "cem", "disagree_pred": "cem", "progress": "cem", "empowerment": "cem",
          "infogain": "cem", "novelty": "cem"}


def _labels(run, arm, steps):
    """The tile's label at each of the env steps: the arm and its action source."""
    label = f"{NAMES.get(arm, arm)} ({SOURCE[arm]})"
    config = yaml.safe_load(open(Path(run) / ".hydra" / "config.yaml"))
    warmup = config["policy"].get("warmup", 0)  # steps of contact play first
    return ["contact (heuristic)" if -(-e // FRAMESKIP) <= warmup else label for e in steps]


def _tile(img, label, step=None, title=None):
    """The frame scaled, under its title when given, its label, and its step on a last line
    when given."""
    img = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_AREA)
    lines = [(title, 0.45, (11, 11, 11))] if title else []
    lines += [(label, 0.45 if title else 0.5, (11, 11, 11))]
    lines += [(f"step {step}", 0.45, (82, 81, 78))] if step is not None else []
    extra = 18 * (len(lines) - 1)  # room for the lines past the first
    img = np.concatenate([np.full((extra, img.shape[1], 3), 255, np.uint8), img])
    img[: 22 + extra] = 255  # the lines over the clip's header
    for i, (text, size, color) in enumerate(lines):
        cv2.putText(img, text, (4, 16 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, size, color, 1,
                    cv2.LINE_AA)
    return img


def _arm(run):
    """The policy: the run dir's name up to its first '-'."""
    return Path(run).name.split("-")[0]


def _tiles(run, env_step):
    cap = cv2.VideoCapture(str(Path(run) / "video" / f"env_step{env_step}.mp4"))
    arm = _arm(run)
    labels = _labels(run, arm, range(env_step - CLIP + 1, env_step - CLIP + 1 + FRAMES))
    tiles = []
    for i in range(FRAMES):
        ok, img = cap.read()
        if i % STRIDE:
            continue
        tiles.append(_tile(img, labels[i]))
    return tiles


def _stream_tiles(run, title=None, first=0):
    """The run's stream from step first + 1, its clips in order, every STREAM_STRIDE-th env step."""
    if first < 0 or first * FRAMESKIP % CLIP:
        raise ValueError(f"{run}@{first}: the first step must start a clip (0, 200, 400, ...)")
    clips = sorted((Path(run) / "video").glob("env_step*.mp4"), key=lambda p: int(p.stem[8:]))
    clips = [c for c in clips if int(c.stem[8:]) > first * FRAMESKIP]  # keep the clips after first
    clips = [c for c in clips if not STEPS or int(c.stem[8:]) <= (first + STEPS) * FRAMESKIP]
    arm = _arm(run)
    end = int(clips[-1].stem[8:])
    labels = _labels(run, arm, range(1, end + 1))
    tiles, env_step = [], first * FRAMESKIP
    for clip in clips:
        cap = cv2.VideoCapture(str(clip))
        ok, img = cap.read()
        while ok:
            env_step += 1
            if env_step % STREAM_STRIDE == 0:
                step = -(-env_step // FRAMESKIP)
                tiles.append(_tile(img, labels[env_step - 1], step, title))
            ok, img = cap.read()
        if env_step != int(clip.stem[8:]):
            raise ValueError(f"{clip} ends at env step {env_step}: the clips are not consecutive")
    return tiles


out, mode = sys.argv[1], sys.argv[2]
if mode == "stream":
    args = [arg.partition("=") for arg in sys.argv[3:]]
    args = [(*run.partition("@")[::2], title) for run, _, title in args]  # split off first steps
    runs = [_stream_tiles(run, title or None, int(first or 0)) for run, first, title in args]
    if len({len(tiles) for tiles in runs}) > 1:  # zip would cut every stream to the shortest
        raise ValueError(f"streams differ in length: {[len(tiles) for tiles in runs]} frames")
    cols, ms = min(len(runs), COLS), STREAM_FRAME_MS
else:
    runs, cols, ms = [_tiles(run, int(mode)) for run in sys.argv[3:]], COLS, FRAME_MS
frames = []
for tiles in zip(*runs):
    tiles = list(tiles) + [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
    rows = [np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)]
    grid = np.concatenate(rows)
    frames.append(Image.fromarray(grid[..., ::-1]).quantize(COLORS, Image.Quantize.MEDIANCUT))
frames[0].save(out, save_all=True, append_images=frames[1:], duration=ms, loop=0,
               optimize=True)
