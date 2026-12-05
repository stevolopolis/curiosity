"""A video of how runs or evals play, from their trajectories (online/trajectory.py's tables,
read by its load): a column per argument, in argument order, a frame per env step.

A column is a run dir (its training: trajectory/, or stream.jsonl without one) or an eval
(<run dir>/success/step<k>.trajectory.npz); the columns are all runs or all evals.
- Runs play their loop steps in sync, --steps <first>-<last> (default: the steps every run has).
  Frame (L, j) shows row L's states[j], the env before the step's j-th action.
- Evals play their episodes (the goals) back to back in sync, each for the eval's replans (R,
  the most any row's step reaches): frames 0..R * frameskip, frame s showing state s; a column
  whose rows stop early (its goal reached) holds its last row's end.
A state is drawn in the env of its row's stage: the bodies placed without a physics step, so
without contact points, and the env's fixed target hidden.

The frame, top down:
- the header: the env, the loop step or the eval's checkpoint and goal, the env step;
- each column's title: <policy>, seed <s>; with --goal, <policy> (<reached> / <episodes>) over
  the episodes so far, the seed on the right. <run dir>=<title> puts the title for the policy;
- the env: with --cem two panels, the row's CEM candidates (its cem_* fields) drawn in ascending
  score rank over the frame, coloured by their percentile in the call: their end dots, then their
  paths through the model steps' ends; each panel with the plan's marks (the executed model step
  thick, the rest thin, a ring at its end). A row CEM did not plan shows the agent's path over
  the next frameskip ** 2 env steps instead, drawn as a plan, labelled in a column that planned
  elsewhere. Without --cem, one panel: the env;
- with --goal, the goal in each panel (online/video.py's orange outlines and agent ring), and a
  green border from the end of the episode's first row that reached it to the episode's end;
- a red border for KICK_STEPS env steps after each kick (a run's kicks);
- the chart, with a cursor at the frame: --chart contact (runs), per object, the share of env
  steps the agent touches it over the trailing --window loop steps; --chart distance (evals),
  the distance to the goal over the episode: the agent's and each object's (x, y), px, on one
  plot, and each object's angle but a circle's, degrees, shortest arc, on another, its range
  the angles' over the columns, padded; each plot's scale the episode's, shared by the columns;
- a legend.

The output follows the extension: .mp4 (H.264, CRF 28, yuv420p) or .gif, FPS frames a second.
--part <k>/<n> writes the k-th of n near-equal frame ranges alone, for parallel jobs; ffmpeg's
concat demuxer joins the parts' MP4s.

usage (repo root, ts env): python analysis/behaviour_video.py <out .mp4|.gif>
  <run dir | eval .npz>[=<title>] [...] [--goal] [--cem] [--chart contact|distance]
  [--steps <first>-<last>] [--window <loop steps>] [--part <k>/<n>]
"""

import argparse
import sys
from pathlib import Path

import cv2
import gym
import imageio
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the repo root, for env and online
import env  # noqa: E402,F401  registers the gym ids
from analysis.behaviour import AXIS, CATEGORICAL, GRID  # noqa: E402
from analysis.suite_figures import ORDER  # noqa: E402
from env.pusht import pusht_env  # noqa: E402
from online.environment import stage_world  # noqa: E402
from online.trajectory import load  # noqa: E402
from online.video import AGENT_RADIUS, ORANGE, WINDOW, block_polygons  # noqa: E402

FPS, CRF, COLORS = 25, 28, 64  # frames a second; the MP4's quality; the GIF's palette size
SIZE = 320  # px, a panel's side and a chart's width
HEADER, TITLE, LEGEND = 26, 24, 58  # px, the strips' heights (the legend's least)
LEFT, RIGHT, TOP, BOTTOM, GAP = 34, 14, 20, 22, 26  # px, a chart's margins; GAP between plots
PW = SIZE - LEFT - RIGHT  # px, a plot's width
CHART_PH = {1: 98, 2: 70}  # px, a contact plot's height by the env's object count
PH_DIST, PH_ANGLE = 80, 44  # px, the distance and angle plots' heights
INK, MUTED, HALO = (11, 11, 11), (82, 81, 78), (255, 255, 255)
GREEN, RED, BORDER = (0, 160, 60), (220, 30, 30), 4  # the reached goal's, a kick's border; px
LINES = {"agent": "#2a78d6", 0: "#e34948", 1: "#6250d6"}  # the distance lines, by object
RAMP = np.array([[253, 226, 207], [248, 172, 128], [244, 114, 48], [196, 74, 14],
                 [122, 40, 4]], np.float64)  # the candidates' one-hue ramp, light to dark (RGB)
RADIUS, OPACITY = 2.0 * SIZE / 448, 0.85  # px, a dot's radius; its opacity at its centre
LINE_OPACITY = 0.25  # a candidate path's opacity, a 1-px AA line
KICK_STEPS = 25  # env steps a kick's border shows
PATH_LINE = "path: the candidate's path at model-step ends, same colour scale"
EXECUTED_LINE = "no CEM call (contact, a warm-up): the executed path of the next 25 env steps"
NO_CALL = "no CEM call yet: executed path"


def _rgb(hex_):
    return tuple(int(hex_[i : i + 2], 16) for i in (1, 3, 5))


def _text(img, s, y, size=0.5, colour=INK, x=6):
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def _text_w(s, size):
    return cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, size, 1)[0][0]


def _box(img, y0, x0, h, w, colour, width=BORDER):
    """A border width px thick inside the box (y0, x0, h, w)."""
    img[y0 : y0 + width, x0 : x0 + w] = colour
    img[y0 + h - width : y0 + h, x0 : x0 + w] = colour
    img[y0 : y0 + h, x0 : x0 + width] = colour
    img[y0 : y0 + h, x0 + w - width : x0 + w] = colour


def _ramp(t):
    """RAMP's colour (..., 3) at t in [0, 1]."""
    pos = np.clip(t, 0, 1) * (len(RAMP) - 1)
    i = np.minimum(pos.astype(int), len(RAMP) - 2)
    f = (pos - i)[..., None]
    return RAMP[i] * (1 - f) + RAMP[i + 1] * f


def _stamp():
    """A dot's coverage (k, k) in [0, 1], centred on the middle pixel: a disc drawn with
    cv2.LINE_AA at 8x and area-averaged down (cv2's AA disc at r ~ 2 px is lopsided)."""
    k = 2 * int(np.ceil(RADIUS)) + 3
    img = np.zeros((8 * k, 8 * k), np.uint8)
    c = int(round((8 * k / 2 - 0.5) * 16))
    cv2.circle(img, (c, c), int(round(RADIUS * 8 * 16)), 255, -1, cv2.LINE_AA, 4)
    return cv2.resize(img / 255.0, (k, k), interpolation=cv2.INTER_AREA)


def _layer(pos, score, agent, kind):
    """A CEM call's candidates (pos (iters, samples, T, 2) px, score (iters, samples)) as a layer
    (SIZE, SIZE, 4) for the frame: colour, then transmittance. In ascending score rank, ties by
    index, so the best lie on top; each coloured by its percentile in the call. dots: a dot at
    each candidate's end; paths: a polyline from the agent through each model step's end. A
    candidate wholly off the panel, or not finite, is skipped: the eval plans without the arena
    clip, so its candidates can land far outside."""
    r = (rankdata(score.ravel()) / score.size).ravel()
    order = np.argsort(r, kind="stable")
    colours = np.c_[_ramp(r[order]), np.zeros(len(order))]
    ends = pos.reshape(-1, *pos.shape[-2:]).astype(np.float64)[order]
    finite = np.isfinite(ends).all((1, 2))
    if kind == "paths":
        ends = np.concatenate([np.broadcast_to(agent, (len(ends), 1, 2)), ends], 1)
    with np.errstate(invalid="ignore"):
        pts = np.round(ends * (SIZE / WINDOW)).astype(np.int32)
    img = np.zeros((SIZE, SIZE, 4))
    img[..., 3] = 1
    if kind == "dots":
        stamp = _stamp()
        h = len(stamp) // 2
        for (x, y), c, ok in zip(pts[:, -1], colours, finite):
            y0, y1 = max(y - h, 0), min(y + h + 1, SIZE)
            x0, x1 = max(x - h, 0), min(x + h + 1, SIZE)
            if ok and y1 > y0 and x1 > x0:
                a = OPACITY * stamp[y0 - y + h : y1 - y + h, x0 - x + h : x1 - x + h, None]
                img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - a) + c * a
        return img
    for p, c, ok in zip(pts, colours, finite):
        x0, y0 = np.maximum(p.min(0) - 2, 0)
        x1, y1 = np.minimum(p.max(0) + 3, SIZE)
        if ok and y1 > y0 and x1 > x0:
            mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.polylines(mask, [(p - (x0, y0)).astype(np.int32)], False, 255, 1, cv2.LINE_AA)
            ys, xs = np.nonzero(mask)
            a = LINE_OPACITY * mask[ys, xs, None] / 255.0
            ys, xs = ys + y0, xs + x0
            img[ys, xs] = img[ys, xs] * (1 - a) + c * a
    return img


def _draw_plan(img, path, agent):
    """A plan's path (frameskip ** 2, 2) px from the agent: its first model step (the executed
    one) thick, the rest thin, a ring at its end; each over a white halo."""
    pts = np.concatenate([agent[None], path]).astype(np.float64)
    pts = np.round(pts * (SIZE / WINDOW)).astype(np.int32)
    for width, colour in ((5, HALO), (2, INK)):
        cv2.polylines(img, [pts[5:]], False, colour, max(1, width - 2), cv2.LINE_AA)
        cv2.polylines(img, [pts[:6]], False, colour, width + 1, cv2.LINE_AA)
    end = tuple(int(v) for v in pts[-1])
    cv2.circle(img, end, 7, HALO, 4, cv2.LINE_AA)
    cv2.circle(img, end, 7, INK, 2, cv2.LINE_AA)
    return img


def _goal_shapes(world, goal):
    """online/video.py's goal at SIZE, 1/16 px: the objects' outlines at their goal poses and
    the agent's ring (centre, radius)."""
    polygons = []
    for i, obj in enumerate(world["objects"]):
        x, y, angle = goal[2 + 3 * i : 5 + 3 * i]
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, s], [-s, c]])  # row vectors: v @ rot = R(angle) v
        polygons += [p @ rot + (x, y) for p in block_polygons(obj)]
    px = SIZE / WINDOW * 16
    ring = tuple(int(v) for v in np.round(np.asarray(goal[:2]) * px))
    return [np.round(p * px).astype(np.int32) for p in polygons], (ring, round(AGENT_RADIUS * px))


def _draw_goal(img, shapes):
    """The goal in video.py's orange, 2 px, over a white halo (legible over the candidates)."""
    polygons, (centre, radius) = shapes
    for colour, width in ((HALO, 4), (ORANGE, 2)):
        cv2.polylines(img, polygons, True, colour, width, cv2.LINE_AA, 4)
        cv2.circle(img, centre, radius, colour, width, cv2.LINE_AA, 4)
    return img


def _panel(frame, layer, path, agent, goal):
    """The frame under the layer (none: as it is), the agent's pixels back on top (the only
    blue), the goal (none: not drawn), then a plan's marks."""
    img = frame.copy()
    if layer is not None:
        img = np.round(frame * layer[..., 3:] + layer[..., :3]).astype(np.uint8)
        f = frame.astype(int)
        blue = (f[..., 2] - f[..., 0] > 50) & (f[..., 2] - f[..., 1] > 30)
        img[blue] = frame[blue]
    if goal is not None:
        _draw_goal(img, goal)
    return img if path is None else _draw_plan(img, path, agent)


class _Plot:
    """One plot of a chart: its area at rows y0..y0 + ph, x from xs[0] to xs[1] over PW px, y
    from ys[0] to ys[1]."""

    def __init__(self, y0, ph, xs, ys):
        self.y0, self.ph, self.xs, self.ys = y0, ph, xs, ys

    def px(self, x):
        x = np.asarray(x, np.float64)
        return LEFT + (x - self.xs[0]) / (self.xs[1] - self.xs[0]) * (PW - 1)

    def col(self, x):
        return int(np.floor(self.px(x) + 0.5))

    def py(self, v):
        lo, hi = self.ys
        return self.y0 + (1 - (np.clip(v, lo, hi) - lo) / (hi - lo)) * (self.ph - 1)

    def axes(self, img, label, yticks):
        """The label above the plot, gridlines at the y ticks (the axis at the first), their
        labels."""
        _text(img, label, self.y0 - 7, 0.38, MUTED)
        for v in yticks:
            y = int(np.floor(self.py(v) + 0.5))
            img[y, LEFT : LEFT + PW] = _rgb(AXIS if v == yticks[0] else GRID)
            s = f"{v:g}"
            _text(img, s, y + 4, 0.34, MUTED, LEFT - 5 - _text_w(s, 0.34))

    def xticks(self, img, ticks):
        y = self.y0 + self.ph
        for t in ticks:
            x, s = self.col(t), str(t)
            img[y : y + 3, x] = _rgb(AXIS)
            _text(img, s, y + 15, 0.34, MUTED, min(round(x - _text_w(s, 0.34) / 2),
                                                   SIZE - _text_w(s, 0.34) - 2))

    def line(self, img, x, v, colour):
        ok = np.isfinite(v)
        pts = np.stack([self.px(np.asarray(x)[ok]), self.py(v[ok])], -1)
        cv2.polylines(img, [np.round(pts * 16).astype(np.int32)], False, colour, 2,
                      cv2.LINE_AA, 4)

    def cursor(self, img, x, x0):
        """A 1-px ink column at x across the plot area, the chart's 0 at img's column x0."""
        img[self.y0 : self.y0 + self.ph, x0 + self.col(x)] = INK


class _Column:
    """An argument: its trajectory table, its run's config and an env to draw its states."""

    def __init__(self, arg):
        path, _, title = arg.partition("=")
        path = Path(path)
        self.eval = path.is_file()  # an eval's .npz, else a run dir
        run = path.parents[1] if self.eval else path
        self.t = load(path)
        self.fs = self.t["actions"].shape[1]
        cfg = OmegaConf.load(run / ".hydra" / "config.yaml")
        self.env_cfg, self.policy, self.seed = cfg.environment, cfg.policy.name, cfg.seed
        self.resets = cfg.get("reset") == "per_task"  # each episode restarts the env
        self.title = title or self.policy
        self.checkpoint = path.name.split(".")[0][len("step"):] if self.eval else None
        n = len(self.t["step"])
        self.planned = self.t.get("planned", np.zeros(n, bool))
        self.cem = np.cumsum(self.planned) - 1  # row i's cem_* index, where planned
        ep, reached = self.t["episode"], self.t["reached"]
        self.episodes = np.unique(ep)
        won = np.array([reached[ep == e].any() for e in self.episodes])
        self.wins = np.concatenate([[0], np.cumsum(won)])  # episodes reached before each one
        self.before = np.zeros(n, bool)  # a row of its episode reached the goal before it
        for i in range(1, n):
            self.before[i] = ep[i] == ep[i - 1] and (self.before[i - 1] or reached[i - 1])
        kicks = self.t["kicks"] if "kicks" in self.t else np.zeros((n, self.fs, 1, 2))
        self.kicks = np.concatenate([[0], np.cumsum((kicks != 0).any((2, 3)).ravel())])
        self.goal = (None, None)  # the episode whose goal shapes are kept, and the shapes
        model_cfg = OmegaConf.load(run / "hydra.yaml")
        self.env = gym.make(model_cfg.env.name, *model_cfg.env.args,
                            **model_cfg.env.kwargs).unwrapped
        self.env.render_size = SIZE
        self.stage, self.world = None, None

    def render(self, i, state):
        """state drawn in row i's world: the env of its stage (built at the first row of it), the
        bodies placed, no physics step, so no contact points; the env's fixed target hidden."""
        stage = int(self.t["stage"][i])
        env = self.env
        if stage != self.stage:
            self.stage, self.world = stage, stage_world(self.env_cfg, stage)
            env.update_env({**self.world, "goal_color": "White"})  # hide the fixed target
            env.prepare(int(self.t["seed"][i]), self.t["start"][i])
        env.agent.position = tuple(state[:2].tolist())
        env.space.reindex_shapes_for_body(env.agent)
        for k, block in enumerate(env.blocks):  # as _set_state orders it: the angle first
            block.angle = float(state[4 + 3 * k])
            block.position = tuple(state[2 + 3 * k : 4 + 3 * k].tolist())
            env.space.reindex_shapes_for_body(block)
        init = pusht_env.DrawOptions.__init__

        def shapes_only(options, surface):  # draw no collision points: they are stale here
            init(options, surface)
            options.flags = options.DRAW_SHAPES | options.DRAW_CONSTRAINTS

        pusht_env.DrawOptions.__init__ = shapes_only
        try:
            return env._render_frame("rgb_array")
        finally:
            pusht_env.DrawOptions.__init__ = init

    def kicked(self, i, j):
        """A kick in the KICK_STEPS env steps before frame (i, j)."""
        f = self.fs * i + j
        return self.kicks[f] > self.kicks[max(f - KICK_STEPS, 0)]

    def goal_shapes(self, i):
        """Row i's goal at SIZE (_goal_shapes), kept for its episode; after render(i)."""
        e = int(self.t["episode"][i])
        if self.goal[0] != e:
            self.goal = e, _goal_shapes(self.world, self.t["goal"][i])
        return self.goal[1]

    def executed(self, i):
        """The agent's path over the fs ** 2 env steps from row i's start, as the frames show
        them (a curriculum change's state at its row's start), the last held past the table's
        end, or past the episode's where each episode restarts the env."""
        st, ep = self.t["states"], self.t["episode"]
        last = min(i + self.fs + 1, len(st))  # past the rows the path crosses
        if self.resets:  # stop at the next episode's first row
            last = i + int(np.argmax(np.append(ep[i:last] != ep[i], True)))
        shown = np.concatenate([st[i:last, : self.fs].reshape(-1, st.shape[-1]),
                                st[last - 1 : last, self.fs]])
        path = shown[1 : self.fs**2 + 1, :2]
        return np.concatenate([path, np.repeat(path[-1:], self.fs**2 - len(path), 0)])


def _contact_curves(col, i0, i1, window):
    """Per object, at each state of rows i0..i1 and i1's end, the share of the trailing window's
    env steps in which the agent touches it (fewer at the table's start)."""
    touch = col.t["contacts"].reshape(-1, col.t["contacts"].shape[-1]) > 0
    c = np.concatenate([np.zeros((1, touch.shape[1])), np.cumsum(touch, 0)])
    e = np.arange(col.fs * i0, col.fs * (i1 + 1) + 1)
    lo = np.maximum(e - window, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((c[e] - c[lo]) / (e - lo)[:, None]).T  # NaN at the table's first state


def _angle_range(angles):
    """The angle plot's y range, shared by the columns: their angles' min to max, padded by 5%
    of it (at least 0.5 deg) and rounded out to whole degrees; 0-180 without an angle."""
    if not angles:
        return 0.0, 180.0
    lo, hi = min(a.min() for a in angles), max(a.max() for a in angles)
    pad = max(0.05 * (hi - lo), 0.5)
    return float(np.floor(lo - pad)), float(np.ceil(hi + pad))


def _distances(states, goal, objects):
    """Per series, the distance from each state to the goal: "agent" and each object's (x, y),
    px; ("angle", i) each object's angle but a circle's, degrees, shortest arc."""
    st, goal = states.astype(np.float64), goal.astype(np.float64)
    out = {"agent": np.linalg.norm(st[:, :2] - goal[:2], axis=1)}
    for i, shape in enumerate(objects):
        out[i] = np.linalg.norm(st[:, 2 + 3 * i : 4 + 3 * i] - goal[2 + 3 * i : 4 + 3 * i], axis=1)
        if shape != "circle":
            d = (goal[4 + 3 * i] - st[:, 4 + 3 * i] + np.pi) % (2 * np.pi) - np.pi
            out[("angle", i)] = np.degrees(np.abs(d))
    return out




class _Video:
    """The frame's layout, its fixed strips and the frames."""

    def __init__(self, cols, args):
        self.cols, self.a, self.fs = cols, args, cols[0].fs
        first = 0 if cols[0].eval else int(np.searchsorted(cols[0].t["step"], args.steps[0]))
        stage = int(cols[0].t["stage"][first])  # the shapes the charts name: the first frame's
        self.objects = [o["shape"] for o in stage_world(cols[0].env_cfg, stage)["objects"]]
        self.y_panels = HEADER + TITLE
        self.y_chart = self.y_panels + (2 if args.cem else 1) * SIZE
        chart, n = 0, len(self.objects)
        if args.chart == "contact":
            chart = TOP + n * CHART_PH[n] + (n - 1) * GAP + BOTTOM
        elif args.chart == "distance":
            chart = TOP + PH_DIST + GAP + PH_ANGLE + BOTTOM
        self.y_legend = self.y_chart + chart
        self.width = len(cols) * SIZE
        self.lines = self._lines()
        legend = max(LEGEND, 10 + 16 * len(self.lines)) if args.cem or self.lines else 0
        self.base = np.full((self.y_legend + legend, self.width, 3), 255, np.uint8)
        self._legend(self.base[self.y_legend :])
        if not cols[0].eval:
            L0, L1 = args.steps
            self.n = self.fs * (L1 - L0 + 1)
        else:
            self.S = self.fs * max(int(c.t["step"].max()) + 1 for c in cols)  # the replans' end
            self.n = len(cols[0].episodes) * (self.S + 1)
            goals = [c.t["goal"][np.searchsorted(c.t["episode"], c.episodes)] for c in cols]
            if any(not np.array_equal(g, goals[0]) for g in goals):
                raise ValueError("the evals' columns play different goals")

    def _lines(self):
        """The legend's lines right of its colour scale, by what the frames draw."""
        a, lines = self.a, []
        if a.cem:
            lines.append(PATH_LINE)
            if any(not c.planned.all() for c in self.cols):
                lines.append(EXECUTED_LINE)
        if a.chart == "contact":
            lines.append(f"contact ratio: share of env steps touching the object, trailing "
                         f"{a.window} loop steps")
        elif a.chart == "distance":
            lines.append("distance")
        if a.goal:
            lines.append("goal")
        if any(c.kicks[-1] for c in self.cols):
            lines.append("kick")
        return lines

    def _legend(self, img):
        if self.a.cem:  # the colour scale and the plan's marks
            x0, x1 = 10, 130
            bar = 255 * (1 - OPACITY) + _ramp(np.linspace(0, 1, x1 - x0)) * OPACITY
            img[6:16, x0:x1] = np.round(bar)[None].astype(np.uint8)
            _text(img, "0", 28, 0.36, MUTED, x0)
            _text(img, "100", 28, 0.36, MUTED, x1 - 20)
            _text(img, "dot: the candidate's score percentile in its call", 15, 0.4, MUTED,
                  x1 + 8)
            y, x = 46, 10
            for width, label in ((4, "executed step"), (1, "rest of plan")):
                cv2.line(img, (x, y - 4), (x + 22, y - 4), HALO, width + 2, cv2.LINE_AA)
                cv2.line(img, (x, y - 4), (x + 22, y - 4), INK, width, cv2.LINE_AA)
                _text(img, label, y, 0.4, MUTED, x + 28)
                x += 28 + 8 * len(label)
            cv2.circle(img, (x + 6, y - 4), 6, INK, 2, cv2.LINE_AA)
            _text(img, "plan end", y, 0.4, MUTED, x + 19)
        for k, line in enumerate(self.lines):
            y, x = 15 + 16 * k, self.width // 2 + 10
            if line == "distance":  # a swatch per series
                for key, label in [("agent", "agent"), *enumerate(self.objects)]:
                    img[y - 5 : y - 3, x : x + 18] = _rgb(LINES[key])
                    _text(img, label, y, 0.4, MUTED, x + 22)
                    x += 22 + _text_w(label, 0.4) + 14
                line = "distance to goal (angle: own plot)"
            elif line in ("goal", "kick"):  # its words, then a swatch of its border
                words = "orange: the goal (outlines, agent ring)" if line == "goal" else "red:"
                _text(img, words, y, 0.4, MUTED, x)
                x += _text_w(words, 0.4) + 14
                _box(img, y - 10, x, 14, 22, GREEN if line == "goal" else RED, 3)
                x += 28
                line = "goal reached" if line == "goal" else f"a kick, {KICK_STEPS} env steps"
            _text(img, line, y, 0.4, MUTED, x)

    def _title(self, col, i, border):
        img = np.full((TITLE, SIZE, 3), 255, np.uint8)
        if not self.a.goal:
            _text(img, f"{col.title}, seed {col.seed}", 17, 0.5)
            return img
        e = int(np.searchsorted(col.episodes, col.t["episode"][i]))
        _text(img, f"{col.title} ({col.wins[e] + border} / {e + 1})", 17, 0.5)
        s = f"seed {col.seed}"
        _text(img, s, 17, 0.4, MUTED, SIZE - 8 - _text_w(s, 0.4))
        return img

    def _contact_chart(self, col, i0, i1, plots):
        """A run's contact chart over the video's loop steps (rows i0..i1), no cursor."""
        img = np.full((self.y_legend - self.y_chart, SIZE, 3), 255, np.uint8)
        L0, L1 = self.a.steps
        curves = _contact_curves(col, i0, i1, self.fs * self.a.window)
        x = L0 + np.arange(curves.shape[1]) / self.fs
        colour = _rgb(CATEGORICAL[ORDER.index(col.policy)]) if col.policy in ORDER else INK
        for k, plot in enumerate(plots):
            label = "contact ratio" + (f", {self.objects[k]}" if len(plots) > 1 else "")
            plot.axes(img, label, (0, 0.5, 1))
            plot.line(img, x, curves[k], colour)
        span = L1 + 1 - L0
        steps = (s for e in range(2, 10) for s in (10**e, 25 * 10**e // 10, 5 * 10**e))
        step = next(s for s in steps if span / s <= 5)  # 100, 250, 500, 1000, ... loop steps
        plots[-1].xticks(img, [L0] + [t for t in range(step, L1 + 2, step) if t - L0 > step / 2])
        return img

    def _distance_chart(self, dist, plots):
        """An eval episode's distance chart, no cursor."""
        img = np.full((self.y_legend - self.y_chart, SIZE, 3), 255, np.uint8)
        pd, pa = plots
        pd.axes(img, "distance to goal, px", (0, pd.ys[1] / 2, pd.ys[1]))
        angled = [i for i, o in enumerate(self.objects) if o != "circle"]
        label = f" ({self.objects[angled[0]]})" if len(self.objects) > 1 and angled else ""
        pa.axes(img, "angle to goal, deg" + label, (pa.ys[0], sum(pa.ys) / 2, pa.ys[1]))
        x = np.arange(self.S + 1)
        for i in reversed(range(len(self.objects))):
            pd.line(img, x, dist[i], _rgb(LINES[i]))
        pd.line(img, x, dist["agent"], _rgb(LINES["agent"]))
        for i in angled:
            pa.line(img, x, dist[("angle", i)], _rgb(LINES[i]))
        pa.xticks(img, list(range(0, self.S + 1, 25)))
        return img

    def _panels(self, t, col, i, img, cache):
        """The column's panels at row i's frame img: with --cem, the candidates' dots and paths
        (each row's layers drawn once, kept in cache) or the executed path; else the env."""
        goal = col.goal_shapes(i) if self.a.goal else None
        if not self.a.cem:
            return [_panel(img, None, None, None, goal)]
        if (t, i) not in cache:
            agent = col.t["states"][i, 0, :2]
            if col.planned[i]:
                k = col.cem[i]
                pos, score = col.t["cem_pos"][k], col.t["cem_score"][k]
                cache[(t, i)] = (_layer(pos, score, agent, "dots"),
                                 _layer(pos, score, agent, "paths"), col.t["cem_plan_path"][k],
                                 agent)
            else:
                cache[(t, i)] = None, None, col.executed(i), agent
        dots, paths, path, agent = cache[(t, i)]
        top = _panel(img, dots, path, agent, goal)
        if dots is None:
            if col.planned.any():
                _text(top, NO_CALL, 18, 0.4, MUTED, 8)
            return [top, top]
        return [top, _panel(img, paths, path, agent, goal)]

    def _frame(self, base, header, picks, x, plots, cache):
        """A frame: per column, row i's state j (j = frameskip: the row's end)."""
        frame = base.copy()
        _text(frame, header, 19, 0.5)
        for t, (col, (i, j)) in enumerate(zip(self.cols, picks)):
            x0 = t * SIZE
            img = col.render(i, col.t["states"][i, j])
            for k, panel in enumerate(self._panels(t, col, i, img, cache)):
                y0 = self.y_panels + k * SIZE
                frame[y0 : y0 + SIZE, x0 : x0 + SIZE] = panel
            border = bool(col.before[i] or (j == self.fs and col.t["reached"][i]))
            frame[HEADER : self.y_panels, x0 : x0 + SIZE] = self._title(col, i, border)
            h = self.y_chart - self.y_panels
            if self.a.goal and border:
                _box(frame, self.y_panels, x0, h, SIZE, GREEN)
            if j < self.fs and col.kicked(i, j):
                _box(frame, self.y_panels, x0, h, SIZE, RED)
            for p in plots:
                p.cursor(frame[self.y_chart : self.y_legend], x, x0)
        return frame

    def frames(self, lo, hi):
        """Frames lo..hi - 1 of the video."""
        return self._eval_frames(lo, hi) if self.cols[0].eval else self._run_frames(lo, hi)

    def _run_frames(self, lo, hi):
        L0, L1 = self.a.steps
        first = [int(np.searchsorted(c.t["step"], L0)) for c in self.cols]  # each one's row of L0
        base, plots = self.base.copy(), []
        if self.a.chart == "contact":
            n = len(self.objects)
            ph = CHART_PH[n]
            plots = [_Plot(TOP + k * (ph + GAP), ph, (L0, L1 + 1), (0, 1)) for k in range(n)]
            for t, (c, i0) in enumerate(zip(self.cols, first)):
                chart = self._contact_chart(c, i0, i0 + L1 - L0, plots)
                base[self.y_chart : self.y_legend, t * SIZE : (t + 1) * SIZE] = chart
        env = self.cols[0].env_cfg.name
        for f in range(lo, hi):
            L, j = L0 + f // self.fs, f % self.fs
            if f == lo or j == 0:
                cache = {}  # the step's layers
                rows = [i0 + L - L0 for i0 in first]
                if any(c.t["step"][i] != L for c, i in zip(self.cols, rows)):
                    raise ValueError(f"a run lacks loop step {L}")
            header = f"{env}  |  loop step {L}, env step {j + 1}/{self.fs}"
            yield self._frame(base, header, [(i, j) for i in rows], L + j / self.fs, plots,
                              cache)

    def _eval_frames(self, lo, hi):
        S, fs, cols = self.S, self.fs, self.cols
        episodes = cols[0].episodes
        env = cols[0].env_cfg.name
        for f in range(lo, hi):
            g, s = divmod(f, S + 1)
            if f == lo or s == 0:  # the episode's rows, its charts
                cache = {}
                rows = [np.flatnonzero(c.t["episode"] == episodes[g]) for c in cols]
                picks = [[(r[min(u // fs, len(r) - 1)], min(u - fs * min(u // fs, len(r) - 1), fs))
                          for u in range(S + 1)] for r in rows]  # per frame, its (row, state)
                base, plots = self.base.copy(), []
                if self.a.chart == "distance":
                    dists = [_distances(np.stack([c.t["states"][i, j] for i, j in p]),
                                        c.t["goal"][r[0]], self.objects)
                             for c, p, r in zip(cols, picks, rows)]
                    top = max(d[k].max() for d in dists for k in d if not isinstance(k, tuple))
                    angles = [d[k] for d in dists for k in d if isinstance(k, tuple)]
                    plots = [_Plot(TOP, PH_DIST, (0, S), (0, max(50.0, 50 * np.ceil(top / 50)))),
                             _Plot(TOP + PH_DIST + GAP, PH_ANGLE, (0, S), _angle_range(angles))]
                    for t, d in enumerate(dists):
                        chart = self._distance_chart(d, plots)
                        base[self.y_chart : self.y_legend, t * SIZE : (t + 1) * SIZE] = chart
            header = (f"{env}  |  checkpoint step {cols[0].checkpoint}, eval goal {g + 1}/"
                      f"{len(episodes)}, env step {s}/{S}")
            yield self._frame(base, header, [p[s] for p in picks], s, plots, cache)


def _args(argv):
    p = argparse.ArgumentParser(description="A video of runs or evals from their trajectories.")
    p.add_argument("out", help="the video: .mp4 or .gif")
    p.add_argument("columns", nargs="+", help="<run dir | eval .npz>[=<title>], a column each")
    p.add_argument("--goal", action="store_true", help="the goal, its border, the reach count")
    p.add_argument("--cem", action="store_true", help="the CEM candidates and the plan")
    p.add_argument("--chart", choices=("contact", "distance"), help="the bottom row")
    p.add_argument("--steps", help="runs: the loop steps <first>-<last>")
    p.add_argument("--window", type=int, default=100, help="the contact chart's loop steps")
    p.add_argument("--part", default="0/1", help="<k>/<n>: the k-th of n frame ranges alone")
    return p.parse_args(argv)


def _video(argv):
    """The video the arguments name, and the arguments."""
    a = _args(argv)
    cols = [_Column(c) for c in a.columns]
    if len({c.eval for c in cols}) > 1:
        sys.exit("the columns are all runs or all evals")
    if a.steps:
        a.steps = tuple(int(s) for s in a.steps.split("-"))
    elif not cols[0].eval:  # the loop steps every run has
        a.steps = max(int(c.t["step"][0]) for c in cols), min(int(c.t["step"][-1]) for c in cols)
    return _Video(cols, a), a


def main(argv):
    video, a = _video(argv)
    k, n = (int(v) for v in a.part.split("/"))
    if not 0 <= k < n:
        sys.exit(f"--part {a.part}: k/n with 0 <= k < n")
    lo, hi = np.linspace(0, video.n, n + 1).round().astype(int)[k : k + 2]
    if hi <= lo:
        sys.exit(f"--part {a.part}: no frames, the video has {video.n}")
    if a.out.endswith(".gif"):
        imgs = [Image.fromarray(f).quantize(COLORS, Image.Quantize.MEDIANCUT)
                for f in video.frames(lo, hi)]
        imgs[0].save(a.out, save_all=True, append_images=imgs[1:], duration=1000 // FPS, loop=0,
                     optimize=True)
    else:
        with imageio.get_writer(a.out, fps=FPS, codec="libx264", quality=None,
                                pixelformat="yuv420p", macro_block_size=2,
                                ffmpeg_params=["-crf", str(CRF), "-movflags", "+faststart"]) as w:
            for frame in video.frames(lo, hi):
                w.append_data(frame)
    print(f"{a.out}: frames {lo}-{hi - 1} of {video.n}")


if __name__ == "__main__":
    main(sys.argv[1:])
