"""Per run, from stream.jsonl: how much the blocks move and touch, how big the actions are,
interventions.

The state holds the agent's (x, y), each block's (x, y, angle), then the agent's (vx, vy): a world
of one block or several (an environment's objects). Block motion is the per-env-step displacement
of a block's (x, y) in px; a step "moves" a block when it shifts by more than 0.5 px or turns by
more than 0.01 rad. A block is at a wall when its position lies within NEAR px of one, in a corner
when within NEAR px of two. Contact steps are the env steps where the agent touches a block
(stream.jsonl's agent_contacts) and where two blocks touch (block_contacts). The env kicks a
block whose object has a kick in about p of the env steps after its contact steps
(stream.jsonl's kicks). A block's arena coverage is the share of the cells of a COVER x COVER
grid over the arena that its centre enters.

With --window <tasks>, each run also gets one line per window of that many tasks: the blocks'
motion and wall time (any block), the agent's wall time and distance to the nearest block, the
mean and max |action|, the fraction of env steps whose agent sits within CORNER px of one of
ARENA's corners, the
fraction whose PD target sits on ARENA's edge (the agent pressing on the arena, by clip_to_arena
or the policy's own clip), and the interventions (blocks put back after escaping through a
wall).

With --table, the runs' summary as one markdown table, a row per run (the table under an
exploration experiment's GIF grid): see table(). With --parts, the agent's contact steps per part
of the objects (numbered over the objects in order, each object's built shape, then its growths:
one object's part k is its growth k) and the object-object contact steps, per stage, as one
markdown table: see parts().

With --plot, the runs' mean |action| and block motion (any block) over the stream as a figure:
see plot().

With --plot-loss, the world model's one-step prediction error over the stream, from
updates.jsonl, as a figure of the same layout; with --plot-disagreement, a disagree policy's
ensemble disagreement at the real transitions: see plot_updates().

A run still training can be read midway: a partial last line of its stream.jsonl or updates.jsonl
is left out, and STEPS=<k> reads each run's first k steps alone (a multiple of 20, the steps per
target), so runs at different points share one span. WINDOW=<k> sets the plots' window (50
steps).

usage: python behaviour.py [--window <tasks>] <run dir> [...]
       python behaviour.py --table <run dir>[=<title>] [...]
       python behaviour.py --parts <run dir>[=<title>] [...]
       python behaviour.py --plot <out png> --col=<title> [--ramp] <run dir>=<title> [...]
           [--col=<title> ...]
       python behaviour.py --plot-loss <out png> --col=<title> [--ramp] <run dir>=<title> [...]
           [--col=<title> ...]
       python behaviour.py --plot-disagreement <out png> --col=<title> [--ramp]
           <run dir>=<title> [...] [--col=<title> ...]
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

WALLS = (7.0, 504.0)  # inner faces of the arena walls, px (online/policies.py)
NEAR = 60.0  # a block whose position lies within NEAR px of a wall is at the wall
ARENA = (25.0, 487.0)  # agent-centre bounds the PD target is clipped to (online/policies.py)
ACTION_SCALE = 100.0  # px of PD-target displacement per env action unit
CORNER = 20.0  # an agent within CORNER px of one of ARENA's corners is at that corner
COVER = 10  # arena coverage: the cells of a COVER x COVER grid over WALLS a block's centre enters
FRAMESKIP = 5  # env steps per model step
WINDOW = int(os.environ.get("WINDOW", 50))  # steps per sliding window of --plot
STEPS = int(os.environ.get("STEPS", 0))  # read each run's first STEPS steps (0: all of them)
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6",
               "#e34948"]  # the dataviz reference palette's slots, in order
RAMP = ["#86b6ef", "#5598e7", "#256abf", "#184f95", "#0d366b"]  # its blue ramp, 5 steps
SURFACE, INK, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"


def _blocks(state):
    return np.asarray(state)[2:-2].reshape(-1, 3)  # (k, 3): each block's (x, y, angle)


def _moves(states):
    """Per env step of one target's states (T+1, D): whether any block moves."""
    b = np.stack([_blocks(s) for s in states])
    d = np.linalg.norm(np.diff(b[..., :2], axis=0), axis=-1)
    return ((d > 0.5) | (_turn(b[..., 2]) > 0.01)).any(1)


def _contacts(tasks):
    """Per env step, whether the agent touches each block (n, k) and whether two blocks touch
    (n,); (None, None) for a run from before stream.jsonl recorded them."""
    if any("agent_contacts" not in t for t in tasks):
        return None, None
    agent = np.concatenate([np.asarray(t["agent_contacts"]) for t in tasks]) > 0
    return agent, np.concatenate([np.asarray(t["block_contacts"]) for t in tasks]) > 0


def _kicks(tasks):
    """Per block, the env's kicks over the stream; None for a run from before stream.jsonl
    recorded them."""
    if any("kicks" not in t for t in tasks):
        return None
    objects = [kick["object"] for t in tasks for kick in t["kicks"]]
    return np.bincount(objects, minlength=len(_blocks(tasks[0]["states"][0]))).tolist()


def _coverage(tasks):
    """Per block, the share of the COVER x COVER grid's cells over the arena (WALLS) its centre
    enters over the stream."""
    xy = np.concatenate([np.stack([_blocks(s) for s in t["states"]])[..., :2] for t in tasks])
    cell = np.clip(((xy - WALLS[0]) / (WALLS[1] - WALLS[0]) * COVER).astype(int), 0, COVER - 1)
    return [len({tuple(c) for c in cell[:, i]}) / COVER**2 for i in range(xy.shape[1])]


def _jsonl(path):
    """The rows of a .jsonl file. A run still training may end it in a partial line, the row
    being written: it is left out."""
    rows = []
    for line in open(path):
        if not line.endswith("\n"):
            break
        rows.append(json.loads(line))
    return rows


def _tasks(run):
    """The run's stream.jsonl rows, a row per target, up to step STEPS when set."""
    return [t for t in _jsonl(Path(run) / "stream.jsonl") if not STEPS or t["steps"][1] <= STEPS]


def _updates(run):
    """The run's updates.jsonl rows, a row per step, up to step STEPS when set."""
    return [r for r in _jsonl(Path(run) / "updates.jsonl") if not STEPS or r["step"] <= STEPS]


def summarize(run):
    tasks = _tasks(run)
    moved, disp, acts, interv, target_moved, walls = [], [], [], 0, [], []
    for t in tasks:
        b = np.stack([_blocks(s) for s in t["states"]])  # (101, k, 3)
        d = np.linalg.norm(np.diff(b[..., :2], axis=0), axis=-1)
        turn = _turn(b[..., 2])
        m = (d > 0.5) | (turn > 0.01)
        moved.append(m.mean(0))
        disp.append(d.sum(0))
        near = ((b[..., :2] - WALLS[0] < NEAR) | (WALLS[1] - b[..., :2] < NEAR)).sum(-1)
        walls.append(np.stack([(near >= 1).mean(0), (near >= 2).mean(0)]))  # (2, 1)
        target_moved.append(m.any(1).mean())  # the task's target: every block
        acts.append(np.linalg.norm(np.asarray(t["actions"]), axis=-1).mean())
        interv += len(t.get("interventions", []))  # none in a per_task run
    moved, disp, walls = np.stack(moved), np.stack(disp), np.stack(walls)
    fifths = [w.mean(0)[1].round(2).tolist() for w in np.array_split(walls, 5)]
    agent, touch = _contacts(tasks)
    return {"run": Path(run).name, "tasks": len(tasks),
            "frac_steps_block_moves": moved.mean(0).round(3).tolist(),
            "frac_steps_target_moves": round(float(np.mean(target_moved)), 3),
            "block_px_per_task": disp.mean(0).round(1).tolist(),
            "frac_tasks_target_still": round(float(np.mean(np.asarray(target_moved) == 0)), 3),
            "frac_steps_at_wall": walls.mean(0)[0].round(3).tolist(),
            "frac_steps_in_corner": walls.mean(0)[1].round(3).tolist(),
            "in_corner_by_fifth": fifths,
            "mean_abs_action": round(float(np.mean(acts)), 3), "interventions": interv,
            "agent_contact_steps": None if agent is None else agent.sum(0).tolist(),
            "block_contact_steps": None if agent is None else int(touch.sum()),
            "kicks": _kicks(tasks),
            "arena_coverage": np.round(_coverage(tasks), 3).tolist()}


def windows(run, n):
    """Per window of n tasks (n * chunks_per_target steps), the window's behaviour."""
    tasks = _tasks(run)
    near = lambda xy: ((xy - WALLS[0] < NEAR) | (WALLS[1] - xy < NEAR)).sum(-1)
    rows = []
    for i in range(0, len(tasks), n):
        win = tasks[i : i + n]
        states = [np.asarray(t["states"]) for t in win]
        s = np.concatenate([x[:-1] for x in states])  # the state before each action
        blocks = [np.stack([_blocks(y) for y in x])[..., :2] for x in states]  # (T+1, k, 2) each
        b = np.concatenate([x[1:] for x in blocks])  # the blocks after each action
        before = np.concatenate([x[:-1] for x in blocks])  # the blocks before each action
        to_block = np.linalg.norm(s[:, None, :2] - before, axis=-1)
        a = np.concatenate([np.asarray(t["actions"]) for t in win])
        target = s[:, :2] + a * ACTION_SCALE  # the PD target each action set
        edge = np.isclose(target, ARENA[0], atol=1e-2) | np.isclose(target, ARENA[1], atol=1e-2)
        corners = np.array([[x, y] for x in ARENA for y in ARENA])
        corner = np.linalg.norm(s[:, None, :2] - corners, axis=-1).min(1)  # to the nearest one
        rows.append({
            "run": Path(run).name, "steps": [win[0]["steps"][0], win[-1]["steps"][1]],
            "block_moves": round(float(np.concatenate([_moves(x) for x in states]).mean()), 3),
            "block_at_wall": round(float((near(b) >= 1).any(1).mean()), 3),
            "block_in_corner": round(float((near(b) >= 2).any(1).mean()), 3),
            "agent_at_wall": round(float((near(s[:, :2]) >= 1).mean()), 3),
            "agent_in_corner": round(float((near(s[:, :2]) >= 2).mean()), 3),
            "agent_block_px": round(float(to_block.min(1).mean()), 1),  # to the nearest block
            "mean_abs_action": round(float(np.linalg.norm(a, axis=1).mean()), 3),
            "max_abs_action": round(float(np.linalg.norm(a, axis=1).max()), 3),
            "agent_at_arena_corner": round(float((corner < CORNER).mean()), 3),
            "target_at_arena_edge": round(float(edge.any(axis=1).mean()), 3),
            "interventions": sum(len(t.get("interventions", [])) for t in win),
        })
    return rows


def _turn(angle):
    """The block's |turn| per env step, across the 2π wrap: the env reports angle mod 2π."""
    return np.abs((np.diff(angle, axis=0) + np.pi) % (2 * np.pi) - np.pi)


def _per_action(run):
    """Per env action of the run's stream: |action|, whether a block moves, the agent after
    it, and its model step; and the run's interventions."""
    tasks = _tasks(run)
    states = [np.asarray(t["states"]) for t in tasks]
    a = np.linalg.norm(np.concatenate([np.asarray(t["actions"]) for t in tasks]), axis=1)
    moved = np.concatenate([_moves(x) for x in states])
    agent = np.concatenate([x[1:, :2] for x in states])
    step = np.arange(len(a)) // FRAMESKIP + 1
    return a, moved, agent, step, sum(len(t.get("interventions", [])) for t in tasks)


def table(runs):
    """A markdown table, a row per <run dir>=<title>: over the whole stream, the mean |action|,
    the mean |action| in steps 101-200, the fraction of env steps that move a block, the
    interventions, the step from which the agent stays within CORNER px of an arena corner, the
    env steps where the agent touches each block and where two blocks touch, each block's kicks
    of its contact steps, and each block's arena coverage (blocks in the state's order, " / "
    between them)."""
    corners = np.array([[x, y] for x in ARENA for y in ARENA])
    lines = ["| run | mean ‖a‖ | mean ‖a‖, steps 101–200 | env steps where a block moves "
             "| wall pushes | parked at a corner | env steps the agent touches each block "
             "| env steps two blocks touch | kicks of contact steps, each block "
             "| arena coverage, each block |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for run, _, title in (arg.partition("=") for arg in runs):
        a, moved, agent, step, interv = _per_action(run)
        away = np.linalg.norm(agent[:, None] - corners, axis=-1).min(1) >= CORNER
        park = f"from step {step[away][-1] + 1}" if away.any() else "from step 1"
        park = "never" if away[-1] else park
        tasks = _tasks(run)
        touches, touch = _contacts(tasks)
        kicks = _kicks(tasks)
        kicked = "–" if touches is None or kicks is None else " / ".join(
            f"{k} of {n}" for k, n in zip(kicks, touches.sum(0)))
        touches = "–" if touches is None else " / ".join(str(n) for n in touches.sum(0))
        touch = "–" if touch is None else str(touch.sum())
        cover = " / ".join(f"{c:.2f}" for c in _coverage(tasks))
        lines.append(f"| {title or Path(run).name} | {a.mean():.3f} "
                     f"| {a[(step >= 101) & (step <= 200)].mean():.3f} | {moved.mean():.3f} "
                     f"| {interv} | {park} | {touches} | {touch} | {kicked} | {cover} |")
    return "\n".join(lines)


def parts(runs):
    """A markdown table, a row per <run dir>=<title> and stage: its env steps, those where the
    agent touches an object, those where two objects touch (block_contacts; - for a run from
    before it), and per part (numbered over the objects; one object's part k is its growth k) the
    env steps where the agent touches it, with their share of the contact steps (a step touching
    two parts counts for each). From stream.jsonl's touched, block_contacts and stage."""
    rows, n_parts = [], 1
    for run, _, title in (arg.partition("=") for arg in runs):
        stages = {}
        for t in _tasks(run):
            touched, between = stages.setdefault(t["stage"], ([], []))
            touched.extend(t["touched"])
            between.extend(t.get("block_contacts", [None] * len(t["touched"])))
        for s, (touched, between) in sorted(stages.items()):
            per_part = np.bincount([k for ks in touched for k in ks], minlength=1)
            n_parts = max(n_parts, len(per_part))
            objects = "-" if None in between else sum(n > 0 for n in between)
            rows.append((title or Path(run).name, s, len(touched), sum(map(bool, touched)),
                         objects, per_part))
    lines = ["| run | stage | env steps | contact steps | object-object steps | "
             + " | ".join(f"part {k}" for k in range(n_parts)) + " |",
             "|---|---|---|---|---|" + "---|" * n_parts]
    for title, s, steps, contact, objects, per_part in rows:
        cells = [f"{n} ({n / max(contact, 1):.0%})" for n in per_part]
        cells += [""] * (n_parts - len(per_part))
        lines.append(f"| {title} | {s} | {steps} | {contact} | {objects} | "
                     + " | ".join(cells) + " |")
    return "\n".join(lines)


def _columns(args):
    """--col=<title> [--ramp] <run dir>=<title> [...] [--col=<title> ...] -> the columns, each a
    title, a --ramp flag and its (run dir, title) pairs; and a colour per title. A run keeps its
    colour across columns; a new one takes the next CATEGORICAL slot, or in a group flagged --ramp
    the next RAMP step (an ordered sweep, light to dark)."""
    cols = []
    for arg in args:
        if arg.startswith("--col="):
            cols.append({"title": arg[6:], "ramp": False, "runs": []})
        elif arg == "--ramp":
            cols[-1]["ramp"] = True
        else:
            cols[-1]["runs"].append(arg.partition("=")[::2])
    colors, n_cat = {}, 0
    for col in cols:
        n_ramp = 0
        for _, title in col["runs"]:
            if title not in colors:
                ramp = col["ramp"]
                colors[title] = RAMP[n_ramp] if ramp else CATEGORICAL[n_cat]
                n_ramp, n_cat = n_ramp + ramp, n_cat + (not ramp)
    return cols, colors


def _figure(cols, rows, height):
    """A figure of a row per metric and a column per group, sharing x and each row's y."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(rows, len(cols), figsize=(max(5.5 * len(cols), 8), height),
                             sharex=True, sharey="row", squeeze=False, layout="constrained")
    fig.set_facecolor(SURFACE)
    return fig, axes


def _finish(fig, axes, cols, labels, end, out, log=False):
    """Title, label and style _figure's axes, steps 0 to end with the warm-up's end dashed at step
    100, y linear from 0 or log (ticks at 1, 2, 5 per decade); one legend below the panels names
    the runs (none for a single run); save the figure to out."""
    from matplotlib import ticker

    for j, col in enumerate(cols):
        axes[0, j].set_title(col["title"], color=INK, fontsize=10, loc="left")
        axes[-1, j].set_xlabel("step", color=MUTED, fontsize=9)
    for i, label in enumerate(labels):
        axes[i, 0].set_ylabel(f"{label} ({WINDOW}-step window)", color=MUTED, fontsize=9)
    for ax in axes.flat:
        ax.set_facecolor(SURFACE)
        ax.axvline(100, color=MUTED, lw=0.8, ls=(0, (3, 3)))  # the warm-up's end
        if log:
            ax.set_yscale("log")
            ax.margins(y=0.1)  # headroom for the warm-up label
            ax.yaxis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5)))
            ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.yaxis.set_minor_formatter(ticker.NullFormatter())
        else:
            ax.set_ylim(bottom=0)
        ax.set_xlim(0, end)
        ax.tick_params(colors=MUTED, labelsize=8)
        ax.grid(color=GRID, linewidth=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
    axes[0, 0].annotate("warm-up ends", (100, 1), xycoords=("data", "axes fraction"),
                        xytext=(3, -10), textcoords="offset points", color=MUTED, fontsize=8)
    legend = {}  # each run once, across the panels
    for ax in axes.flat:
        legend |= dict(zip(*ax.get_legend_handles_labels()[::-1]))
    if len(legend) > 1:
        fig.legend(legend.values(), legend.keys(), loc="upper center", bbox_to_anchor=(0.5, 0),
                   ncol=min(len(legend), 6), frameon=False, fontsize=8, labelcolor=INK)
    fig.savefig(out, dpi=130, bbox_inches="tight")


def plot(out, args):
    """Mean |action| and the fraction of env steps that move a block over the stream, each a
    WINDOW-step centred sliding mean: a row per metric, a column per --col=<title> group of
    <run dir>=<title> (see _columns)."""
    cols, colors = _columns(args)
    fig, axes = _figure(cols, 2, 6.4)
    end, k = 0, np.ones(WINDOW * FRAMESKIP) / (WINDOW * FRAMESKIP)
    for j, col in enumerate(cols):
        for run, title in col["runs"]:
            a, moved, _, step, _ = _per_action(run)
            if len(a) < len(k):  # "valid" would swap the operands
                raise ValueError(f"{run}: {len(a) // FRAMESKIP} steps, fewer than {WINDOW=}")
            end = max(end, step[-1])  # the longest run's last step
            x = np.convolve(step, k, mode="valid")  # the window's centre, in steps
            for i, y in enumerate((a, moved.astype(float))):
                axes[i, j].plot(x, np.convolve(y, k, mode="valid"), color=colors[title], lw=1.6,
                                label=title)
    _finish(fig, axes, cols, ("mean ‖a‖", "env steps where a block moves"), end, out)


def plot_updates(out, args, key, label):
    """A column of updates.jsonl over the stream, as a WINDOW-step centred sliding mean over the
    steps that have it, on a log y axis: a column per --col=<title> group of <run dir>=<title>
    (see _columns). The columns (UPDATES):
    - train/z_loss, the world model's one-step prediction error on the recent-N buffer, logged
      before the step's update. A step whose buffer holds no full window has none: the first two,
      and those after an intervention empties the buffer.
    - policy/disagreement, a disagree policy's ensemble variance at the step's real transition,
      before its heads train on it (online/curiosity.py). A step with an intervention has none.
    - policy/novelty, novelty's k-th-nearest latent distance of the chunk's end frame to the
      memory before it joins (online/novelty.py).
    - policy/empowerment, empowerment's channel-capacity estimate at the step's real transition
      and executed action (online/empowerment.py). A warm-up or intervention step has none."""
    cols, colors = _columns(args)
    fig, axes = _figure(cols, 1, 4.0)
    end, k = 0, np.ones(WINDOW)
    for j, col in enumerate(cols):
        for run, title in col["runs"]:
            rows = _updates(run)
            if len(rows) < WINDOW:  # "valid" would swap the operands
                raise ValueError(f"{run}: {len(rows)} steps, fewer than {WINDOW=}")
            end = max(end, rows[-1]["step"])  # the longest run's last step
            step = np.array([r["step"] for r in rows])
            z = np.array([r.get(key, np.nan) for r in rows])
            have = ~np.isnan(z)
            if not have.any():  # e.g. a policy without heads: no curve to draw
                raise ValueError(f"{run}: no {key} in updates.jsonl")
            with np.errstate(invalid="ignore"):  # a window without a value: a gap
                y = np.convolve(np.where(have, z, 0), k, "valid") / np.convolve(have, k, "valid")
            axes[0, j].plot(np.convolve(step, k / WINDOW, mode="valid"), y, color=colors[title],
                            lw=1.6, label=title)  # at the window's centre, in steps
    _finish(fig, axes, cols, (label,), end, out, log=True)


UPDATES = {  # flag: the updates.jsonl column it plots and the y label
    "--plot-loss": ("train/z_loss", "z_loss, one-step latent MSE"),
    "--plot-disagreement": ("policy/disagreement", "disagreement, ensemble variance"),
    "--plot-novelty": ("policy/novelty", "novelty, k-th-nearest latent distance"),
    "--plot-empowerment": ("policy/empowerment", "empowerment, channel capacity"),
}

if __name__ == "__main__":
    args, n = sys.argv[1:], None
    if args[0] == "--table":
        print(table(args[1:]))
        sys.exit()
    if args[0] == "--parts":
        print(parts(args[1:]))
        sys.exit()
    if args[0] == "--plot":
        plot(args[1], args[2:])
        sys.exit()
    if args[0] in UPDATES:
        plot_updates(args[1], args[2:], *UPDATES[args[0]])
        sys.exit()
    if args[0] == "--window":
        n, args = int(args[1]), args[2:]
    for run in args:
        print(json.dumps(summarize(run)))
        for row in windows(run, n) if n else []:
            print(json.dumps(row))
