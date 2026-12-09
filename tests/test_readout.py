"""analysis/readout.py reads the run logs (online/trajectory.py's writers make them here) into:
1. the suite figure: each checkpoint counts on the stage current at its step: success from its
   success file, the held-out loss of that stage (from its rows, or from a file converted without
   rows, alike), and the released model's level per
   stage from step 0; the agent's movement (its mean and std) and contact ratio per object over
   each window of 100 loop steps, on the stage its last step plays in; a released model's dir and
   an oracle dir give a level per stage, drawn alone beside a pending column, and a one-object
   world leaves object 2's panel blank; a refinement (novelty_recent) draws in its parent's
   colour, dashed; every curve and the legend draw 1-pt lines alone, save a stage's lone point,
   marked; the released and oracle levels draw at 0.75 and 0.6 pt; a policy's seeds draw their
   mean in a band from their min to their max (none for one seed), row 1's end label giving their
   count;
2. the video, one run's or one eval's: each frame from its row: a run's loop steps a frame per
   --stride env steps; an eval's goals back to back, each in a fixed slot of its max_iter's
   states, holding its last row's end past it, so two evals rendered apart align frame by
   frame; a row's executed path, stopping where the env restarts; the green border
   from the end of the row that reached the goal to its episode's end, the red one for 25 env
   steps after a kick; with --cem one env panel: a planned row's candidates' paths in ascending
   score rank, the best on top, one not finite skipped, one of a shorter horizon drawn to its
   last scored step, and the plan's marks; a record with schema v2's elites drawn as one
   without; an eval's goals given alone, in their order; the iteration view's frames, each
   iteration alone then pooled then the executed step; a contact run's footer naming no
   exploration CEM and the playback rate; the latent plots at each frame's env step;
3. the distance to the goal: the env's success check's own;
4. --scale's frames keep even sides;
5. a legend line fits the panel (a long tag broken inside it), and a long title shrinks to fit;
6. a call of mixed horizons ranks each candidate among its own horizon's, says so, and dashes the changes.

usage (repo root, ts env, CPU): python -m pytest tests
"""

import warnings

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf
from matplotlib.collections import PolyCollection

from analysis import readout as R
from env.pusht.pusht_wrapper import PushTWrapper
from online.environment import ENV_DIR, stage_world
from online import trajectory
from online.trajectory import save_config, save_heldout, save_success, save_trajectory

STEPS, HELD = (0, 200, 400), {0: (0.10, 0.50), 200: (0.20, 0.60), 400: (0.30, 0.70)}  # stage0, 1
FS = 5  # env steps per row
F32 = lambda v: float(np.float32(v))  # noqa: E731  a loss as the held-out file stores it
SQUARE_GROWING = OmegaConf.load(ENV_DIR / "square_growing.yaml")


def _touch(j):
    """Whether the agent touches the square and the circle at env step j, of the windows' 500
    each: the square in 175, 50 (the 100 env steps from 450 cross a window's end), 100 and 0; the
    circle in 0, 0, 250 and 500."""
    return [j < 125 or 450 <= j < 550 or 1000 <= j < 1100, 1000 <= j < 1250 or j >= 1500]


def _move(j):
    """The agent's move at env step j, (dx, dy) px, of the windows' 500 env steps each: 5 in 100
    of the first (50 just before its end) and 0 in the rest; 15 in 250, then 5; 5 in all; 15 in
    250, then 5."""
    if 500 <= j < 750 or 1500 <= j < 1750:
        return (9, 12)
    return (3, 4) if j < 50 or 450 <= j < 500 or 750 <= j < 1500 or j >= 1750 else (0, 0)


def _run(path, shapes=("square", "circle"), counts=(1, 2, 3), scale=1, converted=False):
    """A 400-step run whose world changes at step 200: its config, success files (counts of 4
    successes at STEPS), held-out files (HELD, x scale after step 0; a segment per stage, a row
    without a window then one with; converted: no rows, its stage_z_visual_loss) and trajectory
    rows (the agent's moves x scale, its contacts)."""
    (path / ".hydra").mkdir(parents=True)
    change = {"at": 0.5, "change": "grow", "object": 0, "seed": 0}
    environment = {"name": "square_growing", "setup": {"objects": [{"shape": s} for s in shapes]},
                   "curriculum": [change], "heldout": "square_growing.heldout.json"}
    cfg = {"steps": 400, "environment": environment}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    for step, k in zip(STEPS, counts):  # k of 4 successes, on stage 0 at step 0 alone
        save_success(path / "success" / f"step{step}.npz", [True] * k + [False] * (4 - k),
                     ckpt_step=step, ckpt_stage=int(step >= 200))
    for step, losses in HELD.items():
        losses = [v * (scale if step else 1) for v in losses]
        rows = [{"stage": s, "episode": 0, "z_visual_loss": z} for s, v in enumerate(losses)
                for z in (np.nan, v)]
        fields = {"stage_z_visual_loss": losses} if converted else {}
        save_heldout(path / "heldout" / f"step{step}.npz", () if converted else rows,
                     latent_std=[0.0, 0.0], latent_erank=[1.0, 1.0], **fields)
    moves = [(0, 0)] + [_move(j) for j in range(FS * cfg["steps"])]
    xy = np.cumsum(scale * np.array(moves), axis=0)
    n, rows = len(shapes), []
    for step in range(1, cfg["steps"] + 1):
        js = range(FS * (step - 1), FS * step)
        states = np.zeros((FS + 1, 4 + 3 * n), np.float32)
        states[:, :2] = xy[js[0] : js[-1] + 2]  # the state before the step, then one per env step
        contacts = np.full((FS, n + 2, n + 2, 2), np.nan, np.float32)
        for e, j in enumerate(js):
            for k, touched in enumerate(_touch(j)[:n]):
                if touched:
                    contacts[e, 0, k + 1] = contacts[e, k + 1, 0] = 10.0
        rows.append({"step": step, "states": states, "contacts": contacts,
                     "actions": np.zeros((FS, 2), np.float32)})
    for first in range(0, len(rows), 150):  # files of 150 rows: load joins them
        save_trajectory(path, rows[first : first + 150])
    return path


def _oracle(path, worlds=SQUARE_GROWING):
    """oracle_eval_hanqi.py's dir for square_growing (worlds: the environment whose worlds its
    config holds): 3, then 4 of 4 goals; and an unknown-kicks variant, which the figure leaves
    out."""
    stages = len(worlds.curriculum) + 1
    save_config(path / "config.yaml", {"seed": 100, "future_kicks": "known",
                                       "world": {s: stage_world(worlds, s) for s in range(stages)}})
    for s, k in ((0, 3), (1, 4)):
        save_success(path / "success" / f"stage{s}.npz", [True] * k + [False] * (4 - k),
                     ckpt_stage=s)
    save_success(path / "success" / "kicks-unknown" / "stage2.npz", [False] * 4, ckpt_stage=2)
    return path


def test_curves_count_each_step_on_its_stage(tmp_path, monkeypatch):
    run = _run(tmp_path / "contact-square_growing_seed0")
    points, released = R.curves(run)
    windows = ([100, 200], [300, 400])  # a point per 100 loop steps; 200 plays stage 0
    assert points == {"success": {0: ([0], [1]), 1: ([200, 400], [2, 3])},
                      "heldout": {0: ([0], [F32(0.10)]), 1: ([200, 400], [F32(0.6), F32(0.7)])},
                      "movement_mean": {0: (windows[0], [1.0, 10.0]), 1: (windows[1], [5.0, 10.0])},
                      "movement_std": {0: (windows[0], [2.0, 5.0]), 1: (windows[1], [0.0, 5.0])},
                      "contact1": {0: (windows[0], [0.35, 0.10]), 1: (windows[1], [0.20, 0.0])},
                      "contact2": {0: (windows[0], [0.0, 0.0]), 1: (windows[1], [0.50, 1.0])}}
    assert released == {"success": {0: 1}, "heldout": {0: F32(0.10), 1: F32(0.50)}}
    converted = R.curves(_run(tmp_path / "converted", converted=True))  # held-out without rows
    assert converted[0]["heldout"] == points["heldout"] and converted[1] == released
    started = tmp_path / "prederror-square_growing_seed0"  # its step-0 held-out file alone
    (started / ".hydra").mkdir(parents=True)
    (started / ".hydra" / "config.yaml").write_text((run / ".hydra" / "config.yaml").read_text())
    save_heldout(started / "heldout" / "step0.npz",
                 [{"stage": 0, "episode": 0, "z_visual_loss": 0.1},
                  {"stage": 1, "episode": 0, "z_visual_loss": 0.5}],
                 latent_std=[0.0, 0.0], latent_erank=[1.0, 1.0])
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    R.figure(tmp_path / "suite", [f"contact:square_growing={run}",
                                  f"novelty_recent:square_growing={run}",
                                  f"prederror_cap50:square_growing={started}",
                                  f"released:square_growing={run}"])
    assert (tmp_path / "suite.png").exists()
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes  # figure closes it last
    assert [t.get_text() for t in mean.texts] == ["grow", "10.0", "10.0"]  # each curve's end
    assert [t.get_text() for t in std.texts] == ["grow", "5.0", "5.0"]
    assert [t.get_text() for t in contact1.texts] == ["grow", "0.00", "0.00"]
    assert [t.get_text() for t in contact2.texts] == ["grow", "1.00", "1.00"]
    scored = ("contact", "novelty_recent")  # stage 0: step 0 alone, then two steps in stage 1
    assert _segments(success) == [_segment(p, n) for p in scored for n in (1, 2)]
    assert _segments(heldout) == [_segment(p, n) for p in scored for n in (1, 2)] + [
        _segment("prederror_cap50", 1)]
    for ax in (mean, std, contact1, contact2):  # two windows per stage
        assert _segments(ax) == [_segment(p, 2) for p in scored for _ in (0, 1)]
    legend = {line.get_label(): (line.get_color(), line.get_linestyle(), line.get_linewidth(),
                                 line.get_marker()) for line in figs[-1].legends[0].get_lines()}
    assert {p: legend[p] for p in POLICIES} == {p: _segment(p, 2)[:4] for p in POLICIES}


POLICIES = ("contact", "novelty_recent", "prederror_cap50")


def _segment(policy, n):
    """A policy's curve on a stage of n points: (colour, line style, width, marker, marker face,
    n), a 1-pt line in its parent's colour, solid or a refinement's dashed, alone save a lone
    point's marker, filled or a refinement's hollow."""
    parent = policy.split("_")[0]
    colour = R.CATEGORICAL[R.ORDER.index(parent)]
    face = colour if policy == parent else R.SURFACE
    return colour, "-" if policy == parent else "--", 1, "o" if n == 1 else "None", face, n


def _segments(ax):
    """The policies' curves in a panel, a line per stage in drawing order, as _segment gives
    them."""
    colours = {_segment(p, 2)[0] for p in POLICIES}
    return [(line.get_color(), line.get_linestyle(), line.get_linewidth(), line.get_marker(),
             line.get_markerfacecolor(), len(line.get_xdata()))
            for line in ax.get_lines() if line.get_color() in colours]


def test_released_and_oracle_draw_each_stage(tmp_path, monkeypatch):
    run = _run(tmp_path / "released-square_growing", shapes=("square",))
    assert R.released(run) == {"success": {0: 1, 1: 3},  # step 400's file last
                               "heldout": {0: F32(0.10), 1: F32(0.50)}}
    oracle = _oracle(tmp_path / "oracle")
    assert R.oracle(oracle, "square_growing") == {0: [True] * 3 + [False], 1: [True] * 4}
    other = _oracle(tmp_path / "other", OmegaConf.load(ENV_DIR / "square_circle.yaml"))
    with pytest.raises(AssertionError, match="not square_growing's oracle"):
        R.oracle(other, "square_growing")
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    R.figure(tmp_path / "step0", [f"released:square_growing={run}",
                                  f"oracle:square_growing={oracle}",
                                  "pending:square_circle_kick=pending"])
    assert (tmp_path / "step0.png").exists()
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes[0::2]  # square_growing's
    legend = [t.get_text() for t in success.get_legend().get_texts()]
    assert legend == ["released 1 · 3", "oracle 3 · 4"]
    widths = [line.get_linewidth() for line in success.get_legend().get_lines()]
    assert widths == [0.75, 0.6]  # released, oracle: half a curve's width or less
    assert [c.get_linewidth()[0] for c in success.collections] == [0.75] * 2 + [0.6] * 2
    assert contact1.axison and not contact2.axison  # one object: no object 2


def test_seeds_draw_their_mean_in_a_min_max_band(tmp_path, monkeypatch):
    seeds = [_run(tmp_path / f"contact-square_growing_seed{k}", counts=counts, scale=k + 1)
             for k, counts in enumerate(((1, 2, 4), (1, 4, 1), (1, 3, 1)))]
    one = _run(tmp_path / "novelty-square_growing_seed0")  # 1, 2, 3 successes; one seed
    figs = []
    monkeypatch.setattr(R.plt, "close", figs.append)
    args = [f"contact:square_growing={run}" for run in seeds] + [f"novelty:square_growing={one}"]
    R.figure(tmp_path / "seeds", args)
    success, heldout, mean, std, contact1, contact2 = figs[-1].axes
    assert [t.get_text() for t in success.texts] == ["grow", "2 (n=3)", "3 (n=1)"]
    assert _means(success) == [([0], [1]), ([200, 400], [3, 2])]  # contact: the seeds' mean
    assert _bands(success) == [{0: (1, 1)}, {200: (2, 4), 400: (1, 4)}]  # min, max; novelty none
    assert _means(heldout) == [([0], [0.1]), ([200, 400], [1.2, 1.4])]
    assert _bands(heldout) == [{0: (0.1, 0.1)}, {200: (0.6, 1.8), 400: (0.7, 2.1)}]
    assert _means(mean) == [([100, 200], [2, 20]), ([300, 400], [10, 20])]  # moves x1, x2, x3
    assert _bands(mean) == [{100: (1, 3), 200: (10, 30)}, {300: (5, 15), 400: (10, 30)}]
    assert _bands(std) == [{100: (2, 6), 200: (5, 15)}, {300: (0, 0), 400: (5, 15)}]
    for ax, ys in ((contact1, ([0.35, 0.1], [0.2, 0])), (contact2, ([0, 0], [0.5, 1]))):
        curve = [([100, 200], ys[0]), ([300, 400], ys[1])]  # the same contacts in every seed
        assert _means(ax) == curve
        assert _bands(ax) == [{x: (y, y) for x, y in zip(*c)} for c in curve]  # of no width
    (seeds[2] / "success" / "step400.npz").unlink()  # a seed still scoring
    with pytest.raises(AssertionError, match="seeds with other steps: success"):
        R.figure(tmp_path / "seeds", args)


def _means(ax):
    """Contact's curve in a panel, a (steps, values) per stage, rounded to 6 places."""
    colour = _segment("contact", 2)[0]
    return [(list(line.get_xdata()), [round(float(v), 6) for v in line.get_ydata()])
            for line in ax.get_lines() if line.get_color() == colour]


def _bands(ax):
    """A panel's bands, one per stage in drawing order: {step: (min, max)}, rounded to 6
    places."""
    bands = []
    for c in ax.collections:
        if isinstance(c, PolyCollection):
            v = c.get_paths()[0].vertices
            ys = {x: v[v[:, 0] == x, 1] for x in np.unique(v[:, 0])}
            bands.append({int(x): (round(y.min(), 6), round(y.max(), 6)) for x, y in ys.items()})
    return bands


SQUARE = OmegaConf.to_container(OmegaConf.load(ENV_DIR / "square.yaml"))
RENDER = R._Column.render  # unpatched, as each video's recorder wraps it


def _table(n, episode_len, reached=(), kicks=(), x0=100, eval_=False):
    """n rows of a square world, episodes of episode_len rows: the agent moves 2 px an env step
    from x0, the block stays; reached: the rows that end at the goal; kicks: (row, env step). An
    eval's step is the replan, from 0 per episode; it has no contacts, kicks or put-backs."""
    x = x0 + 2.0 * (FS * np.arange(n)[:, None] + np.arange(FS + 1))
    states = np.zeros((n, FS + 1, 7), np.float32)
    states[..., 0], states[..., 1], states[..., 2:5] = x, 100, (300, 300, 0)
    table = {"episode": np.arange(n) // episode_len,
             "step": np.arange(n) % episode_len if eval_ else np.arange(1, n + 1),
             "stage": np.zeros(n, int), "goal": np.tile([[256, 256, 200, 200, 1, 0, 0]], (n, 1)),
             "start": np.tile(states[:1, 0], (n, 1)), "seed": np.zeros(n, int),
             "states": states, "actions": np.zeros((n, FS, 2), np.float32),
             "reached": np.isin(np.arange(n), reached), "planned": np.zeros(n, bool)}
    if not eval_:
        k = np.zeros((n, FS, 1, 2), np.float32)
        for i, j in kicks:
            k[i, j, 0] = 0.5, 40.0  # a direction, rad, and a speed, px/s
        table |= {"contacts": np.full((n, FS, 3, 3, 2), np.nan, np.float32), "kicks": k,
                  "put_backs": np.zeros((n, FS, 1, 2), np.float32)}
    return table


def _video_run(path, table, eval_=False, reset="never", max_iter=None, policy=None, cem=None):
    """A square world's run dir: its config (policy: its policy block; contact's by default),
    and the table as its trajectory (as an eval's success/step10.npz: that file's path; with
    max_iter, a variant's that sets it); the table's cem_* fields go on its planned rows, in
    order; cem: {row: its cem_* fields}, added."""
    (path / ".hydra").mkdir(parents=True)
    cfg = {"seed": 0, "policy": policy or {"name": "contact"}, "environment": SQUARE,
           "reset": reset}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    env = {"name": "pushobj", "args": [], "kwargs": {"with_velocity": True, "with_target": True}}
    (path / "hydra.yaml").write_text(yaml.safe_dump({"env": env, "frameskip": FS}))
    n = len(table["step"])
    cem_i = np.cumsum(table.get("planned", np.zeros(n, bool))) - 1  # a planned row's cem_* index
    rows = [{k: v[cem_i[i]] if k.startswith("cem_") else v[i] for k, v in table.items()
             if not k.startswith("cem_") or table["planned"][i]} | (cem or {}).get(i, {})
            for i in range(n)]
    if not eval_:
        save_trajectory(path, rows)
        return path
    episodes = np.unique(table["episode"])
    success = [bool(table["reached"][table["episode"] == e].any()) for e in episodes]
    out = path / "success"
    if max_iter is not None:
        out = out / "v"
        save_config(out / "config.yaml", {"seed": 100, "plan_cfg": "adajepa_plan_cem_pushobj.yaml",
                                          "planner": {"max_iter": max_iter},
                                          "record_trajectory": False})
    return save_success(out / "step10.npz", success, rows, ckpt_step=10, ckpt_stage=0)


def _render(monkeypatch, argv):
    """The video's frames, and the agent x of the state each draws."""
    shown = []

    def record(col, i, state):
        shown.append(float(state[0]))
        return RENDER(col, i, state)

    monkeypatch.setattr(R._Column, "render", record)
    video, _ = R.video(["x.mp4", *argv])
    return list(video.frames(0, video.n)), shown


def test_frames_show_the_rows_states(tmp_path, monkeypatch):
    run = _video_run(tmp_path / "run", _table(6, 6))
    _, shown = _render(monkeypatch, [str(run), "--steps", "2-4"])
    assert shown == list(100 + 2.0 * np.arange(5, 20))  # rows 2-4, before each env step
    _, shown = _render(monkeypatch, [str(run), "--steps", "2-4", "--stride", "5"])
    assert shown == [110.0, 120.0, 130.0]  # a frame per loop step


def test_evals_rendered_apart_align_in_their_goals_slots(tmp_path, monkeypatch):
    """Goal g fills frames g * slot.. in every eval of a max_iter (4: 21 states), whatever its
    replans; past its last row it holds that row's end."""
    table = _table(6, 3, reached=[0], eval_=True)  # two goals of 3 replans, x 100 + 2 a state
    a = _video_run(tmp_path / "a", {k: v[[0, 3, 4, 5]] for k, v in table.items()}, eval_=True,
                   max_iter=4)  # goal 0 reached at its first replan
    b = _video_run(tmp_path / "b", {k: v[:5] for k, v in table.items()}, eval_=True, max_iter=4)
    fa, xa = _render(monkeypatch, [str(a)])
    fb, xb = _render(monkeypatch, [str(b)])
    assert len(fa) == len(fb) == 2 * 21
    run = [100 + 2.0 * s for s in range(21)]  # goal 1's rows played on, state by state
    assert xa == run[:6] + [110.0] * 15 + [130 + 2.0 * s for s in range(16)] + [160.0] * 5
    assert xb == run[:16] + [130.0] * 5 + [130 + 2.0 * s for s in range(11)] + [150.0] * 10
    _, xa = _render(monkeypatch, [str(a), "--stride", "5"])  # a frame per model step
    assert xa == [100.0, 110.0, 110.0, 110.0, 110.0, 130.0, 140.0, 150.0, 160.0, 160.0]


def test_the_executed_path_stops_where_the_env_restarts(tmp_path):
    table = _table(4, 2)
    table["states"][2:, :, 0] += 1000  # the second episode restarts elsewhere
    never = R._Column(str(_video_run(tmp_path / "never", table)))
    per_task = R._Column(str(_video_run(tmp_path / "per_task", table, reset="per_task")))
    assert never.executed(0)[:, 0].tolist() == [102 + 2.0 * e for e in range(9)] + [
        1120 + 2.0 * e for e in range(11)] + [1140.0] * 5  # on into the next episode, then held
    assert per_task.executed(0)[:, 0].tolist() == [102 + 2.0 * e for e in range(10)] + [120.0] * 15


@pytest.mark.parametrize("planned", ["none", "all"])
def test_a_run_without_cem_record_draws_every_rows_executed_path(tmp_path, monkeypatch, planned):
    """A run without cem_*, converted without planned or recorded with record_trajectory off
    (every row planned): every row draws its executed path; the legend says nothing of calls."""
    table = _table(4, 4)
    if planned == "none":
        del table["planned"]
    else:
        table["planned"][:] = True
    run = _video_run(tmp_path / "run", table)
    paths, draw = [], R._draw

    def record(frame, layer, path, agent, goal, **kw):
        paths.append(path)
        return draw(frame, layer, path, agent, goal, **kw)

    monkeypatch.setattr(R, "_draw", record)
    video, _ = R.video(["x.mp4", str(run), "--cem", "--stride", str(FS)])  # a frame per row
    assert len(list(video.frames(0, video.n))) == 4 and len(paths) == 4
    assert all(np.array_equal(path, video.col.executed(i)) for i, path in enumerate(paths))
    labels = [label for row in video.rows for _, label in row]
    assert "path: the next 25 env steps' executed path" in labels
    assert not any("CEM call" in label for label in labels)


def test_a_cem_frame_draws_the_candidates_paths_in_one_panel(tmp_path, monkeypatch):
    """With --cem, one env panel, SIZE px between the title and the chart: a planned row's
    candidates' paths and its plan's marks; a row CEM did not plan, its executed path."""
    table = _table(2, 2)
    table["planned"][0] = True
    cem = {"cem_objective": "policy/contact", "cem_score": np.float32([[0, 1, 2]]),
           "cem_pos": np.tile(np.float16([400, 100]), (1, 3, FS, 1)),  # to (400, 100) from x 100
           "cem_plan": np.zeros((FS, 2 * FS), np.float32),
           "cem_plan_path": np.full((FS * FS, 2), 300, np.float32)}
    run = _video_run(tmp_path / "run", table, cem={0: cem})
    calls, draw = [], R._draw

    def record(*args, **kw):
        calls.append((args, draw(*args, **kw)))
        return calls[-1][1]

    monkeypatch.setattr(R, "_draw", record)
    video, _ = R.video(["x.mp4", str(run), "--cem", "--stride", str(FS)])  # a frame per row
    frames = list(video.frames(0, video.n))
    assert video.y_chart - video.y_panels == R.SIZE and len(calls) == len(frames) == 2
    for frame, (_, img) in zip(frames, calls):
        assert (frame[video.y_panels : video.y_chart] == img).all()
    (_, layer, path, _, _), _ = calls[0]
    y, x = np.round(np.array([100, 250]) * R.SIZE / R.ARENA_PX).astype(int)
    assert layer[y, x, 3] < 1 and np.array_equal(path, cem["cem_plan_path"])  # a path's middle
    (_, layer, path, _, _), _ = calls[1]
    assert layer is None and np.array_equal(path, video.col.executed(1))
    assert video.rows[0] == [("scale", "path: score percentile in call")]


def _border(frame, video, colour):
    """The column's panel has a border of colour all round."""
    box = frame[video.y_panels : video.y_chart, : R.SIZE]
    edges = (box[: R.BORDER], box[-R.BORDER :], box[:, : R.BORDER], box[:, -R.BORDER :])
    return all((e == colour).all() for e in edges)


def test_the_goal_border_lasts_to_the_episode_end_a_kicks_25_env_steps(tmp_path):
    run = _video_run(tmp_path / "run", _table(12, 10, reached=[7, 10], kicks=[(2, 3)]))
    video, _ = R.video(["x.mp4", str(run), "--goal"])
    frames = list(video.frames(0, video.n))
    green = [f for f, img in enumerate(frames) if _border(img, video, R.GREEN)]
    red = [f for f, img in enumerate(frames) if _border(img, video, R.RED)]
    assert green == list(range(40, 50)) + list(range(55, 60))  # rows 8-9 of goal 1, 11 of goal 2
    assert red == list(range(14, 39))  # the kick in env step 13 (row 2's fourth), then 24 more


def test_the_contact_chart_is_the_share_of_env_steps_touching(tmp_path):
    table = _table(4, 4)
    table["contacts"][1, :2, 0, 1] = table["contacts"][1, :2, 1, 0] = 50.0  # row 1's first two
    col = R._Column(str(_video_run(tmp_path / "run", table)))
    curve = R._contact_curves(col, 0, 3, 10)[0]  # the trailing 10 env steps at each state
    touched = np.r_[0, np.zeros(5), [1, 1], np.zeros(13)].cumsum()  # per state, so far
    e = np.arange(21)
    with np.errstate(invalid="ignore"):
        assert np.allclose(curve, (touched[e] - touched[np.maximum(e - 10, 0)])
                           / (e - np.maximum(e - 10, 0)), equal_nan=True)


def test_candidates_go_in_ascending_score_and_unfinite_ones_are_skipped():
    pos = np.full((1, 5, 1, 2), (384, 256), np.float16)  # paths across the panel's centre
    score = np.array([[2.0, 3.0, 1.0, 0.0, -1.0]], np.float32)
    pos[0, 3], pos[0, 4] = -40, np.nan  # off the panel, away from the centre; not finite
    agent, c = np.array([128.0, 256.0]), R.SIZE // 2  # the centre's px
    a = 1 - R._layer(pos[:, :1], score[:, :1], agent)[c, c, 3]  # a path's opacity there
    layer = R._layer(pos, score, agent)
    r = R._ramp(np.array([3, 4, 5]) / 5)  # the drawn three's colours, ascending rank
    assert a > 0
    want = (r[0] * a * (1 - a) + r[1] * a) * (1 - a) + r[2] * a
    assert np.allclose(layer[c, c], [*want, (1 - a) ** 3])


def test_goal_distance_is_the_success_checks():
    """Per object, the position error and the angle error (a circle's none) are the env's own:
    its margin is their worst share of the tolerances (20 px, 20 deg), its success all under."""
    env = PushTWrapper(with_velocity=True)
    env.update_env({"objects": [{"shape": "square"}, {"shape": "circle"}]})
    rng = np.random.default_rng(0)
    goal = np.array([200, 200, 250, 260, 1.0, 300, 300, 2.0, 0, 0])
    states = goal + rng.normal(0, [9, 9, 9, 9, 0.3, 9, 9, 3, 1, 1], (200, 10))
    states[:, 4] += 2 * np.pi * rng.integers(-2, 3, 200)  # unwrapped angles
    position, angle = R.goal_distance(states, goal, ["square", "circle"])
    assert np.isnan(angle[:, 1]).all()
    share = np.nanmax(np.c_[position / 20, angle / 20], axis=1)
    checks = [env.eval_state(goal, s) for s in states]
    assert np.allclose(np.log(share), [c["margin"] for c in checks])
    assert [bool(c["success"]) for c in checks] == (share < 1).tolist()
    assert 0 < (share < 1).sum() < 200


def test_distances_of_an_eval_are_its_rows_end_states(tmp_path):
    table = _table(4, 2, reached=[1], eval_=True)
    path = _video_run(tmp_path / "a", table, eval_=True)
    position, angle = R.distances(path)
    end = table["states"][:, -1].astype(np.float64)  # agent x 110, 120, ...; the goal 256
    want = np.hypot(np.hypot(256 - end[:, 0], 256 - 100), np.hypot(200 - 300, 200 - 300))
    assert np.allclose(position[:, 0], want)
    assert np.allclose(angle[:, 0], np.degrees(1))  # the block at angle 0, the goal's 1 rad


def test_scaled_frames_keep_even_sides():
    (half,) = R._scaled([np.zeros((101, 64, 3), np.uint8)], 0.5)
    assert half.shape == (50, 32, 3)  # even sides, for yuv420p


PREDERROR = {"name": "prederror", "plan_cfg": "adajepa_plan_cem_pushobj.yaml", "warmup": 0,
             "min_replay": 32}
ITERS, SAMPLES = 3, 40  # a recorded call's iterations and samples


def _recorded(table, horizons=None, seed=0):
    """table with every row from its second on planned, each call's candidates fanned out
    from the agent (cem_pos), scores, plan and its path; horizons: the model steps per
    iteration (NaN past them, cem_horizon), else 5 every iteration."""
    rng = np.random.default_rng(seed)
    n = len(table["step"])
    table["planned"] = np.arange(n) >= 1
    m = int(table["planned"].sum())
    agent = table["states"][table["planned"], 0, :2]
    steps = rng.normal(0, 12, (m, ITERS, SAMPLES, 1, 2)).cumsum(3).repeat(FS, 3).cumsum(3)
    pos = (agent[:, None, None, None] + steps[..., :FS, :]).astype(np.float16)
    if horizons is not None:
        for i, h in enumerate(horizons):
            pos[:, i, :, h:] = np.nan
        table["cem_horizon"] = np.tile(np.array(horizons, np.int32), (m, 1))
    table["cem_pos"] = pos
    table["cem_score"] = rng.normal(size=(m, ITERS, SAMPLES)).astype(np.float32)
    table["cem_plan"] = np.zeros((m, FS, 2 * FS), np.float32)
    table["cem_plan_path"] = (agent[:, None] + 3.0 * np.arange(1, FS * FS + 1)[:, None]
                              ).astype(np.float32)
    table["cem_objective"] = np.array(["policy/prederror"] * m)
    return table


def test_a_shorter_horizon_draws_its_candidates_to_their_last_step():
    pos = np.full((1, 2, 3, 2), np.nan, np.float16)
    pos[0, 0] = [[200, 256], [240, 256], [280, 256]]  # three model steps
    pos[0, 1, :1] = [[256, 100]]  # one model step, then NaN (a shorter iteration)
    score = np.array([[0.0, 1.0]], np.float32)
    paths = R._layer(pos, score, np.full(2, 256.0))
    s = R.SIZE / R.ARENA_PX
    assert paths[round(256 * s), round(270 * s), 3] < 1  # the long path, to its third step
    assert paths[round(178 * s), round(256 * s), 3] < 1  # the short path, agent to its step
    assert paths[round(60 * s), round(256 * s), 3] == 1  # nothing past the short one's step
    assert paths[0, 0, 3] == 1  # no line to (0, 0) from a NaN step


def test_a_record_with_elites_draws_as_the_one_without(tmp_path, monkeypatch):
    """A standard call recorded with schema v2's extras (cem_elite) draws the pooled view
    pixel for pixel as the same call without them (schema v1)."""
    v1 = _recorded(_table(4, 4))
    v2 = {**v1, "cem_elite": v1["cem_score"] > 0}
    a = _video_run(tmp_path / "v1" / "run", v1, policy=PREDERROR)  # one name: one footer
    b = _video_run(tmp_path / "v2" / "run", v2, policy=PREDERROR)
    fa, _ = _render(monkeypatch, [str(a), "--cem", "--chart", "contact"])
    fb, _ = _render(monkeypatch, [str(b), "--cem", "--chart", "contact"])
    assert len(fa) == len(fb) == 4 * FS
    assert all((x == y).all() for x, y in zip(fa, fb))
    dropped = {**v1, "cem_score": v1["cem_score"][::-1].copy()}  # negative control
    c = _video_run(tmp_path / "c" / "run", dropped, policy=PREDERROR)
    fc, _ = _render(monkeypatch, [str(c), "--cem", "--chart", "contact"])
    assert not all((x == y).all() for x, y in zip(fa[FS:], fc[FS:]))


def test_an_evals_goals_play_alone_in_the_order_given(tmp_path, monkeypatch):
    table = _table(9, 3, reached=[4], eval_=True)  # goals 0, 1, 2 of 3 replans each
    run = _video_run(tmp_path / "a", table, eval_=True, max_iter=3)
    _, every = _render(monkeypatch, [str(run), "--stride", "5"])
    _, picked = _render(monkeypatch, [str(run), "--stride", "5", "--goals", "2,0"])
    slot = 4  # states 0, 5, 10, 15
    assert picked == every[2 * slot : 3 * slot] + every[:slot]
    video, _ = R.video(["x.gif", str(run), "--goals", "1", "--goal"])
    assert video.col.t["success"].tolist() == [True] and video.col.wins.tolist() == [0, 1]
    with pytest.raises(ValueError, match="no goal"):
        R.video(["x.gif", str(run), "--goals", "7"])


def test_the_iteration_view_shows_each_iteration_then_the_executed_step(tmp_path, monkeypatch):
    table = _recorded(_table(6, 6), horizons=(5, 3, 1))
    run = _video_run(tmp_path / "run", table, policy=PREDERROR)
    layers = []
    real = R._layer

    def record(pos, score, agent, rank=None):
        layers.append(pos.shape[0])
        return real(pos, score, agent, rank)

    monkeypatch.setattr(R, "_layer", record)
    video, a = R.video(["x.gif", str(run), "--iterations", "--fps", "4", "--hold", "0.5"])
    assert [int(video.col.t["step"][i]) for i in video.calls] == [2, 4, 6]  # first, mid, last
    assert video.k == 30 and video.hold == 2  # top k from the plan config; 0.5 s at 4 fps
    frames = list(video.frames(0, video.n))
    assert len(frames) == 3 * ((ITERS + 1) * 2 + FS)
    per_call = [1] * ITERS + [ITERS]  # each iteration's layer, then the pooled one
    assert layers == per_call * 3  # each iteration alone, then pooled, once per call
    assert all(f.shape == frames[0].shape for f in frames)
    assert not (frames[0] == frames[2]).all()  # iteration 1, then 2
    assert (frames[0] == frames[1]).all()  # held
    elite = video._elite(int(video.col.cem[video.calls[0]]))
    assert elite.sum(1).tolist() == [min(30, SAMPLES)] * ITERS
    labels = " ".join(label for row in video.rows for _, label in row)
    assert "elite (top 30)" in labels and "standard CEM" in labels
    assert "CEM from loop step 2; before: random actions until its replay holds 32" in labels


def test_the_footer_names_the_planner_in_model_steps(tmp_path):
    shrink = {**PREDERROR, "cem": {"horizon": 100, "horizon_schedule": [100, 75, 50, 25]}}
    run = _video_run(tmp_path / "run", _recorded(_table(4, 4)), policy=shrink)
    assert R._Column(str(run)).planner() == "CEM: horizon 20 model steps, horizons 20-15-10-5"
    dns = _video_run(tmp_path / "dns", _recorded(_table(4, 4)), policy={**PREDERROR,
                                                                         "cem": {"dns_k": 3}})
    assert R._Column(str(dns)).planner() == "CEM: DNS search, k 3"
    # the arms' configs (#77) write every key, the unused ones null: a null names nothing
    fixed = _video_run(tmp_path / "fixed", _recorded(_table(4, 4)), policy={**PREDERROR, "cem": {
        "horizon": 100, "horizon_schedule": None, "dns_k": None}})
    assert R._Column(str(fixed)).planner() == "CEM: horizon 20 model steps"
    none = _video_run(tmp_path / "none", _recorded(_table(4, 4)), policy={**PREDERROR, "cem": {
        "horizon": None, "horizon_schedule": None, "dns_k": None}})
    assert R._Column(str(none)).planner() == "standard CEM"


def test_a_contact_run_says_it_plans_with_no_exploration_cem(tmp_path):
    run = _video_run(tmp_path / "run", _table(4, 4))
    video, _ = R.video(["x.gif", str(run), "--cem", "--source", "job 123"])
    labels = [label for row in video.rows for _, label in row]
    assert "planner: none, contact: no exploration CEM" in labels and "job 123" in labels
    assert "playback: 5 frames/s, 1 env step a frame: 0.5x real time" in " ".join(labels)


def test_a_run_rendered_in_part_counts_its_episodes_from_the_start(tmp_path):
    """--steps loads the files it needs, the contact window's before them; the title's count of
    reached episodes and the border still read the whole run."""
    table = _table(12, 4, reached=[1, 5])  # episodes 0-2 (loop steps 1-4, 5-8, 9-12)
    run = tmp_path / "run"
    _video_run(run, {k: v[:6] for k, v in table.items()})  # steps1-6.npz
    save_trajectory(run, [{k: v[i] for k, v in table.items()} for i in range(6, 12)])
    whole, _ = R.video(["x.gif", str(run), "--goal"])
    part, _ = R.video(["x.gif", str(run), "--goal", "--steps", "10-12", "--window", "1"])
    assert part.col.t["step"].tolist() == list(range(7, 13))  # one file of two
    assert part.col.wins.tolist() == whole.col.wins.tolist() == [0, 1, 2, 2]
    rows = np.searchsorted(whole.col.t["step"], part.col.t["step"])
    assert np.array_equal(part.col.before, whole.col.before[rows])
    near, _ = R.video(["x.gif", str(run), "--steps", "10-12", "--window", "100"])
    assert near.col.t["step"].tolist() == list(range(1, 13))  # the window reaches file one


def test_a_goal_given_twice_is_refused(tmp_path):
    run = _video_run(tmp_path / "a", _table(6, 3, eval_=True), eval_=True, max_iter=3)
    with pytest.raises(ValueError, match="twice"):
        R.video(["x.gif", str(run), "--goals", "1,1"])


def test_an_inf_step_skips_its_candidate_a_nan_one_ends_it():
    pos = np.full((1, 2, 2, 2), np.nan, np.float16)
    pos[0, 0] = [[400, 100], [np.inf, 100]]  # float16's overflow in an unclipped eval
    pos[0, 1, 0] = [100, 400]  # then NaN: the end of a shorter horizon
    layer = R._layer(pos, np.array([[1.0, 0.0]], np.float32), np.full(2, 100.0))
    s = R.SIZE / R.ARENA_PX
    assert layer[round(100 * s), round(250 * s), 3] == 1  # the inf one skipped whole
    assert layer[round(250 * s), round(100 * s), 3] < 1  # the NaN-ended one drawn


def test_a_row_without_a_call_says_why(tmp_path, monkeypatch):
    """Before the first call: no call yet; a contact phase of prederror_contact (#76's
    contact_play): contact play, no exploration CEM; any other: no CEM call."""
    table = _recorded(_table(6, 6))
    table["planned"][3:5] = False
    for k in ("cem_pos", "cem_score", "cem_plan", "cem_plan_path", "cem_objective"):
        table[k] = table[k][[0, 1, 4]]  # the planned rows 1, 2 and 5's
    table[R.CONTACT_PLAY] = np.isin(np.arange(6), [3])
    monkeypatch.setitem(trajectory.COLUMNS["trajectory"], R.CONTACT_PLAY, np.bool_)  # #76's
    col = R._Column(str(_video_run(tmp_path / "run", table, policy=PREDERROR)))
    assert [col.no_call(i) for i in (0, 3, 4)] == [
        R.NO_CALL, "contact play, no exploration CEM", "no CEM call: executed path"]


def _latents_file(path, eval_file, table, scale=1.0):
    """An eval_latents.py file of the eval's goals: per env step, its states from the rows,
    visual MSE = scale * the env step, proprio MSE = 1000 + the env step."""
    import hashlib
    out = {k: [] for k in ("episode", "env_step", "visual_mse", "proprio_mse", "state")}
    for g in np.unique(table["episode"]):
        rows = np.flatnonzero(table["episode"] == g)
        st = np.concatenate([table["states"][rows[0]]] + [table["states"][r][1:] for r in rows[1:]])
        n = len(st)
        out["episode"].append(np.full(n, g))
        out["env_step"].append(np.arange(n))
        out["visual_mse"].append(scale * np.arange(n, dtype=float))
        out["proprio_mse"].append(1000.0 + np.arange(n))
        out["state"].append(st)
    sha = hashlib.sha256(open(eval_file, "rb").read()).hexdigest()
    np.savez(path, **{k: np.concatenate(v) for k, v in out.items()}, eval_sha256=sha,
             ckpt_sha256="c" * 64, commit="d" * 40)
    return path


def test_the_latent_plots_follow_the_frames_env_step(tmp_path, monkeypatch):
    """Goal 1 of an eval of max_iter 4 (21 states a slot) has 2 replans (11 env steps): frame s
    shows env step min(s, 10), so its latents are those of that step, held past the end; the
    four plots share one cursor column."""
    table = _table(6, 3, eval_=True)  # goals 0 and 1 of 3 replans
    table = {k: v[[0, 1, 2, 3, 4]] for k, v in table.items()}  # goal 1: 2 replans
    ev = _video_run(tmp_path / "a", table, eval_=True, max_iter=4)
    lat = _latents_file(tmp_path / "lat.npz", ev, table)
    drawn = []
    real = R._Video._latent_chart

    def record(self, img, values, plots):
        drawn.append([np.asarray(v) for v in values])
        return real(self, img, values, plots)

    monkeypatch.setattr(R._Video, "_latent_chart", record)
    video, _ = R.video(["x.gif", str(ev), "--goal", "--cem", "--chart", "distance",
                        "--goals", "1,0", "--latents", str(lat)])
    frames = list(video.frames(0, video.n))
    assert len(frames) == 2 * 21 and len(drawn) == 2
    want = np.minimum(np.arange(21), 10.0)  # goal 1's env step at each frame of its slot
    assert np.array_equal(drawn[0][0], want) and np.array_equal(drawn[0][1], 1000 + want)
    assert np.array_equal(drawn[1][0], np.minimum(np.arange(21), 15.0))  # goal 0: 3 replans
    strip = frames[5][video.y_chart : video.y_legend]
    cols = [np.flatnonzero((strip[y] == R.INK).all(1)) for y in range(len(strip))]
    cursor = {int(c[0]) for c in cols if len(c) == 1}
    assert len(cursor) == 1  # one cursor column through every plot
    other = _latents_file(tmp_path / "other.npz", ev, table)
    np.savez(other, **{**dict(np.load(other)), "eval_sha256": "0" * 64})
    with pytest.raises(ValueError, match="another eval"):
        R.video(["x.gif", str(ev), "--chart", "distance", "--latents", str(other)])


def test_a_call_without_cem_horizon_has_its_record_width_every_iteration(tmp_path):
    """A standard run records no cem_horizon: each iteration's horizon is cem_pos's T (5 model
    steps here), not its samples (40)."""
    run = _video_run(tmp_path / "run", _recorded(_table(6, 6)), policy=PREDERROR)
    video, _ = R.video(["x.gif", str(run), "--iterations"])
    k = int(video.col.cem[video.calls[0]])
    assert "cem_horizon" not in video.col.t and video._horizons(k).tolist() == [FS] * ITERS


def test_the_no_call_legend_counts_the_shown_rows_alone(tmp_path):
    """Rows without a call before --steps (a random start) put no "no CEM call" line in the
    legend of a window CEM planned throughout; a window with one does."""
    run = _video_run(tmp_path / "run", _recorded(_table(6, 6)), policy=PREDERROR)  # row 0 not
    labels = lambda v: [label for row in v.rows for _, label in row]  # noqa: E731
    shown, _ = R.video(["x.gif", str(run), "--cem", "--steps", "3-6"])
    assert not any(x.startswith("no CEM call") for x in labels(shown))
    whole, _ = R.video(["x.gif", str(run), "--cem"])
    assert any(x.startswith("no CEM call") for x in labels(whole))


def test_dns_labels_say_what_cem_elite_holds_and_ring_carried_parents_when_recorded(tmp_path):
    """Under DNS cem_elite marks new parents (not the elites that refit the draw) and sample 0
    is the elites' mean; carried parents are ringed only when cem_carried is recorded, and the
    legend says so either way."""
    def run(name, carried):
        table = _recorded(_table(4, 4))
        m = len(table["cem_score"])
        table["cem_dns"] = np.full((m, ITERS, SAMPLES), np.inf, np.float32)
        table["cem_elite"] = np.zeros((m, ITERS, SAMPLES), bool)
        table["cem_elite"][:, :, 0] = True
        if carried:
            table["cem_carried"] = np.zeros((m, ITERS, SAMPLES), bool)
            table["cem_carried"][:, :, 1] = True
        return R.video(["x.gif", str(_video_run(tmp_path / name, table, policy={
            **PREDERROR, "cem": {"dns_k": 3}})), "--iterations"])[0]

    labels = lambda v: [label for row in v.rows for _, label in row]  # noqa: E731
    for v, ring, ringed in ((run("new", False), "new DNS parent (carried ones not drawn)", [0]),
                            (run("all", True), "DNS parent, new or carried", [0, 1])):
        assert ring in labels(v) and "sample 0: the elites' mean" in labels(v)
        assert not any("best so far" in x or "makes the next draw" in x for x in labels(v))
        assert np.flatnonzero(v._elite(0)[0]).tolist() == ringed


def test_an_invalid_candidate_is_not_drawn_and_leaves_the_others_ranks_as_they_were(tmp_path):
    """DNS's invalid candidate (NaN score or prediction: no finite score) is left out of the
    call's percentiles, its layer, the score chart, and named in the legend; rankdata alone
    would turn the whole call's ranks NaN."""
    score = np.array([[0.0, np.nan, 2.0, 1.0]], np.float32)
    r = R._percentile(score)
    assert np.isnan(r[0, 1]) and np.allclose(r[0, [0, 2, 3]], np.array([1, 3, 2]) / 3)
    pos = np.full((1, 4, 1, 2), np.nan, np.float16)
    for s_, (x, y) in enumerate(((400, 100), (100, 400), (400, 400), (100, 100))):
        pos[0, s_, 0] = (x, y)
    layer = R._layer(pos, score, np.full(2, 256.0))
    s = R.SIZE / R.ARENA_PX
    mid = lambda x, y: (round((256 + y) / 2 * s), round((256 + x) / 2 * s))  # noqa: E731
    assert layer[mid(100, 400) + (3,)] == 1  # the invalid one: no path
    assert all(layer[mid(x, y) + (3,)] < 1 for x, y in ((400, 100), (400, 400), (100, 100)))
    table = _recorded(_table(4, 4))
    table["cem_score"][1, 2, 5] = np.nan
    run = _video_run(tmp_path / "run", table, policy=PREDERROR)
    labels = lambda v: [label for row in v.rows for _, label in row]  # noqa: E731
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        v, _ = R.video(["x.gif", str(run), "--cem"])
        assert len(list(v.frames(0, v.n))) == v.n
        it, _ = R.video(["x.gif", str(run), "--iterations", "--calls", "3"])  # row 2: call 1
        assert len(list(it.frames(0, it.n))) == it.n
    assert "invalid candidate (NaN score or prediction): not drawn" in labels(it)
    assert "invalid candidate (NaN score or prediction): not drawn" in labels(v)
    clean = _video_run(tmp_path / "clean", _recorded(_table(4, 4)), policy=PREDERROR)
    assert not any("invalid" in x for x in labels(R.video(["x.gif", str(clean), "--cem"])[0]))


def test_under_dns_a_minus_inf_cem_dns_marks_a_finite_scored_candidate_invalid(tmp_path):
    """cem-variants 69f3f7c: invalid = no finite cem_score, or cem_dns -inf (a NaN prediction
    under an objective that leaves it out of the score); +inf (nothing fitter) stays valid."""
    table = _recorded(_table(4, 4))
    m = len(table["cem_score"])
    table["cem_dns"] = np.zeros((m, ITERS, SAMPLES), np.float32)
    table["cem_dns"][1, 2, 5] = -np.inf  # finite score, NaN prediction
    table["cem_dns"][1, 2, 6] = np.inf
    table["cem_elite"] = np.zeros((m, ITERS, SAMPLES), bool)
    run = _video_run(tmp_path / "run", table, policy={**PREDERROR, "cem": {"dns_k": 3}})
    v, _ = R.video(["x.gif", str(run), "--iterations", "--calls", "3"])
    score = v.col.score(1)
    assert np.isfinite(table["cem_score"][1, 2, 5]) and np.isnan(score[2, 5])
    assert np.isnan(score).sum() == 1 and score[2, 6] == table["cem_score"][1, 2, 6]
    assert "invalid candidate (NaN score or prediction): not drawn" in [
        label for row in v.rows for _, label in row]
    assert len(list(v.frames(0, v.n))) == v.n


def test_an_evals_held_states_are_named_in_the_header_and_faded_in_the_plots(tmp_path,
                                                                             monkeypatch):
    """Goal 1 (2 replans: env steps 0-10 in a 21-state slot): frames 11-20 hold step 10; their
    header says so, and each plot right of x = 10 is washed toward white, left of it not."""
    table = _table(6, 3, eval_=True)
    table = {k: v[[0, 1, 2, 3, 4]] for k, v in table.items()}
    ev = _video_run(tmp_path / "a", table, eval_=True, max_iter=4)
    lat = _latents_file(tmp_path / "lat.npz", ev, table)
    headers, real = [], R._Video._frame

    def record(self, base, header, *args):
        headers.append(header[1])
        return real(self, base, header, *args)

    monkeypatch.setattr(R._Video, "_frame", record)
    video, _ = R.video(["x.gif", str(ev), "--goal", "--cem", "--chart", "distance",
                        "--goals", "1", "--latents", str(lat)])
    frames = list(video.frames(0, video.n))
    assert headers[10].endswith("env step 10/20") and "held" not in headers[10]
    assert headers[15].endswith("env step 10 held (15/20)")
    plot = R._Plot(0, 20, (0, 20), (0, 1))
    img = np.zeros((20, R.SIZE, 3), np.uint8)
    R._fade(img, plot, 10)
    cut = plot.col(10) + 1
    assert (img[:, :cut] == 0).all() and (img[:, cut : R.LEFT + R.PW] == 153).all()
    labels = [label for row in video.rows for _, label in row]
    assert "faded: after the episode ended, its" in labels and len(frames) == 21


def test_a_legend_line_fits_the_panel_and_a_long_tag_breaks_inside_it():
    """Each wrapped line fits SIZE - 16 px at 0.4; a word wider than that (a long tag) is cut
    into pieces that rejoin it; short words stay whole."""
    tag = "tag sweep/2026-12-05-prederror-contact-head-with-a-much-longer-name-than-fits (a84b5c5)"
    lines = R._wrap(tag)
    assert all(R._text_w(line, 0.4) <= R.SIZE - 16 for line in lines) and len(lines) > 1
    assert "".join(lines).replace(" ", "") == tag.replace(" ", "")
    assert R._wrap("a b c") == ["a b c"]


def test_a_long_policy_title_shrinks_to_leave_the_seed_clear(tmp_path, monkeypatch):
    """An eval title too wide for the panel beside its seed is drawn at a smaller size; a short
    one at 0.5."""
    table = _table(6, 3, eval_=True)
    ev = _video_run(tmp_path / "a", table, eval_=True, max_iter=4)
    calls = []
    monkeypatch.setattr(R, "_text", lambda img, s, y, size=0.5, *a: calls.append((s, size)))
    video, _ = R.video(["x.gif", f"{ev}=prederror_contact_headcontact_long", "--goal"])
    video._title(0, 0)
    (t, size), (s, _) = calls[-2:]
    assert s.startswith("seed") and size < 0.5
    assert R._text_w(t, size) <= R.SIZE - 6 - 8 - R._text_w(s, 0.4) - 8 + 1
    calls.clear()
    video, _ = R.video(["x.gif", f"{ev}=goal", "--goal"])
    video._title(0, 0)
    assert calls[-2][1] == 0.5


def test_mixed_horizons_rank_within_their_own_horizon_and_the_legend_says_so(tmp_path):
    """A shrinking call (horizons 5, 3, 3, 1, ...): each candidate's percentile is among the
    iterations of its own horizon alone, so the best of each horizon reaches 1; the legend says
    so, and the iteration view's chart draws a dashed line at each horizon change."""
    horizons = [5, 3, 3] + [1] * (ITERS - 3)
    table = _recorded(_table(4, 4), horizons=horizons)
    table["cem_score"][:, 0] -= 100  # the long horizon's scores far below: a sum over more steps
    run = _video_run(tmp_path / "run", table, policy=PREDERROR)
    col = R._Column(str(run))
    assert col.mixed_horizons()
    r = col.rank(0)
    for h in set(horizons):
        g = np.asarray(horizons) == h
        assert r[g].max() == 1.0 and np.isclose(r[g].min(), 1 / (g.sum() * SAMPLES))
    assert R._percentile(col.score(0))[0].max() < 1.0  # pooled, the long horizon never tops
    video, _ = R.video(["x.gif", str(run), "--iterations"])
    labels = " ".join(label for row in video.rows for _, label in row)
    assert "path: percentile in horizon" in labels and "dashed: the horizon changes" in labels
    mark = 8 + 80 + R._text_w("100", 0.36)  # where the scale row's label starts
    assert all(mark + R._text_w(label, 0.4) <= R.SIZE - 4
               for row in video.rows for m, label in row if m == "scale")
    plot = R._Plot(R.TOP, R.PH_SCORE, (1, ITERS), (-200.0, 10.0))
    img = video._score_chart(0, plot)
    cx = int(round((plot.col(1) + plot.col(2)) / 2))  # between iterations 1 and 2 (5 -> 3)
    same = int(round((plot.col(2) + plot.col(3)) / 2))  # between 2 and 3 (3 -> 3): no line
    column = img[plot.y0 : plot.y0 + plot.ph]
    assert (column[:, cx] == R._rgb(R.MUTED_HEX)).all(1).sum() >= plot.ph // 3
    assert not (column[:, same] == R._rgb(R.MUTED_HEX)).all(1).any()
    fixed = _video_run(tmp_path / "fixed", _recorded(_table(4, 4)), policy=PREDERROR)
    video, _ = R.video(["x.gif", str(fixed), "--cem"])
    labels = " ".join(label for row in video.rows for _, label in row)
    assert not R._Column(str(fixed)).mixed_horizons() and "score percentile in call" in labels


def test_an_alternating_run_names_its_phases(tmp_path):
    """prederror_contact (#76) alternates contact and explore chunks (loop steps): the footer
    names them, their order and the head's gate, in place of the warm-up's words."""
    duty = {**PREDERROR, "name": "prederror_contact_dns10", "explore_chunks": 225,
            "contact_chunks": 25, "contact_first": True, "head_contact_only": True,
            "cem": {"dns_k": 3}}
    col = R._Column(str(_video_run(tmp_path / "duty", _recorded(_table(4, 4)), policy=duty)))
    assert col.warmup() == ("CEM from loop step 2; phases (loop steps, repeating): contact 25, "
                            "explore 225; head trains in contact phases only")
    assert col.planner() == "CEM: DNS search, k 3"
    half = {**PREDERROR, "name": "prederror_contact", "explore_chunks": 25, "contact_chunks": 25}
    col = R._Column(str(_video_run(tmp_path / "half", _recorded(_table(4, 4)), policy=half)))
    assert col.warmup().endswith("explore 25, contact 25; head trains in both phases")
    novelty = {**PREDERROR, "name": "novelty_contact50", "explore_chunks": 25,
               "contact_chunks": 25}
    col = R._Column(str(_video_run(tmp_path / "nov", _recorded(_table(4, 4)), policy=novelty)))
    assert col.warmup().endswith("phases (loop steps, repeating): explore 25, contact 25")
    assert col.no_call(0) == R.NO_CALL  # before the first call
    late = [i for i in range(len(col.t["step"])) if col.t["step"][i] >= col.first_call]
    assert col.no_call(late[0]) == "contact play, no exploration CEM"  # no #76 column


def _with_sources(table):
    """table's calls with cem_source: in iteration 1, sample 1 radial, sample 2 contact rule,
    the rest the ordinary search; later iterations all 0 (the recorder labels iteration 1)."""
    src = np.zeros(table["cem_score"].shape, np.uint8)
    src[:, 0, 1], src[:, 0, 2] = 1, 2
    return {**table, "cem_source": src}


def test_first_iteration_proposals_are_marked_and_counted(tmp_path, monkeypatch):
    monkeypatch.setitem(trajectory.COLUMNS["trajectory"], "cem_source", np.uint8)
    plain = _recorded(_table(6, 6))
    a = _video_run(tmp_path / "a" / "run", plain, policy=PREDERROR)
    b = _video_run(tmp_path / "b" / "run", _with_sources(plain), policy=PREDERROR)
    args = ["x.gif", "--iterations", "--fps", "4", "--hold", "0.5"]
    va, _ = R.video([args[0], str(a), *args[1:]])
    vb, _ = R.video([args[0], str(b), *args[1:]])
    fa, fb = list(va.frames(0, va.per_call)), list(vb.frames(0, vb.per_call))
    hold = vb.hold
    # the legend grows, so the frames differ in height: compare the env panels
    y0, y1 = vb.y_panels, vb.y_chart
    assert (va.y_panels, va.y_chart) == (y0, y1)
    assert not (fa[0][y0:y1] == fb[0][y0:y1]).all()  # iteration 1: the marks and the counts
    # iteration 2 shows no proposal: the same panel
    assert (fa[hold][y0:y1] == fb[hold][y0:y1]).all()
    pooled = ITERS * hold
    assert not (fa[pooled][y0:y1] == fb[pooled][y0:y1]).all()  # pooled: marked too
    labels = " ".join(label for row in vb.rows for _, label in row)
    assert "radial push" in labels and "contact-rule push" in labels
    assert "contact not guaranteed" in labels
    assert "radial push" not in " ".join(label for row in va.rows for _, label in row)


def test_a_proposal_mark_sits_at_its_path_end():
    pos = np.full((3, 2, 2), np.nan)
    pos[:, 0] = [[100, 100], [300, 100], [100, 300]]
    pos[1, 1] = [400, 400]  # the radial one ends here
    panel = np.full((R.SIZE, R.SIZE, 3), 255, np.uint8)
    R._mark_sources(panel, pos, np.array([0, 1, 2], np.uint8), np.zeros(3))
    s = R.SIZE / R.ARENA_PX
    x, y = round(400 * s), round(400 * s)
    assert (panel[y - 6 : y + 7, x - 6 : x + 7] < 128).any()  # the square's outline
    assert (panel[round(100 * s) - 6 : round(100 * s) + 7, round(100 * s) - 6 : round(100 * s) + 7]
            == 255).all()  # the search's sample 0: unmarked
    bad = np.full((R.SIZE, R.SIZE, 3), 255, np.uint8)  # an invalid score: unmarked
    R._mark_sources(bad, pos, np.array([0, 1, 0], np.uint8), np.array([0, np.nan, 0]))
    assert (bad == 255).all()
    assert R._source_counts(np.array([0, 0, 1, 2, 2])) == (
        "iteration 1: 2 search, 1 radial, 2 contact rule")


def test_a_refinement_of_any_depth_takes_its_parents_colour():
    """The campaign's arm names nest variants: each maps to its ORDER parent."""
    for name in ("prederror", "prederror_fixed4x", "prederror_contact_dns50",
                 "prederror_heuristic_dns", "prederror_contact_dns50_replay",
                 "disagree_ensemble", "disagree_ensemble_big"):
        assert R._parent(name) in R.ORDER, name
    assert R._parent("prederror_heuristic_dns") == "prederror"
    assert R._parent("disagree_ensemble_big") == "disagree_ensemble"
    assert R._parent("mystery_policy") not in R.ORDER  # still refused by name
