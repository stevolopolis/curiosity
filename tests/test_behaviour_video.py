"""analysis/behaviour_video.py draws each frame from its trajectory row: a run's loop steps a
frame per env step, an eval's episodes back to back, a column whose rows stop early holding its
last row's end; a row's executed path, stopping where the env restarts; the green border from
the end of the row that reached the goal to its episode's end, the red one for 25 env steps
after a kick; and the candidates in ascending score rank, the best on top, one off the panel or
not finite skipped."""

import numpy as np
import yaml
from omegaconf import OmegaConf

from analysis import behaviour_video as V

FS, D = 5, 7  # env steps per row; a square world's state: agent xy, block x y angle, agent v
SQUARE = OmegaConf.to_container(OmegaConf.load("conf/online/environment/square.yaml"))


def _table(n, episode_len, reached=(), kicks=(), x0=100, eval_=False):
    """n rows of a square world, episodes of episode_len rows: the agent moves 2 px an env step
    from x0, the block stays; reached: the rows that end at the goal; kicks: (row, env step). An
    eval's step is the replan, from 0 per episode."""
    x = x0 + 2.0 * (FS * np.arange(n)[:, None] + np.arange(FS + 1))
    states = np.zeros((n, FS + 1, D), np.float32)
    states[..., 0], states[..., 1], states[..., 2:5] = x, 100, (300, 300, 0)
    k = np.zeros((n, FS, 1, 2), np.float32)
    for i, j in kicks:
        k[i, j, 0] = 0.5, 40.0  # a direction, rad, and a speed, px/s
    return {"episode": np.arange(n) // episode_len,
            "step": np.arange(n) % episode_len if eval_ else np.arange(1, n + 1),
            "stage": np.zeros(n, int), "goal": np.tile([[256, 256, 200, 200, 1, 0, 0]], (n, 1)),
            "start": np.tile(states[:1, 0], (n, 1)), "seed": np.zeros(n, int), "states": states,
            "actions": np.zeros((n, FS, 2), np.float32), "reached": np.isin(np.arange(n), reached),
            "contacts": np.zeros((n, FS, 1), np.int32), "kicks": k, "planned": np.zeros(n, bool)}


def _run(path, table, eval_=False, reset="never"):
    """A square world's run dir: its config, and the table as its trajectory (as an eval's
    success/step10.trajectory.npz: that file's path)."""
    (path / ".hydra").mkdir(parents=True)
    cfg = {"seed": 0, "policy": {"name": "contact"}, "environment": SQUARE, "reset": reset}
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump(cfg))
    env = {"name": "pushobj", "args": [], "kwargs": {"with_velocity": True, "with_target": True}}
    (path / "hydra.yaml").write_text(yaml.safe_dump({"env": env, "frameskip": FS}))
    n = len(table["step"])
    name = "success/step10.trajectory.npz" if eval_ else f"trajectory/steps1-{n}.npz"
    (path / name).parent.mkdir()
    np.savez(path / name, **table)
    return path / name if eval_ else path


def _shown(monkeypatch, argv):
    """Per column, the agent x of the state each frame draws."""
    shown, render = [], V._Column.render

    def record(col, i, state):
        shown.append(float(state[0]))
        return render(col, i, state)

    monkeypatch.setattr(V._Column, "render", record)
    video, _ = V._video(["x.mp4", *argv])
    n = len(list(video.frames(0, video.n)))
    return np.reshape(shown, (n, -1)).T


def test_frames_show_the_rows_states(tmp_path, monkeypatch):
    run = _run(tmp_path / "run", _table(6, 6))
    shown = _shown(monkeypatch, [str(run), "--steps", "2-4"])
    assert shown[0].tolist() == list(100 + 2.0 * np.arange(5, 20))  # rows 2-4, before each step
    early = {k: v[:3] for k, v in _table(4, 2, reached=[1], x0=500, eval_=True).items()}
    a = _run(tmp_path / "a", early, eval_=True)  # goal 1 reached at replan 1, goal 2 cut short
    b = _run(tmp_path / "b", _table(4, 2, eval_=True), eval_=True)
    shown = _shown(monkeypatch, [str(a), str(b)])
    held = [520 + 2.0 * s for s in range(5)] + [530.0] * 6  # goal 2's one row, then its end
    assert shown[0].tolist() == list(500 + 2.0 * np.arange(11)) + held  # env steps 0-10 a goal
    assert shown[1].tolist() == list(100 + 2.0 * np.arange(11)) + list(120 + 2.0 * np.arange(11))


def test_the_executed_path_stops_where_the_env_restarts(tmp_path):
    table = _table(4, 2)
    table["states"][2:, :, 0] += 1000  # the second episode restarts elsewhere
    never = V._Column(str(_run(tmp_path / "never", table)))
    per_task = V._Column(str(_run(tmp_path / "per_task", table, reset="per_task")))
    assert never.executed(0)[:, 0].tolist() == [102 + 2.0 * e for e in range(9)] + [
        1120 + 2.0 * e for e in range(11)] + [1140.0] * 5  # on into the next episode, then held
    assert per_task.executed(0)[:, 0].tolist() == [102 + 2.0 * e for e in range(10)] + [120.0] * 15


def _border(frame, video, colour):
    """The column's panel has a border of colour all round."""
    box = frame[video.y_panels : video.y_chart, : V.SIZE]
    edges = (box[: V.BORDER], box[-V.BORDER :], box[:, : V.BORDER], box[:, -V.BORDER :])
    return all((e == colour).all() for e in edges)


def test_the_goal_border_lasts_to_the_episode_end_a_kicks_25_env_steps(tmp_path):
    run = _run(tmp_path / "run", _table(12, 10, reached=[7, 10], kicks=[(2, 3)]))
    video, _ = V._video(["x.mp4", str(run), "--goal"])
    frames = list(video.frames(0, video.n))
    green = [f for f, img in enumerate(frames) if _border(img, video, V.GREEN)]
    red = [f for f, img in enumerate(frames) if _border(img, video, V.RED)]
    assert green == list(range(40, 50)) + list(range(55, 60))  # rows 8-9 of goal 1, 11 of goal 2
    assert red == list(range(14, 39))  # the kick in env step 13 (row 2's fourth), then 24 more


def test_candidates_go_in_ascending_score_and_off_the_panel_are_skipped():
    pos = np.full((1, 5, 1, 2), 256, np.float16)  # candidates ending at the panel's centre
    score = np.array([[2.0, 3.0, 1.0, 0.0, -1.0]], np.float32)
    pos[0, 3], pos[0, 4] = -40, np.nan  # off the panel; not finite
    c, a = V.SIZE // 2, V.OPACITY * V._stamp()[3, 3]  # the centre's px; a dot's opacity there
    for kind in ("dots", "paths"):
        V._layer(pos, score, np.full(2, 256.0), kind)  # draws, skipping the last two
    layer = V._layer(pos, score, np.zeros(2), "dots")
    r = V._ramp(np.array([3, 4, 5]) / 5)  # the drawn three's colours, ascending rank
    want = (r[0] * a * (1 - a) + r[1] * a) * (1 - a) + r[2] * a
    assert np.allclose(layer[c, c], [*want, (1 - a) ** 3])
