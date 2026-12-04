"""analysis/behaviour_gif.py plays a stream from any step for any length, each tile's frame and
step on the same env step, and draws a red border on the shown frame holding a kick and the next
4."""

import json

import imageio
import numpy as np
import yaml

from analysis import behaviour_gif

BITS, PX = 12, 16  # a frame shows its env step in binary, a 16 px column per bit


def _frame(env_step):
    """A frame white in the columns of env_step's set bits."""
    bits = (env_step >> np.arange(BITS)) & 1
    img = np.kron(bits[None], np.ones((6 * PX, PX))) * 255
    return np.repeat(img[..., None], 3, -1).astype(np.uint8)


def _env_step(img):
    """The env step a frame shows."""
    bits = img[3 * PX, PX // 2 :: PX, 0] > 127  # the middle of each bit's column
    return int(bits @ (1 << np.arange(BITS)))


def _run(path, policy, kicks=()):
    """A run of 3000 env steps in 3 clips, its policy, and its stream's rows of kicks (a row
    without the field, as before kicks)."""
    (path / ".hydra").mkdir(parents=True)
    (path / ".hydra" / "config.yaml").write_text(yaml.safe_dump({"policy": policy}))
    (path / "video").mkdir()
    for end in (1000, 2000, 3000):  # written as online_train.py writes them
        frames = [_frame(e) for e in range(end - 999, end + 1)]
        imageio.mimwrite(path / "video" / f"env_step{end}.mp4", frames, fps=10, codec="libx264",
                         quality=8, macro_block_size=2)
    rows = [{"kicks": [{"env_step": k} for k in steps]} for steps in kicks] + [{}]
    (path / "stream.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_a_window_from_mid_clip_shows_its_frames_and_steps(tmp_path, monkeypatch):
    run = _run(tmp_path / "goal-square", {"name": "goal", "warmup": 200})
    shown, tile = [], behaviour_gif._tile

    def record(img, label, step=None, title=None, kicked=False):
        shown.append((_env_step(img), label, step))
        return tile(img, label, step, title, kicked)

    monkeypatch.setattr(behaviour_gif, "_tile", record)
    monkeypatch.setattr(behaviour_gif, "STEPS", 130)
    behaviour_gif._stream_tiles(run, first=170)  # env steps 851 to 1500: two clips, both cut
    assert [env_step for env_step, _, _ in shown] == list(range(855, 1501, 5))
    assert [step for _, _, step in shown] == list(range(171, 301))
    assert [label for _, label, _ in shown] == ["contact (heuristic)"] * 30 + ["goal (cem)"] * 100


def test_the_border_is_red_on_each_kicks_frame_and_the_next_4(tmp_path):
    run = _run(tmp_path / "contact-square", {"name": "contact"}, kicks=[(1, 7), (60, 2998)])
    tiles = behaviour_gif._stream_tiles(run)
    red = [(tile == behaviour_gif.RED).all(-1) for tile in tiles]
    kicked = [5 * (i + 1) for i, r in enumerate(red) if r.any()]
    assert kicked == list(range(5, 31, 5)) + list(range(60, 81, 5)) + [3000]
    b = behaviour_gif.BORDER
    for i in np.array(kicked) // 5 - 1:  # red all round, b px thin
        assert red[i][:b].all() and red[i][-b:].all() and red[i][:, :b].all()
        assert red[i][:, -b:].all() and not red[i][b:-b, b:-b].any()
