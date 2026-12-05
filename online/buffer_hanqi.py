"""Hanqi's update buffers for the online phase: conf/online/buffer/*_hanqi.yaml.

online_train.py reads a buffer two ways:
- chunks(): the policy's view, passed to its observe after every chunk. The policies in
  online/ read its last entries as the newest real transitions: the chunks since the last
  clear, oldest first and newest last, and none right after a clear.
- batch(): the updater's view, passed to AdaJEPATrainer.finetune(merge=True), which joins the
  chunks end to end into one segment. So a batch's chunks follow one another in time, or the
  batch is one segment already, which the merge leaves as it is (StreamReplayBuffer's).
clear() marks a break in the stream (an intervention, or a per_task restart). A long-term store
may outlive it; chunks() may not.

A chunk is one model step: obs, a dict of (1, 2, ...) tensors (the chunk's start and end
frames), and act, (1, 1, frameskip * 2), normalized as the planners' actions.
"""

import numpy as np
import torch

from online.buffer import UpdateBuffer


class RecentBuffer(UpdateBuffer):
    """UpdateBuffer as it stands: the last N chunks since the last clear, for both views. The
    starting point for a buffer of Hanqi's: override batch() to change what the model trains
    on, and keep chunks() as it is."""


class StreamReplayBuffer(RecentBuffer):
    """The updater's view is the whole stream so far; the policy's stays RecentBuffer's.

    The stream is kept as runs of contiguous frames, each frame once, on the model's device (the
    GPU when there is one, as online_train.py places the model), so a batch is stacked there and
    needs no host copy; a 3 x 224 x 224 float32 frame takes 0.6 MB. A clear ends a run and keeps
    it. A batch is `windows` windows of `window` frames (the model's num_hist + num_pred) with
    their window - 1 actions, drawn uniformly without replacement from every run's stride-1
    windows (all of them while there are no more), stacked into one segment of shape
    (windows, window, ...). finetune(merge=True) leaves a single segment as it is, and
    wm_windows takes its one window per row. The window's last frame gets _prepare_segment's
    dummy action, as the last window of a merged recent-N batch does; no loss term reads it."""

    def __init__(self, replay_buffer, windows: int, window: int, seed: int):
        super().__init__(replay_buffer)
        self.windows, self.window = windows, window
        self._rng = np.random.default_rng(seed)
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._runs = []  # per run: {"obs": {key: [frame, ...]}, "act": [action, ...]}
        self._open = False  # whether the next chunk extends the last run

    def clear(self):
        """Break contiguity: the policy's view empties; the next chunk starts a new run."""
        super().clear()
        self._open = False

    def add(self, obs, act):
        """Append a chunk to both views: its frames after the first extend the open run, copied
        to the model's device."""
        super().add(obs, act)
        device = self._device
        if not self._open:  # a new run starts at the chunk's first frame
            self._runs.append({"obs": {k: [v[0, 0].to(device, copy=True)] for k, v in obs.items()},
                               "act": []})
            self._open = True
        run = self._runs[-1]
        for k, v in obs.items():
            run["obs"][k] += [v[0, t].to(device, copy=True) for t in range(1, v.shape[1])]
        run["act"] += [act[0, t].to(device, copy=True) for t in range(act.shape[1])]

    def batch(self):
        """The next update's ([obs], [act]): the drawn windows, stacked; None while no run holds
        a full window."""
        n = self.window
        starts = [(r, t) for r, run in enumerate(self._runs)
                  for t in range(len(run["act"]) - n + 2)]  # a run of F frames has F - n + 1
        if not starts:
            return None
        if len(starts) > self.windows:
            starts = [starts[i] for i in self._rng.choice(len(starts), self.windows,
                                                           replace=False)]
        obs = {k: torch.stack([torch.stack(self._runs[r]["obs"][k][t:t + n]) for r, t in starts])
               for k in self._runs[0]["obs"]}
        act = torch.stack([torch.stack(self._runs[r]["act"][t:t + n - 1]) for r, t in starts])
        return [obs], [act]
