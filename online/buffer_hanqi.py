"""Hanqi's update buffers for the online phase: conf/online/buffer/*_hanqi.yaml.

online_train.py reads a buffer two ways:
- chunks(): the policy's view, passed to its observe after every chunk. The policies in
  online/ read its last entries as the newest real transitions: the chunks since the last
  clear, oldest first and newest last, and none right after a clear.
- batch(): the updater's view, passed to AdaJEPATrainer.finetune(merge=True), which joins the
  chunks end to end into one segment. So a batch's chunks follow one another in time.
clear() marks a break in the stream (an intervention, or a per_task restart). A long-term store
may outlive it; chunks() may not.

A chunk is one model step: obs, a dict of (1, 2, ...) tensors (the chunk's start and end
frames), and act, (1, 1, frameskip * 2), normalized as the planners' actions.
"""

from online.buffer import UpdateBuffer


class RecentBuffer(UpdateBuffer):
    """UpdateBuffer as it stands: the last N chunks since the last clear, for both views. The
    starting point for a buffer of Hanqi's: override batch() to change what the model trains
    on, and keep chunks() as it is."""
