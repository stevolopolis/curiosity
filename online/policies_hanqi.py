"""Hanqi's data-collection policies for the online phase: conf/online/policy/*_hanqi.yaml.

online_train.py builds the config's class with these keyword arguments: wm (the world model,
the same object the updater adapts in place), preprocessor, frameskip, action_dim
(frameskip * 2), seed, arena_clip and max_action, plus the config's own keys. A policy takes
the ones it needs and drops the rest through **kwargs. Then the loop calls:
- set_task(task): a new target starts; task["obs_g"] is its goal frame, and task["jumped"]
  says the frames jump from the last chunk's (the env restarts, or a curriculum change
  lands in place), so the buffer is empty.
- act(env, obs): the next env action, float32, shape (2,).
- observe(obs_seqs, act_seqs), if the policy has it: after each chunk and before that step's
  update, the buffer's chunks(), newest last. A dict it returns is logged with the step's row.
- update(trainer, obs_seqs, act_seqs), if the policy has it: after each update that trains the
  world model, the updater and the batch it trained on. A dict it returns is logged likewise.
_ChunkPolicy (online/policies.py) picks one model step per chunk: a subclass implements
_plan(obs) -> (1, 1, action_dim), normalized.
"""

from online.explorers.random import RandomPolicy


class RandomObservePolicy(RandomPolicy):
    """RandomPolicy's draws, N(0, 1) model actions, one per chunk, with observe in place. The
    starting point for a policy of Hanqi's: replace _plan with the exploration rule, and read
    each new chunk in observe."""

    def observe(self, obs_seqs, act_seqs):
        """Nothing yet. The newest chunk is (obs_seqs[-1], act_seqs[-1]); none after a break."""
        return {}
