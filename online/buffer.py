"""The chunks each online update trains on: AdaJEPA's recent-N buffer."""

from planning.adajepa_mpc import AdaJEPAMPCPlanner


class UpdateBuffer:
    """The stream's update buffer, 'recent<N>' as AdaJEPAMPCPlanner parses adapt.replay_buffer:
    the last N chunks since the last break in contiguity; a batch is the chunks, for
    AdaJEPATrainer.finetune to merge into one segment."""

    def __init__(self, replay_buffer):
        mode, self.size = AdaJEPAMPCPlanner._parse_replay_buffer(replay_buffer)
        if mode != "recent":
            raise ValueError(f"the stream keeps recent<N>; got {replay_buffer!r}")
        self._obs, self._act = [], []

    def clear(self):
        """Break contiguity: the buffer empties."""
        self._obs, self._act = [], []

    def add(self, obs, act):
        """Append a chunk: (1, T+1, ...) model-stride frames and (1, T, d) actions."""
        self._obs.append(obs)
        self._act.append(act)
        del self._obs[: -self.size]
        del self._act[: -self.size]

    def chunks(self):
        """The buffer's chunks, (obs_seqs, act_seqs), as a policy's observe reads them."""
        return self._obs, self._act

    def batch(self):
        """The next update's (obs_seqs, act_seqs); None while the buffer holds no chunk."""
        return (self._obs, self._act) if self._obs else None
