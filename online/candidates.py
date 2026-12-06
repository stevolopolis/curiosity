"""Initial exploration proposals from current geometry, never future object physics.

Radial proposals hold a direction for the horizon, at the contact policy's push/approach
speeds. Contact proposals draw that policy's push geometry and approach its start, then push
along its line. Only the agent's known PD motion is integrated; objects stay at their observed
poses when routing the approach. These are open-loop proposals, not guaranteed contacts or
replays of the closed-loop contact policy. CEM projects and scores all of them normally.
"""
import copy

import numpy as np
import torch

from online.policies import ARENA, ARENA_MARGIN, _approach, _clip_norm, _obstacles


CANDIDATE_STREAM = 0x68657572  # the proposals' RNG stream, apart from the live contact policy's


class HeuristicCandidates:
    def __init__(self, contact, preprocessor, frameskip, seed, radial_directions=16,
                 contact_samples=32):
        if (not isinstance(radial_directions, int) or radial_directions < 1
                or not isinstance(contact_samples, int) or contact_samples < 1):
            raise ValueError("radial_directions and contact_samples must be positive integers")
        self.contact = copy.deepcopy(contact)  # never consume the live contact policy's RNG
        # A stream of its own: the live contact policy draws default_rng(seed), so the same seed
        # would make these proposals repeat the live controller's push draws.
        self.contact.rng = np.random.default_rng([seed, CANDIDATE_STREAM])
        self.preprocessor, self.frameskip = preprocessor, frameskip
        self.radial_directions, self.contact_samples = radial_directions, contact_samples
        self.count = 2 * radial_directions + contact_samples

    def sample(self, env, horizon, clip, max_action):
        """Normalized actions (1, K, horizon, frameskip*2), and their (1, K) source labels.
        Reads current agent/object geometry. Mutates only this sampler's independent RNG."""
        steps = horizon * self.frameskip
        angles = np.arange(self.radial_directions) * (2 * np.pi / self.radial_directions)
        directions = np.stack([np.cos(angles), np.sin(angles)], axis=-1)
        speeds = np.array([self.contact.push_speed, self.contact.approach_speed])
        radial = (directions[:, None] * speeds[None, :, None]).reshape(-1, 2)
        radial = np.repeat(radial[:, None], steps, axis=1) / env.action_scale
        obstacles = _obstacles(env)  # the blocks stay put in every proposal: route once
        contact = np.stack([self._contact_path(env, steps, clip, max_action, obstacles)
                            for _ in range(self.contact_samples)])
        actions = torch.from_numpy(np.concatenate([radial, contact])).float()
        actions = self.preprocessor.normalize_actions(actions)
        actions = actions.reshape(1, self.count, horizon, self.frameskip * 2)
        source = torch.tensor([1] * len(radial) + [2] * len(contact), dtype=torch.uint8)[None]
        return actions, source

    def _contact_path(self, env, steps, clip, max_action, obstacles):
        push = self.contact._new_push(env)  # the same object/direction/offset/length rules
        start, direction = push["start"], push["d"]
        pos, vel = np.array(env.agent.position), np.array(env.agent.velocity)
        dt, kp, kv = 1 / env.sim_hz, env.k_p, env.k_v
        matrix = np.array([[1 - kp * dt**2, dt - kv * dt**2], [-kp * dt, 1 - kv * dt]])
        matrix = np.linalg.matrix_power(matrix, env.sim_hz // env.control_hz)
        pushing, actions = False, []
        for _ in range(steps):
            pushing = pushing or np.linalg.norm(start - pos) <= 5
            if pushing:
                progress = min((pos - start) @ direction + self.contact.push_speed,
                               push["length"])
                target = np.clip(start + progress * direction, *ARENA)
                displacement = _clip_norm(target - pos, self.contact.push_speed)
            else:
                displacement = _approach(env, pos, start, self.contact.approach_speed,
                                         obstacles)
            if max_action is not None:
                displacement = _clip_norm(displacement, max_action)
            target = pos + displacement
            if clip:
                target = target.clip(ARENA[0] + ARENA_MARGIN, ARENA[1] - ARENA_MARGIN)
            actions.append((target - pos) / env.action_scale)
            x = matrix @ np.stack([pos - target, vel])  # same agent PD update as _agent_path
            pos, vel = target + x[0], x[1]
        return np.stack(actions)
