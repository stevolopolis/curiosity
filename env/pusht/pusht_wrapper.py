import os
import numpy as np
import gym
from env.pusht.pusht_env import PushTEnv
from utils import aggregate_dct

class PushTWrapper(PushTEnv):
    def __init__(
            self,
            with_velocity=True,
            with_target=True,
            color="LightSlateGray",
            agent_color="RoyalBlue",
            goal_color=None,
        ):
        super().__init__(
            with_velocity=with_velocity,
            with_target=with_target,
            color=color,
            agent_color=agent_color,
            goal_color=goal_color,
        )
        self.action_dim = self.action_space.shape[0]
    
    def sample_random_init_goal_states(self, seed):
        """
        Return two random states: one as the initial state and one as the goal state.
        Each block's pose is drawn in turn, after the agent's position; blocks may overlap.
        """
        rs = np.random.RandomState(seed)

        def generate_state():
            state = [rs.randint(50, 450), rs.randint(50, 450)]
            for _ in self.objects:  # x, y, angle
                state += [rs.randint(100, 400), rs.randint(100, 400)]
                state += [rs.randn() * 2 * np.pi - np.pi]
            if self.with_velocity:
                state += [0, 0]  # agent velocities default 0
            return np.array(state)
        
        init_state = generate_state()
        goal_state = generate_state()
        
        return init_state, goal_state
    
    def update_env(self, env_info):
        if 'shape' in env_info:
            self.objects = [{"shape": env_info['shape']}]
        if 'objects' in env_info:  # one {shape[, kick], grown} per block, from stage_world
            self.objects = [dict(o) for o in env_info['objects']]
            self.teleport = env_info.get('teleport')  # {marker, to} px, or None: the world's own
        if 'color' in env_info:
            self.color = env_info['color']
        if 'agent_color' in env_info:
            self.agent_color = env_info['agent_color']
        if 'goal_color' in env_info:
            self.goal_color_override = env_info['goal_color']
    
    def eval_state(self, goal_state, cur_state):
        """
        Return True if the goal is reached: per block, as one block's check
        [agent_x, agent_y, then x, y, angle per block, agent_vx, agent_vy]
        and the log margin, log max(pos_diff / 20, angle_diff / (np.pi/9)) over the blocks
        (a circle's angle left out): < 0 iff success
        """
        success, ratio = True, 0.0
        for i, obj in enumerate(self.objects):
            # if the agent's and the block's position difference is < 20, and the block's angle
            # difference < np.pi/9 (a circle has none), then success
            idx = [0, 1, 2 + 3 * i, 3 + 3 * i]
            pos_diff = np.linalg.norm(goal_state[idx] - cur_state[idx])
            # Shortest arc between the angles, normalizing the difference to [-pi, pi)
            # first. Only random goals need this: sample_random_init_goal_states draws
            # unwrapped angles (randn()*2pi - pi), and the bare min(d, 2pi - d)
            # previously went negative for d > 2pi, making the orientation check
            # vacuously true. Dataset goals store wrapped angles, so dset-goal
            # evaluations were never affected.
            a = 4 + 3 * i
            angle_diff = np.abs((goal_state[a] - cur_state[a] + np.pi) % (2 * np.pi) - np.pi)
            angle_ok = obj["shape"] == "circle" or angle_diff < np.pi / 9
            success = success and pos_diff < 20 and angle_ok
            ratio = np.maximum(ratio, pos_diff / 20)  # keep the worst tolerance share, NaN too
            if obj["shape"] != "circle":
                ratio = np.maximum(ratio, angle_diff / (np.pi / 9))
        state_dist = np.linalg.norm(goal_state - cur_state)
        return {
            'success': success,
            'margin': np.log(ratio),
            'state_dist': state_dist,
        }

    def prepare(self, seed, init_state):
        """
        Reset with controlled init_state
        obs: (H W C)
        state: (state_dim)
        """
        self.seed(seed)
        self.reset_to_state = init_state
        obs, state = self.reset()
        return obs, state

    def step_multiple(self, actions):
        """
        infos: dict, each key has shape (T, ...)
        """
        obses = []
        rewards = []
        dones = []
        infos = []
        for action in actions:
            o, r, d, info = self.step(action)
            obses.append(o)
            rewards.append(r)
            dones.append(d)
            infos.append(info)
        obses = aggregate_dct(obses)
        rewards = np.stack(rewards)
        dones = np.stack(dones)
        infos = aggregate_dct(infos)
        return obses, rewards, dones, infos

    def rollout(self, seed, init_state, actions):
        """
        only returns np arrays of observations and states
        seed: int
        init_state: (state_dim, )
        actions: (T, action_dim)
        obses: dict (T, H, W, C)
        states: (T, D)
        """
        obs, state = self.prepare(seed, init_state)
        obses, rewards, dones, infos = self.step_multiple(actions)
        for k in obses.keys():
            obses[k] = np.vstack([np.expand_dims(obs[k], 0), obses[k]])
        states = np.vstack([np.expand_dims(state, 0), infos["state"]])
        states = np.stack(states)
        return obses, states
