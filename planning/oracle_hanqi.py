"""Oracle MPC: the success eval's MPC over CEM, with the simulator in place of the world model.

online_eval.py scores a checkpoint by frozen MPC: per goal, CEM plans `horizon` model steps
with the world model, the env executes the first n_taken_actions of the plan, and the planner
replans from where the env stands, up to max_iter times; a goal counts once a replan ends within
eval_state's thresholds. OracleMPC runs that loop with the eval's goals and settings, but scores
each sampled plan by simulating it: a copy of the env, built in the goal's world (its objects,
growths and kicks), is reset to the goal's start state with the goal's env seed, replays the
actions executed so far, then steps the plan, all with PushTEnv.step's physics (sim_step).
The replay gives the copy the env's contact history and kick draws too, so its states are the
env's exactly, and the oracle's success is the cap on what the eval's MPC reaches with a perfect
model. run() reports the largest gap between an executed chunk's simulated and real end
positions, which is 0 while the copies are exact.

Kicks (an object's {p, distance}), by future_kicks:
- known: the copy draws them from its own RNG, seeded as the env's (PushTEnv.reset: the env seed
  and the start state), so a plan's simulated kicks are the ones the env would draw if it
  executed that plan. The oracle knows each kick before it happens.
- unknown: the replay of the executed actions still draws the env's own kicks, so each replan
  starts from the env's state exactly; then each plan's steps draw their kicks from a stream of
  their own (seeded by the goal's env seed, the replan, the CEM iteration and the plan's index),
  not the env's. The oracle knows the kick rule (p, distance) but not the draws, and an
  executed chunk with a kick ends away from where the copy predicted.

The cost of a state s against the goal state g is eval_state's terms in units of their
thresholds, squared and summed over the objects: per object i, (|s[p_i] - g[p_i]| / 20)^2 with
p_i the agent's xy and object i's xy, plus (angle difference / (pi / 9))^2 unless object i is a
circle. run()'s objective is staged as the eval's (objectives.py, mode staged): the plan's last
state for the first `horizon` replans, then the mean over its horizon + 1 states weighted by
base^i. play() scores each plan by its last state, the state at its deadline.
"""

import json
import multiprocessing as mp

import gym
import numpy as np
import torch
from einops import rearrange
from pymunk import Vec2d

POS_TOL, ANGLE_TOL = 20.0, np.pi / 9  # eval_state's thresholds (env/pusht/pusht_wrapper.py)
PLANS_PER_TASK = 50  # plans per simulator task
KICK_SALT = 0x6B69636B  # future_kicks=unknown: keeps the plans' kick streams apart from others
FUTURE_KICKS = ("known", "unknown")


def position_index(n_objects):
    """The state's position entries: the agent's xy, then each object's xy."""
    return [0, 1] + [k for i in range(n_objects) for k in (2 + 3 * i, 3 + 3 * i)]


def sim_step(env, action):
    """PushTEnv.step's physics alone: its contact counters, this step's kicks drawn from the
    last step's contacts, and the PD substeps toward the action's target with each kick's drive,
    without its reward, observation or frame."""
    dt = 1.0 / env.sim_hz
    env.n_contact_points = 0
    env.n_agent_contact_points = [0] * len(env.blocks)
    env.n_block_contact_points = 0
    env.touched = set()
    env.kicks = np.zeros((len(env.blocks), 2))
    n_steps = env.sim_hz // env.control_hz
    action = np.array(action) * env.action_scale
    if env.relative:
        action = env.agent.position + action
    drives = env._draw_kicks(n_steps)
    for i in range(n_steps):
        acceleration = env.k_p * (action - env.agent.position) + env.k_v * (
            Vec2d(0, 0) - env.agent.velocity
        )
        env.agent.velocity += acceleration * dt
        if i < n_steps - 1:
            env._drive(drives, dt)
        env.space.step(dt)
    env._touching = [n > 0 for n in env.n_agent_contact_points]


def cost(states, goal, objects):
    """eval_state's terms in units of their thresholds, squared, summed over the objects:
    states (..., D) against the goal state (D,); objects: the world's, for which are circles."""
    total = 0.0
    for i, obj in enumerate(objects):
        idx = [0, 1, 2 + 3 * i, 3 + 3 * i]
        total = total + (np.linalg.norm(states[..., idx] - goal[idx], axis=-1) / POS_TOL) ** 2
        if obj["shape"] != "circle":
            a = 4 + 3 * i
            angle = np.abs((goal[a] - states[..., a] + np.pi) % (2 * np.pi) - np.pi)
            total = total + (angle / ANGLE_TOL) ** 2
    return total


def objective(costs, replan, mode, base):
    """objectives.py's reduction of per-state costs (plans, horizon + 1) to (plans,)."""
    n = costs.shape[1]
    if mode == "last" or (mode == "staged" and replan < n - 1):
        return costs[:, -1]
    w = base ** np.arange(n, dtype=np.float64)
    return (costs * (w / w.sum())).mean(axis=1)


_make, _copies = None, {}  # per simulator process: the env factory, and a copy per world


def _init_sim(env_name, env_args, env_kwargs):
    global _make
    _make = lambda: gym.make(env_name, *env_args, **env_kwargs).unwrapped  # noqa: E731


def _copy(world):
    """This process's env copy for the world, its frames switched off: the copy's reset is the
    env's own (PushTWrapper.prepare), which seeds the kick RNG as the env's does."""
    key = json.dumps(world, sort_keys=True)
    if key not in _copies:
        env = _make()
        env.update_env(world)
        env._render_frame = lambda mode: None  # the copy needs no frames
        _copies[key] = env
    return _copies[key]


def simulate(task):
    """Chunk-end states of plans from a goal's current state, (plans, chunks + 1, D), the first
    the current state. task: (world, env seed, start state (D,), executed env actions (h, 2),
    plans' env actions (plans, steps, 2), frameskip, kick_seed). kick_seed: None, the plans'
    kicks drawn from the env's own stream (known); or a list of ints, plan p's kicks drawn from
    a stream seeded [KICK_SALT, *kick_seed, p] (unknown), p counting from kick_seed's offset."""
    world, seed, init_state, history, plans, frameskip, kick_seed = task
    env = _copy(world)
    out = None
    for i, plan in enumerate(plans):
        env.prepare(seed, init_state)
        for a in history:
            sim_step(env, a)
        if kick_seed is not None:  # the plan's own kicks from here on, not the env's
            *key, offset = kick_seed
            env._kick_rng = np.random.default_rng([KICK_SALT, *key, offset + i])
        state = env._get_obs()
        if out is None:
            out = np.empty((len(plans), plans.shape[1] // frameskip + 1, len(state)))
        out[i, 0] = state
        for t, a in enumerate(plan):
            sim_step(env, a)
            if (t + 1) % frameskip == 0:
                out[i, (t + 1) // frameskip] = env._get_obs()
    return out


class OracleMPC:
    """The eval's MPC over CEM (planning/mpc.py, planning/cem.py) with simulated plans. planner
    and objective_cfg are the eval's config blocks; horizons and n_taken_actions are in env
    steps, as in the config, and divided by frameskip as PlanWorkspace does."""

    def __init__(self, planner, objective_cfg, frameskip, preprocessor, env_cfg, workers,
                 future_kicks="known"):
        if future_kicks not in FUTURE_KICKS:
            raise ValueError(f"future_kicks is one of {FUTURE_KICKS}; got {future_kicks!r}")
        self.future_kicks = future_kicks
        sub = planner["sub_planner"]
        self.horizon = sub["horizon"] // frameskip
        self.n_taken = planner["n_taken_actions"] // frameskip
        self.max_iter = planner["max_iter"]
        self.reuse_actions = planner["reuse_actions"]
        self.topk, self.num_samples = sub["topk"], sub["num_samples"]
        self.var_scale, self.opt_steps = sub["var_scale"], sub["opt_steps"]
        self.mode, self.base = objective_cfg["mode"], objective_cfg["base"]
        self.frameskip = frameskip
        self.preprocessor = preprocessor
        self.env_cfg = env_cfg  # (name, args, kwargs)
        self.workers = workers

    def _env_actions(self, actions):
        """Normalized model actions (..., T, frameskip * 2) -> env actions (..., T * f, 2)."""
        a = rearrange(actions, "... t (f d) -> ... (t f) d", f=self.frameskip)
        return self.preprocessor.denormalize_actions(a).numpy()  # float32, as the eval's

    def _simulate(self, pool, goals, idx, history, plans, key):
        """Chunk-end states of goals idx's plans (len(idx), plans, chunks + 1, D). key: the
        call's place in the run, [replan, CEM iteration], which with the goal's env seed seeds
        each plan's kick stream under future_kicks=unknown."""
        unknown = self.future_kicks == "unknown"
        tasks = [
            (goals[i]["world"], goals[i]["seed"], goals[i]["init_state"], history[i],
             plans[k][j : j + PLANS_PER_TASK], self.frameskip,
             [goals[i]["seed"], *key, j] if unknown else None)
            for k, i in enumerate(idx)
            for j in range(0, len(plans[k]), PLANS_PER_TASK)
        ]
        out = pool.map(simulate, tasks)
        per_goal = -(-len(plans[0]) // PLANS_PER_TASK)  # tasks per goal
        return np.stack(
            [np.concatenate(out[k : k + per_goal]) for k in range(0, len(out), per_goal)]
        )

    def run(self, goals, envs, seed):
        """Plan every goal until reached or max_iter replans. goals: dicts of world (update_env's
        {"objects": [...]}), env seed, init_state and goal_state (D,); envs: each goal's env,
        prepared at its start state in its world. CEM's draws come from one generator seeded
        `seed`, every goal drawing each round, so a goal's draws do not depend on which goals are
        done. Returns per goal the replan it was reached at (None if never), the largest gap
        (px) between an executed chunk's simulated and real end positions, and the number of
        executed env steps in which the env kicked an object."""
        out = self._loop(goals, envs, seed, self.max_iter, stop_at_goal=True)
        return out["reached"], out["pred_gap"], out["kicks"]

    def play(self, goals, envs, seed, n_replans):
        """Act on every goal for exactly n_replans replans of n_taken model steps each, toward a
        deadline: the goal at the last replan's end. Replan k (from 0) plans the
        (n_replans - k) * n_taken model steps left and scores a plan by its last state, the
        state at the deadline, so every replan aims to end the play at the goal. (run()'s eval
        planning instead aims `horizon` model steps past each replan, past the play's end.) The
        horizon must reach the deadline from the first replan, else early replans would score a
        state short of it: play() raises then. It goes on acting after a goal is reached, so
        every goal's play has n_replans * n_taken model steps of env actions: an expert's
        segment that reaches the goal when it can. Returns a dict, per goal: reached (the first
        replan whose chunk ended within the goal's thresholds, None if none), actions (the
        executed env actions, (n_replans * n_taken * frameskip, 2), float32), final_state (the
        env's state after the last), pred_gap and kicks (as run's)."""
        if self.n_taken < 1 or self.horizon < n_replans * self.n_taken:
            raise ValueError(f"play needs 1 <= n_taken and n_replans * n_taken <= horizon "
                             f"(model steps); got n_taken {self.n_taken}, n_replans "
                             f"{n_replans}, horizon {self.horizon}")
        return self._loop(goals, envs, seed, n_replans, stop_at_goal=False, deadline=True)

    def _loop(self, goals, envs, seed, n_iter, stop_at_goal, deadline=False):
        """run's MPC loop for n_iter replans; with stop_at_goal, a reached goal stops acting;
        with deadline, replan k plans min(horizon, (n_iter - k) * n_taken) model steps and
        scores each plan by its last state."""
        n, dim = len(goals), self.frameskip * 2
        gen = torch.Generator().manual_seed(seed)
        reached = [None] * n
        pred_gap = np.zeros(n)
        kicks = np.zeros(n, dtype=int)
        history = [np.zeros((0, 2), dtype=np.float32) for _ in range(n)]
        final = [None] * n
        memo = None
        ctx = mp.get_context("fork")
        with ctx.Pool(self.workers, initializer=_init_sim, initargs=self.env_cfg) as pool:
            for it in range(n_iter):
                active = [i for i in range(n) if not (stop_at_goal and reached[i] is not None)]
                if not active:
                    break
                horizon = self.horizon
                if deadline:  # the chunks left to the deadline
                    horizon = min(self.horizon, (n_iter - it) * self.n_taken)
                mu = torch.zeros(n, horizon, dim)
                if memo is not None:
                    keep = min(horizon, memo.shape[1])
                    mu[:, :keep] = memo[:, :keep]
                sigma = self.var_scale * torch.ones(n, horizon, dim)
                draw = (self.num_samples, horizon, dim)
                for opt in range(self.opt_steps):
                    noise = torch.stack([torch.randn(draw, generator=gen) for _ in goals])
                    action = noise * sigma[:, None] + mu[:, None]
                    action[:, 0] = mu  # the first sample is mu itself, as CEMPlanner's
                    states = self._simulate(
                        pool, goals, active, history, self._env_actions(action[active]),
                        [it, opt],
                    )
                    for k, i in enumerate(active):
                        objects = goals[i]["world"]["objects"]
                        c = cost(states[k], goals[i]["goal_state"], objects)
                        mode = "last" if deadline else self.mode  # the deadline's state
                        top = torch.as_tensor(np.argsort(objective(c, it, mode, self.base)))
                        top_action = action[i, top[: self.topk]]
                        mu[i], sigma[i] = top_action.mean(dim=0), top_action.std(dim=0)
                taken = self._env_actions(mu[:, : self.n_taken])
                predicted = self._simulate(  # each chunk to execute, as the copy plays it
                    pool, goals, active, history, taken[active][:, None], [it, self.opt_steps]
                )
                for k, i in enumerate(active):
                    for a in taken[i]:
                        _, _, _, info = envs[i].step(a)
                        kicks[i] += bool(np.any(info["kicks"][:, 1] > 0))  # any object kicked
                    history[i] = np.concatenate([history[i], taken[i]])
                    state = final[i] = info["state"]
                    pos = position_index(len(goals[i]["world"]["objects"]))
                    gap = np.abs(predicted[k, 0, -1, pos] - state[pos]).max()
                    pred_gap[i] = max(pred_gap[i], gap)
                    hit = envs[i].eval_state(goals[i]["goal_state"], state)["success"]
                    if hit and reached[i] is None:
                        reached[i] = it
                memo = mu[:, self.n_taken :] if self.reuse_actions else None
        return {"reached": reached, "pred_gap": pred_gap, "kicks": kicks, "actions": history,
                "final_state": final}
