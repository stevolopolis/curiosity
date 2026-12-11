"""Planner-in-the-loop exploration phases on novelty_contact's cycle (Hanqi, 2026-12-10).

ContactNoveltyPolicy alternates explore_chunks chunks of novelty CEM with contact_chunks chunks
of contact play. GoalPhasePolicy keeps that cycle and the contact phase, and changes what the
explore phase does: it plans toward goals with the eval's own MPC objective (GoalPolicy's CEM,
the plan config's sub_planner). Each goal is planned for up to go_chunks chunks and ends early
once eval_state counts it reached. Two sources of goals (goals):

- "local" (self-made goals): a goal made from where the world stands now, as the random-goal
  eval makes its pairs: one object (movers) moved up to radius px and turned up to
  max_turn_deg, the agent within agent_radius px beside it (_local_goal of
  collect_random_goals_hanqi.py; its own seeded rng, never the eval's goal files). When a goal
  ends, the next starts at once: the whole explore phase practises reaching goals.
- "frontier" (Go-Explore, Ecoffet et al. 2021): the goal is a chunk-start state already seen
  whose frame is among the top_n most novel of the memory (k-th nearest neighbour distance,
  itself excluded), uniformly. After the goal ends the explore phase continues with novelty
  CEM from where the agent stands, as ContactNoveltyPolicy's explore chunks run.
  frontier_space picks the space of that distance: "wm", the world model's own visual latent
  under the current encoder (NoveltyPolicy's memory); or "dino", frozen DINOv2 ViT-S/14 patch
  tokens average-pooled to a 4 x 4 grid (6144 dims), encoded once per frame. Planning still
  scores the world model's predicted latents (DINOv2 sees frames, not predictions): the frozen
  space only decides where to go.

online_train.py passes each target's world (task["world"]) and a renderer of states to
observations in that world (task["render"], the goal env's prepare, as the targets' goal frames
are rendered). The policy reads the stream env's state at chunk starts (env._get_obs()). Every
chunk start's state joins self._states, aligned with the novelty memory's frames.
"""

import logging

import numpy as np
import torch
import torch.nn.functional as F
from shapely.geometry import Polygon
from shapely.ops import unary_union

from online.collect_random_goals_hanqi import _local_goal
from online.environment import block_polygons
from online.novelty_hanqi import ContactNoveltyPolicy
from online.policies import GoalPolicy

log = logging.getLogger(__name__)

_DINO_REPO = "facebookresearch/dinov2:81b2b6419385a321287de91e00282ef7cbd26f94"  # models/dino.py's pin
_DINO_BATCH = 64


class GoalPhasePolicy(ContactNoveltyPolicy):
    """ContactNoveltyPolicy whose explore phase plans toward goals (see the module docstring)."""

    def __init__(
        self,
        goals,
        go_chunks,
        radius=100.0,
        max_turn_deg=45.0,
        agent_radius=-70.0,
        movers=1,
        top_n=10,
        frontier_space="wm",
        **kwargs,
    ):
        if goals not in ("local", "frontier"):
            raise ValueError(f"goals must be 'local' or 'frontier', not {goals!r}")
        if frontier_space not in ("wm", "dino"):
            raise ValueError(f"frontier_space must be 'wm' or 'dino', not {frontier_space!r}")
        if go_chunks < 1:
            raise ValueError("go_chunks must be positive")
        super().__init__(**kwargs)
        self.goal = GoalPolicy(
            wm=kwargs["wm"], preprocessor=kwargs["preprocessor"], frameskip=kwargs["frameskip"],
            action_dim=kwargs["action_dim"], plan_cfg=kwargs["plan_cfg"],
            arena_clip=kwargs.get("arena_clip", False), max_action=kwargs.get("max_action"),
        )
        self.goals = goals
        self.go_chunks = go_chunks
        self.radius = radius
        self.max_turn = np.deg2rad(max_turn_deg)
        self.agent_radius = agent_radius
        self.movers = movers
        self.top_n = top_n
        self.frontier_space = frontier_space
        self._goal_rng = np.random.default_rng([kwargs["seed"], 7])
        self._render = self._world = self._bodies = None
        self._states = []  # env state at every chunk start, aligned with self._frames
        self._goal = None  # the goal state in progress
        self._goal_chunks = 0  # chunks planned toward it so far
        self._dino = self._dino_feats = None
        self.mode = None  # "contact", "goal" or "novelty": the chunk in progress
        self.counts = {"goals": 0, "reached": 0, "no_goal": 0}

    def set_task(self, task):
        super().set_task(task)
        self._render = task.get("render")
        world = task.get("world")
        if world is not None and world is not self._world:
            self._world = world
            self._bodies = [unary_union([Polygon(p) for p in block_polygons(o)])
                            for o in world["objects"]]

    # the cycle -----------------------------------------------------------------------------
    def act(self, env, obs):
        chunk, k = divmod(self._steps, self.frameskip)
        if k == 0:
            self._states.append(np.asarray(env._get_obs(), dtype=np.float32))
            self.mode = self._chunk_mode(env, obs, chunk)
            if self.mode == "goal":  # its frame joins the memory, as a contact chunk's does
                self._memo = None  # the novelty plan is stale after goal chunks
                self._add_frame(obs)
                self._goal_chunks += 1
        if self.mode == "goal":
            self._steps += 1
            return self.goal.act(env, obs)
        return super().act(env, obs)  # contact or novelty: ContactNoveltyPolicy's own

    def _chunk_mode(self, env, obs, chunk):
        offset = self.explore_chunks if self.contact_first else 0
        phase = (chunk + offset) % (self.explore_chunks + self.contact_chunks)
        if phase >= self.explore_chunks:
            self._end_goal(env)
            return "contact"
        if phase == 0:  # a new explore phase: a new goal
            self._end_goal(env)
            return "goal" if self._new_goal(env) else "novelty"
        if self._goal is None:
            if self.goals == "local":  # self-made goals fill the explore phase
                return "goal" if self._new_goal(env) else "novelty"
            return "novelty"
        if self._goal_chunks >= self.go_chunks or self._reached(env):
            self._end_goal(env)
            if self.goals == "local":
                return "goal" if self._new_goal(env) else "novelty"
            return "novelty"
        return "goal"

    def _reached(self, env):
        return bool(env.eval_state(self._goal, np.asarray(env._get_obs()))["success"])

    def _end_goal(self, env):
        if self._goal is not None and self._reached(env):
            self.counts["reached"] += 1
        self._goal, self._goal_chunks = None, 0

    def _new_goal(self, env):
        """Pick a goal, render its observation and hand it to the goal CEM. False if none."""
        if self._render is None or (self.goals == "local" and self._bodies is None):
            raise RuntimeError("GoalPhasePolicy needs set_task's 'render' (and 'world' for local "
                               "goals): online_train.py passes both")
        goal = self._local() if self.goals == "local" else self._frontier()
        if goal is None:
            self.counts["no_goal"] += 1
            return False
        obs_g = self._render(goal)
        self.goal.set_task({"obs_g": {k: v[None, None] for k, v in obs_g.items()}})
        self._goal, self._goal_chunks = goal, 0
        self.counts["goals"] += 1
        if self.counts["goals"] % 10 == 0:
            log.info(f"goal phases: {self.counts}")
        return True

    # goal sources ----------------------------------------------------------------------------
    def _local(self):
        if self._bodies is None:
            return None
        start = self._states[-1]
        for _ in range(10):
            goal = _local_goal(self._bodies, start, self._goal_rng, self.radius, self.max_turn,
                               self.agent_radius, self.movers)
            if goal is not None:
                return goal
        return None

    def _frontier(self):
        """A seen chunk-start state among the top_n most novel of the memory (None while the
        memory holds k frames or fewer). The current chunk start is left out."""
        n = len(self._frames) if self._frames is not None else 0
        if n != len(self._states) - 1:  # the current chunk's state is in, its frame not yet
            raise RuntimeError(f"memory frames {n} vs states {len(self._states) - 1}")
        if n <= self.k:
            return None
        feats = self._encode_memory() if self.frontier_space == "wm" else self._dino_memory()
        dist = torch.cdist(feats, feats)
        novelty = dist.kthvalue(self.k + 1, dim=-1).values  # +1: the frame itself, at 0
        top = torch.topk(novelty, min(self.top_n, n)).indices.cpu().numpy()
        return self._states[int(self._goal_rng.choice(top))].copy()

    @torch.no_grad()
    def _dino_memory(self):
        """Each memory frame's frozen DINOv2 feature (frames, 6144), encoding new frames only."""
        if self._dino is None:
            self._dino = torch.hub.load(_DINO_REPO, "dinov2_vits14", skip_validation=True,
                                        trust_repo=True).to(self.device).eval()
            self._dino_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[:, None, None]
            self._dino_std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[:, None, None]
        done = 0 if self._dino_feats is None else len(self._dino_feats)
        new = []
        for frames in self._frames[done:].split(_DINO_BATCH):
            x = frames.permute(0, 3, 1, 2).float() / 255.0
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
            tokens = self._dino.forward_features((x - self._dino_mean) / self._dino_std)
            grid = tokens["x_norm_patchtokens"].transpose(1, 2).reshape(len(x), -1, 16, 16)
            new.append(F.adaptive_avg_pool2d(grid, 4).flatten(1))
        if new:
            new = torch.cat(new)
            self._dino_feats = new if self._dino_feats is None else torch.cat([self._dino_feats, new])
        return self._dino_feats
