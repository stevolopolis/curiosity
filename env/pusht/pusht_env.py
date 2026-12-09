# env import
import gym
import einops
from gym import spaces
from pymunk.space_debug_draw_options import SpaceDebugColor
from pymunk.vec2d import Vec2d
from typing import Tuple, Sequence, Dict, Union, Optional
import pygame
import pymunk
import numpy as np
import shapely.geometry as sg
from shapely.affinity import rotate
from shapely.ops import unary_union
import cv2
import skimage.transform as st
import pymunk.pygame_util
import collections
import copy
import functools
import math
from matplotlib import cm
import torch

# @markdown ### **Environment**
# @markdown Defines a PyMunk-based Push-T environment `PushTEnv`.
# @markdown
# @markdown **Goal**: push the gray T-block into the green area.
# @markdown
# @markdown Adapted from [Implicit Behavior Cloning](https://implicitbc.github.io/)


positive_y_is_up: bool = False
"""Make increasing values of y point upwards.

When True::

    y
    ^
    |      . (3, 3)
    |
    |   . (2, 2)
    |
    +------ > x

When False::

    +------ > x
    |
    |   . (2, 2)
    |
    |      . (3, 3)
    v
    y

"""


MARKER_SIZE = 30  # px, a teleport marker's side: the agent's diameter
MARKER_COLOR = (0, 160, 60)  # a teleport marker's green, darker than the LightGreen target
ARENA = (25.0, 487.0)  # agent-centre bounds: the walls less the agent's radius (15) and 3 px


def marker_box(marker):
    """A teleport marker's square, axis-aligned, MARKER_SIZE px a side, centred at marker (x, y),
    px: a shapely polygon."""
    x, y = marker
    half = MARKER_SIZE / 2
    return sg.box(x - half, y - half, x + half, y + half)


def farthest_point_sampling(points: np.ndarray, n_points: int, init_idx: int):
    """
    Naive O(N^2)
    """
    assert n_points >= 1
    chosen_points = [points[init_idx]]
    for _ in range(n_points - 1):
        cpoints = np.array(chosen_points)
        all_dists = np.linalg.norm(points[:, None, :] - cpoints[None, :, :], axis=-1)
        min_dists = all_dists.min(axis=1)
        next_idx = np.argmax(min_dists)
        next_pt = points[next_idx]
        chosen_points.append(next_pt)
    result = np.array(chosen_points)
    return result


class PymunkKeypointManager:
    def __init__(
        self,
        local_keypoint_map: Dict[str, np.ndarray],
        color_map: Optional[Dict[str, np.ndarray]] = None,
    ):
        """
        local_keypoint_map:
            "<attribute_name>": (N,2) floats in object local coordinate
        """
        if color_map is None:
            cmap = cm.get_cmap("tab10")
            color_map = dict()
            for i, key in enumerate(local_keypoint_map.keys()):
                color_map[key] = (np.array(cmap.colors[i]) * 255).astype(np.uint8)

        self.local_keypoint_map = local_keypoint_map
        self.color_map = color_map

    @property
    def kwargs(self):
        return {
            "local_keypoint_map": self.local_keypoint_map,
            "color_map": self.color_map,
        }

    @classmethod
    def create_from_pusht_env(cls, env, n_block_kps=9, n_agent_kps=3, seed=0, **kwargs):
        rng = np.random.default_rng(seed=seed)
        local_keypoint_map = dict()
        for name in ["block", "agent"]:
            self = env
            self.space = pymunk.Space()
            if name == "agent":
                self.agent = obj = self.add_circle((256, 400), 15)
                n_kps = n_agent_kps
            else:
                self.block = obj = self.add_tee((256, 300), 0)
                n_kps = n_block_kps

            self.screen = pygame.Surface((512, 512))
            self.screen.fill(pygame.Color("white"))
            draw_options = DrawOptions(self.screen)
            self.space.debug_draw(draw_options)
            # pygame.display.flip()
            img = np.uint8(pygame.surfarray.array3d(self.screen).transpose(1, 0, 2))
            obj_mask = (img != np.array([255, 255, 255], dtype=np.uint8)).any(axis=-1)

            tf_img_obj = cls.get_tf_img_obj(obj)
            xy_img = np.moveaxis(np.array(np.indices((512, 512))), 0, -1)[:, :, ::-1]
            local_coord_img = tf_img_obj.inverse(xy_img.reshape(-1, 2)).reshape(
                xy_img.shape
            )
            obj_local_coords = local_coord_img[obj_mask]

            # furthest point sampling
            init_idx = rng.choice(len(obj_local_coords))
            obj_local_kps = farthest_point_sampling(obj_local_coords, n_kps, init_idx)
            small_shift = rng.uniform(0, 1, size=obj_local_kps.shape)
            obj_local_kps += small_shift

            local_keypoint_map[name] = obj_local_kps

        return cls(local_keypoint_map=local_keypoint_map, **kwargs)

    @staticmethod
    def get_tf_img(pose: Sequence):
        pos = pose[:2]
        rot = pose[2]
        tf_img_obj = st.AffineTransform(translation=pos, rotation=rot)
        return tf_img_obj

    @classmethod
    def get_tf_img_obj(cls, obj: pymunk.Body):
        pose = tuple(obj.position) + (obj.angle,)
        return cls.get_tf_img(pose)

    def get_keypoints_global(
        self, pose_map: Dict[set, Union[Sequence, pymunk.Body]], is_obj=False
    ):
        kp_map = dict()
        for key, value in pose_map.items():
            if is_obj:
                tf_img_obj = self.get_tf_img_obj(value)
            else:
                tf_img_obj = self.get_tf_img(value)
            kp_local = self.local_keypoint_map[key]
            kp_global = tf_img_obj(kp_local)
            kp_map[key] = kp_global
        return kp_map

    def draw_keypoints(self, img, kps_map, radius=1):
        scale = np.array(img.shape[:2]) / np.array([512, 512])
        for key, value in kps_map.items():
            color = self.color_map[key].tolist()
            coords = (value * scale).astype(np.int32)
            for coord in coords:
                cv2.circle(img, coord, radius=radius, color=color, thickness=-1)
        return img

    def draw_keypoints_pose(self, img, pose_map, is_obj=False, **kwargs):
        kp_map = self.get_keypoints_global(pose_map, is_obj=is_obj)
        return self.draw_keypoints(img, kps_map=kp_map, **kwargs)


class DrawOptions(pymunk.SpaceDebugDrawOptions):
    def __init__(self, surface: pygame.Surface) -> None:
        """Draw a pymunk.Space on a pygame.Surface object.

        Typical usage::

        >>> import pymunk
        >>> surface = pygame.Surface((10,10))
        >>> space = pymunk.Space()
        >>> options = pymunk.pygame_util.DrawOptions(surface)
        >>> space.debug_draw(options)

        You can control the color of a shape by setting shape.color to the color
        you want it drawn in::

        >>> c = pymunk.Circle(None, 10)
        >>> c.color = pygame.Color("pink")

        See pygame_util.demo.py for a full example

        Since pygame uses a coordinate system where y points down (in contrast
        to many other cases), you either have to make the physics simulation
        with Pymunk also behave in that way, or flip everything when you draw.

        The easiest is probably to just make the simulation behave the same
        way as Pygame does. In that way all coordinates used are in the same
        orientation and easy to reason about::

        >>> space = pymunk.Space()
        >>> space.gravity = (0, -1000)
        >>> body = pymunk.Body()
        >>> body.position = (0, 0) # will be positioned in the top left corner
        >>> space.debug_draw(options)

        To flip the drawing its possible to set the module property
        :py:data:`positive_y_is_up` to True. Then the pygame drawing will flip
        the simulation upside down before drawing::

        >>> positive_y_is_up = True
        >>> body = pymunk.Body()
        >>> body.position = (0, 0)
        >>> # Body will be position in bottom left corner

        :Parameters:
                surface : pygame.Surface
                    Surface that the objects will be drawn on
        """
        self.surface = surface
        super(DrawOptions, self).__init__()

    def draw_circle(
        self,
        pos: Vec2d,
        angle: float,
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        p = to_pygame(pos, self.surface)

        pygame.draw.circle(self.surface, fill_color.as_int(), p, round(radius), 0)
        pygame.draw.circle(
            self.surface, light_color(fill_color).as_int(), p, round(radius - 4), 0
        )

        circle_edge = pos + Vec2d(radius, 0).rotated(angle)
        p2 = to_pygame(circle_edge, self.surface)
        line_r = 2 if radius > 20 else 1
        # pygame.draw.lines(self.surface, outline_color.as_int(), False, [p, p2], line_r)

    def draw_segment(self, a: Vec2d, b: Vec2d, color: SpaceDebugColor) -> None:
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)

        pygame.draw.aalines(self.surface, color.as_int(), False, [p1, p2])

    def draw_fat_segment(
        self,
        a: Tuple[float, float],
        b: Tuple[float, float],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        p1 = to_pygame(a, self.surface)
        p2 = to_pygame(b, self.surface)

        r = round(max(1, radius * 2))
        pygame.draw.lines(self.surface, fill_color.as_int(), False, [p1, p2], r)
        if r > 2:
            orthog = [abs(p2[1] - p1[1]), abs(p2[0] - p1[0])]
            if orthog[0] == 0 and orthog[1] == 0:
                return
            scale = radius / (orthog[0] * orthog[0] + orthog[1] * orthog[1]) ** 0.5
            orthog[0] = round(orthog[0] * scale)
            orthog[1] = round(orthog[1] * scale)
            points = [
                (p1[0] - orthog[0], p1[1] - orthog[1]),
                (p1[0] + orthog[0], p1[1] + orthog[1]),
                (p2[0] + orthog[0], p2[1] + orthog[1]),
                (p2[0] - orthog[0], p2[1] - orthog[1]),
            ]
            pygame.draw.polygon(self.surface, fill_color.as_int(), points)
            pygame.draw.circle(
                self.surface,
                fill_color.as_int(),
                (round(p1[0]), round(p1[1])),
                round(radius),
            )
            pygame.draw.circle(
                self.surface,
                fill_color.as_int(),
                (round(p2[0]), round(p2[1])),
                round(radius),
            )

    def draw_polygon(
        self,
        verts: Sequence[Tuple[float, float]],
        radius: float,
        outline_color: SpaceDebugColor,
        fill_color: SpaceDebugColor,
    ) -> None:
        ps = [to_pygame(v, self.surface) for v in verts]
        ps += [ps[0]]

        radius = 2
        pygame.draw.polygon(self.surface, light_color(fill_color).as_int(), ps)

        if radius > 0:
            for i in range(len(verts)):
                a = verts[i]
                b = verts[(i + 1) % len(verts)]
                self.draw_fat_segment(a, b, radius, fill_color, fill_color)

    def draw_dot(
        self, size: float, pos: Tuple[float, float], color: SpaceDebugColor
    ) -> None:
        p = to_pygame(pos, self.surface)
        pygame.draw.circle(self.surface, color.as_int(), p, round(size), 0)


def get_mouse_pos(surface: pygame.Surface) -> Tuple[int, int]:
    """Get position of the mouse pointer in pymunk coordinates."""
    p = pygame.mouse.get_pos()
    return from_pygame(p, surface)


def to_pygame(p: Tuple[float, float], surface: pygame.Surface) -> Tuple[int, int]:
    """Convenience method to convert pymunk coordinates to pygame surface
    local coordinates.

    Note that in case positive_y_is_up is False, this function won't actually do
    anything except converting the point to integers.
    """
    if positive_y_is_up:
        return round(p[0]), surface.get_height() - round(p[1])
    else:
        return round(p[0]), round(p[1])


def from_pygame(p: Tuple[float, float], surface: pygame.Surface) -> Tuple[int, int]:
    """Convenience method to convert pygame surface local coordinates to
    pymunk coordinates
    """
    return to_pygame(p, surface)


def light_color(color: SpaceDebugColor):
    color = np.minimum(
        1.2 * np.float32([color.r, color.g, color.b, color.a]), np.float32([255])
    )
    color = SpaceDebugColor(r=color[0], g=color[1], b=color[2], a=color[3])
    return color


def pymunk_to_shapely(body, shapes):
    geoms = list()
    for shape in shapes:
        if isinstance(shape, pymunk.shapes.Poly):
            verts = [body.local_to_world(v) for v in shape.get_vertices()]
            verts += [verts[0]]
            geoms.append(sg.Polygon(verts))
        elif isinstance(shape, pymunk.shapes.Circle):  # a 64-gon through the circle's axis points
            geoms.append(sg.Point(body.local_to_world(shape.offset)).buffer(shape.radius))
        else:
            raise RuntimeError(f"Unsupported shape type {type(shape)}")
    geom = sg.MultiPolygon(geoms)
    return geom


class PushTEnv(gym.Env):
    metadata = {"render.modes": ["human", "rgb_array"], "video.frames_per_second": 10}
    reward_range = (0.0, 1.0)

    def __init__(
        self,
        legacy=False,
        block_cog=None,
        damping=None,
        render_action=False,
        render_size=224,
        reset_to_state=None,
        relative=True,
        action_scale=100,
        with_velocity=False,
        with_target=True,
        shape="T",  # one of add_shape's; "T" is the original
        color="LightSlateGray",
        agent_color="RoyalBlue",
        goal_color=None,  # None => default ("LightGreen" with target, else "White")
    ):
        self.objects = [{"shape": shape}]  # per block: {shape[, kick], grown (body frame)}
        self.teleport = None  # {marker: [x, y], to: [x, y]} px (update_env), or None
        self.rotated_control = None  # {x: px, amplitude: deg} (update_env), or None
        self.color = color
        self.agent_color = agent_color
        self.goal_color_override = goal_color
        self._seed = None
        self.seed()
        self.window_size = ws = 512  # The size of the PyGame window
        self.render_size = render_size
        self.sim_hz = 100
        # Local controller params.
        self.k_p, self.k_v = 100, 20  # PD control.z
        self.control_hz = self.metadata["video.frames_per_second"]
        # legcay set_state for data compatibility
        self.legacy = legacy
        self.relative = relative  # relative action space
        self.action_scale = action_scale

        # agent_pos, block_pos, block_angle
        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0], dtype=np.float64),
            high=np.array([ws, ws, ws, ws, np.pi * 2], dtype=np.float64),
            shape=(5,),
            dtype=np.float64,
        )

        # positional goal for agent
        self.action_space = spaces.Box(
            low=np.array([0, 0], dtype=np.float64),
            high=np.array([ws, ws], dtype=np.float64),
            shape=(2,),
            dtype=np.float64,
        )

        self.block_cog = block_cog
        self.damping = damping
        self.render_action = render_action

        """
        If human-rendering is used, `self.window` will be a reference
        to the window that we draw to. `self.clock` will be a clock that is used
        to ensure that the environment is rendered at the correct framerate in
        human-mode. They will remain `None` until human-mode is used for the
        first time.
        """
        self.window = None
        self.clock = None
        self.screen = None

        self.space = None
        self.teleop = None
        self.render_buffer = None
        self.latest_action = None

        self.with_velocity = with_velocity
        self.with_target = with_target
        self.reset_to_state = reset_to_state
        self.coverage_arr = []

    def reset(self):
        self._build()

        # use legacy RandomState for compatibility
        state = self.reset_to_state
        if state is None:
            rs = self.random_state
            state = [rs.randint(50, 450), rs.randint(50, 450)]
            for _ in self.blocks:  # x, y, angle
                state += [rs.randint(100, 400), rs.randint(100, 400)]
                state += [rs.randn() * 2 * np.pi - np.pi]
            if self.with_velocity:
                state += [0, 0]  # set random velocity to 0
            state = np.array(state)
        self._set_state(state)
        self._touching = (self._n_points[0, 1:-1] > 0).tolist()  # the start's contacts
        self._kick_rng = np.random.default_rng(  # kicks replay given the seed and the state
            [int(self._seed), *np.asarray(state, np.float64).view(np.uint64).tolist()]
        )

        self.coverage_arr = []
        state = self._get_obs()
        visual = self._render_frame("rgb_array")
        proprio = state[:2]
        if self.with_velocity:
            proprio = np.concatenate((proprio, state[-2:]))
        observation = {
            "visual": visual,
            "proprio": proprio
        }
        return observation, state

    def step(self, action):
        self._simulate(action)

        # compute reward: the blocks' mean coverage of their goals
        goal_body = self._get_goal_pose_body(self.goal_pose)
        coverage = 0.0
        for block in self.blocks:
            goal_geom = pymunk_to_shapely(goal_body, block.shapes)
            block_geom = pymunk_to_shapely(block, block.shapes)
            intersection_area = goal_geom.intersection(block_geom).area
            coverage += intersection_area / goal_geom.area / len(self.blocks)
        reward = np.clip(coverage / self.success_threshold, 0, 1)
        done = False  # coverage > self.success_threshold

        self.coverage_arr.append(coverage)

        state = self._get_obs()
        # visual = self._render_frame("rgb_array")
        visual = self._render_frame("rgb_array")
        proprio = state[:2]
        if self.with_velocity:
            proprio = np.concatenate((proprio, state[-2:]))
        observation = {
            "visual": visual,
            "proprio": proprio
        }
        # observation = (
        #     einops.rearrange(observation, "H W C -> 1 C H W") / 255.0
        # )  # VCHW, range [0, 1]
        info = self._get_info()
        info["state"] = state
        info["max_coverage"] = max(self.coverage_arr)
        info["final_coverage"] = self.coverage_arr[-1]
        info["kicks"] = self.kicks  # per block, its kick in this env step: direction, speed

        return observation, reward, done, info

    def _simulate(self, action):
        """The physics of an env step under action (None: none), as step runs it: the PD
        substeps, the kicks and the contact record, without the reward, the frame or the info."""
        dt = 1.0 / self.sim_hz
        self._clear_contacts()
        self.kicks = np.zeros((len(self.blocks), 2))
        n_steps = self.sim_hz // self.control_hz
        if action is not None:
            action = self._target(action)
            self.latest_action = action
            drives = self._draw_kicks(n_steps)  # draw this step's kicks from the last's contacts
            for i in range(n_steps):
                # Step PD control.
                # self.agent.velocity = self.k_p * (act - self.agent.position)    # P control works too.
                acceleration = self.k_p * (action - self.agent.position) + self.k_v * (
                    Vec2d(0, 0) - self.agent.velocity
                )
                self.agent.velocity += acceleration * dt
                if i < n_steps - 1:  # drive all but the last substep, which moves the kicks on
                    self._drive(drives, dt)

                # Step physics.
                self.space.step(dt)
            self._touching = (self._n_points[0, 1:-1] > 0).tolist()  # keep for the next draw

    def render(self, mode):
        return self._render_frame(mode)

    def teleop_agent(self):
        TeleopAgent = collections.namedtuple("TeleopAgent", ["act"])

        def act(obs):
            act = None
            mouse_position = pymunk.pygame_util.from_pygame(
                Vec2d(*pygame.mouse.get_pos()), self.screen
            )
            if self.teleop or (mouse_position - self.agent.position).length < 30:
                self.teleop = True
                act = mouse_position
            return act

        return TeleopAgent(act)

    def _get_obs(self):
        obs = tuple(self.agent.position)
        for block in self.blocks:
            obs += tuple(block.position) + (block.angle % (2 * np.pi),)
        if self.with_velocity:
            obs += tuple(self.agent.velocity)
        return np.array(obs).astype(np.float32)

    def _get_goal_pose_body(self, pose):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (50, 100))
        body = pymunk.Body(mass, inertia)
        # preserving the legacy assignment order for compatibility
        # the order here doesn't matter somehow, maybe because CoM is aligned with body origin
        body.position = pose[:2].tolist()
        body.angle = pose[2]
        return body

    def _get_info(self):
        n = self._n_points[..., None]
        info = {
            "pos_agent": np.array(self.agent.position),
            "vel_agent": np.array(self.agent.velocity),
            "block_pose": np.array([v for b in self.blocks for v in (*b.position, b.angle)]),
            "goal_pose": self.goal_pose,
            "contacts": np.where(  # per pair, its points' mean location; NaN for no contact
                n > 0, self._point_sum / np.maximum(n, 1), np.nan
            ).astype(np.float32),
        }
        return info

    def _render_frame(self, mode):
        if self.window is None and mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode((self.window_size, self.window_size))
        if self.clock is None and mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        self.screen = canvas

        draw_options = DrawOptions(canvas)

        # Draw goal pose, every block's.
        goal_body = self._get_goal_pose_body(self.goal_pose)
        for shape in [s for b in self.blocks for s in b.shapes]:
            if isinstance(shape, pymunk.shapes.Circle):
                centre = goal_body.local_to_world(shape.offset)
                centre = pymunk.pygame_util.to_pygame(centre, draw_options.surface)
                pygame.draw.circle(canvas, self.goal_color, centre, round(shape.radius))
                continue
            goal_points = [
                pymunk.pygame_util.to_pygame(
                    goal_body.local_to_world(v), draw_options.surface
                )
                for v in shape.get_vertices()
            ]
            goal_points += [goal_points[0]]
            pygame.draw.polygon(canvas, self.goal_color, goal_points)

        if self.teleport is not None:  # the marker, on the floor under the bodies
            x, y = marker_box(self.teleport["marker"]).bounds[:2]
            pygame.draw.rect(canvas, MARKER_COLOR, (round(x), round(y), MARKER_SIZE, MARKER_SIZE))

        # Draw agent and block.
        self.space.debug_draw(draw_options)

        if mode == "human":
            # The following line copies our drawings from `canvas` to the visible window
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()

            # the clock is already ticked during in step for "human"

        img = np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))
        img = cv2.resize(img, (self.render_size, self.render_size))
        if self.render_action:
            if self.render_action and (self.latest_action is not None):
                action = np.array(self.latest_action)
                coord = (action / 512 * 96).astype(np.int32)
                marker_size = int(8 / 96 * self.render_size)
                thickness = int(1 / 96 * self.render_size)
                cv2.drawMarker(
                    img,
                    coord,
                    color=(255, 0, 0),
                    markerType=cv2.MARKER_CROSS,
                    markerSize=marker_size,
                    thickness=thickness,
                )
        return img

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()

    def seed(self, seed=None):
        if seed is None:
            seed = np.random.randint(0, 25536)
        self._seed = seed
        self.np_random = np.random.default_rng(seed)
        self.random_state = np.random.RandomState(seed)

    def _handle_collision(self, arbiter, space, data):
        """Count each contact point pymunk reports for the pair of entities whose shapes touch
        and sum its location, the midpoint of its two points, both ways round: logging only."""
        i, j = (self._entity(shape.body) for shape in arbiter.shapes)
        for point in arbiter.contact_point_set.points:
            mid = (point.point_a + point.point_b) / 2
            self._n_points[[i, j], [j, i]] += 1
            self._point_sum[[i, j], [j, i]] += tuple(mid)

    def _entity(self, body):
        """The body's index among the contacts' entities: the agent 0, block k k + 1, the walls
        (the static body) last."""
        if body is self.agent:
            return 0
        if body is self.space.static_body:
            return len(self.blocks) + 1
        return self.blocks.index(body) + 1

    def _clear_contacts(self):
        """Start an env step, as both step loops (_simulate; planning/oracle_hanqi.py's sim_step)
        do before they set its PD target: teleport (_teleport), then zero the contact record of
        the steps since the last call: per pair of entities (the agent, the blocks in order, the
        walls), the contact points and their locations' sum."""
        self._teleport()
        n = len(self.blocks) + 2
        self._n_points = np.zeros((n, n), np.int64)
        self._point_sum = np.zeros((n, n, 2))

    def _teleport(self):
        """In a world with a teleport ({marker, to}, px), move the first block whose footprint
        overlaps the marker's square (marker_box) to `to`, and the agent by the same vector, both
        at rest; the block keeps its angle. It runs at an env step's start, before the step's PD
        target (the agent's position + the relative action), so the step acts from the moved
        agent, and a block that ended the last step on the marker starts this one at `to`."""
        if self.teleport is None:
            return
        (x, y), half = self.teleport["marker"], MARKER_SIZE / 2
        bb = pymunk.BB(x - half, y - half, x + half, y + half)
        for block in self.blocks:
            near = any(shape.cache_bb().intersects(bb) for shape in block.shapes)  # cheap first
            if near and pymunk_to_shapely(block, block.shapes).intersects(marker_box((x, y))):
                shift = Vec2d(*self.teleport["to"]) - block.position
                block.position = tuple(self.teleport["to"])
                self.agent.position += shift
                block.angular_velocity = 0
                for body in (block, self.agent):
                    body.velocity = 0, 0
                    self.space.reindex_shapes_for_body(body)
                return

    def _target(self, action):
        """An env step's PD target for the action (env units), as the step starts: the agent's
        position + action x action_scale (relative; else action x action_scale alone). In a world
        with a rotated control ({x: px, amplitude: deg}), while the agent's x exceeds x, the
        relative displacement turns by amplitude x sin(4 phi), phi the first block's angle (rad),
        so the turn repeats with a square's look every 90 deg, and the turned target is clipped
        into ARENA, so the agent stays inside the walls; the turn keeps the norm. Both step loops
        (_simulate; planning/oracle_hanqi.py's sim_step) call it after _clear_contacts."""
        action = np.array(action) * self.action_scale
        if not self.relative:
            return action
        rule = self.rotated_control
        if rule is None or self.agent.position.x <= rule["x"]:  # no turn: the agent's own
            return self.agent.position + action
        theta = np.radians(rule["amplitude"]) * np.sin(4 * self.blocks[0].angle)
        c, s = np.cos(theta), np.sin(theta)
        turned = np.array([c * action[0] - s * action[1], s * action[0] + c * action[1]])
        return np.clip(self.agent.position + turned, *ARENA)  # keep the turned target inside

    def _draw_kicks(self, n_steps):
        """At an env step's start, draw a kick for each block whose object has a kick, {p,
        distance}, and that the agent touched in the last env step (after a reset, at the start
        state): with probability p, from the env's own RNG, the block moves distance px in a
        uniformly random direction within this env step, its contacts resolved. A substep moves a
        body by the velocity the substep before left it, so the drive (_drive) holds the kick's
        velocity through the first n_steps - 1 substeps' solves, the block moves in the last
        n_steps - 1, and the last velocity update (no force, damping 0) drops the kick: the block
        ends the step with what its contacts give it, as any block does. self.kicks gets its
        direction (rad) and speed (px/s); (0, 0) stays for a block not kicked. Returns {block
        index: velocity}."""
        drives = {}
        for i, obj in enumerate(self.objects):
            kick = obj.get("kick")
            if kick is None or not self._touching[i] or self._kick_rng.random() >= kick["p"]:
                continue
            angle = self._kick_rng.uniform(-np.pi, np.pi)
            speed = kick["distance"] * self.sim_hz / (n_steps - 1)  # px/s over n_steps - 1 moves
            drives[i] = speed * np.array([np.cos(angle), np.sin(angle)])
            self.kicks[i] = angle, speed
        return drives

    def _drive(self, drives, dt):
        """Hold each kicked block at its kick's velocity through the next substep's solve: the
        velocity update turns the force into that velocity, the space's damping (0) having
        removed the last one."""
        for i, velocity in drives.items():
            block = self.blocks[i]
            block.force = tuple(block.mass * velocity / dt)

    def _set_state(self, state):
        """state: the agent's xy, then x, y and angle per block, then (with_velocity) the
        agent's velocity."""
        if isinstance(state, np.ndarray):
            state = state.tolist()
        pos_agent = state[:2]
        n = 2 + 3 * len(self.blocks)
        vel_agent = tuple(state[n:]) if self.with_velocity else (0, 0)
        self.agent.velocity = vel_agent
        self.agent.position = pos_agent
        for i, block in enumerate(self.blocks):
            pos_block = state[2 + 3 * i : 4 + 3 * i]
            rot_block = state[4 + 3 * i]
            # setting angle rotates with respect to center of mass
            # therefore will modify the geometric position
            # if not the same as CoM
            # therefore should be modified first.
            if self.legacy:
                # for compatibility with legacy data
                block.position = pos_block
                block.angle = rot_block
            else:
                block.angle = rot_block
                block.position = pos_block

        # Run physics to take effect
        self.space.step(1.0 / self.sim_hz)

    def _set_state_local(self, state_local):
        agent_pos_local = state_local[:2]
        block_pose_local = state_local[2:]
        tf_img_obj = st.AffineTransform(
            translation=self.goal_pose[:2], rotation=self.goal_pose[2]
        )
        tf_obj_new = st.AffineTransform(
            translation=block_pose_local[:2], rotation=block_pose_local[2]
        )
        tf_img_new = st.AffineTransform(matrix=tf_img_obj.params @ tf_obj_new.params)
        agent_pos_new = tf_img_new(agent_pos_local)
        new_state = np.array(
            list(agent_pos_new[0])
            + list(tf_img_new.translation)
            + [tf_img_new.rotation]
        )
        self._set_state(new_state)
        return new_state

    def _snapshot(self):
        """What a copy of this env (_restore) needs to run on from where it stands: its world
        (the objects, the teleport, the rotated control and colours), the goal pose it renders,
        each body's pose and velocities (the agent's, then each block's), the kick RNG's state and
        the last step's contacts the next kick draws from. pymunk's contact cache is left out."""
        bodies = [self.agent, *self.blocks]
        return {
            "world": {"objects": copy.deepcopy(self.objects),
                      "teleport": copy.deepcopy(self.teleport),
                      "rotated_control": copy.deepcopy(self.rotated_control), "color": self.color,
                      "agent_color": self.agent_color, "goal_color": self.goal_color_override},
            "goal_pose": np.array(self.goal_pose),
            "bodies": [(b.angle, tuple(b.position), tuple(b.velocity), b.angular_velocity)
                       for b in bodies],
            "kick_rng": self._kick_rng.bit_generator.state,
            "touching": list(self._touching),
        }

    def _restore(self, snapshot):
        """Become the env a _snapshot was taken of: its world, built anew as reset builds it,
        then each body's angle, position and velocities set without a physics step."""
        world = snapshot["world"]
        self.objects = copy.deepcopy(world["objects"])
        self.teleport = copy.deepcopy(world["teleport"])
        self.rotated_control = copy.deepcopy(world["rotated_control"])
        self.color, self.agent_color = world["color"], world["agent_color"]
        self.goal_color_override = world["goal_color"]
        self._build()
        self.goal_pose = np.array(snapshot["goal_pose"])
        for body, (angle, position, velocity, spin) in zip(
            [self.agent, *self.blocks], snapshot["bodies"]
        ):
            body.angle = angle  # first: a block's position is set about its centre of gravity
            body.position = position
            body.velocity = velocity
            body.angular_velocity = spin
            self.space.reindex_shapes_for_body(body)
        self._kick_rng = np.random.default_rng()
        self._kick_rng.bit_generator.state = snapshot["kick_rng"]
        self._touching = list(snapshot["touching"])

    def set_task_goal(self, goal):
        self.goal_pose = goal

    def _build(self):
        """A new space of the walls, the agent and the blocks (_setup), with the block's centre of
        gravity and the space's damping when set, as reset builds it."""
        self._setup()
        if self.block_cog is not None:
            for block in self.blocks:
                block.center_of_gravity = self.block_cog
        if self.damping is not None:
            self.space.damping = self.damping

    def _setup(self):
        self.space = pymunk.Space()
        self.space.gravity = 0, 0
        self.space.damping = 0
        self.teleop = False
        self.render_buffer = list()

        # Add walls.
        walls = [
            self._add_segment((5, 506), (5, 5), 2),
            self._add_segment((5, 5), (506, 5), 2),
            self._add_segment((506, 5), (506, 506), 2),
            self._add_segment((5, 506), (506, 506), 2),
        ]
        self.space.add(*walls)

        # Add agent, blocks, and goal zone.
        self.agent = self.add_circle((256, 400), 15)
        # self.block = self.add_tee((256, 300), 0)
        self.blocks = []
        for o in self.objects:
            block = self.add_shape(o["shape"], (256, 300), 0, color=self.color, scale=40)
            for vertices in o.get("grown", []):
                self._attach(block, vertices)
            self.blocks.append(block)
        self.block = self.blocks[0]  # the first block, for code of one-block worlds
        if getattr(self, "goal_color_override", None) is not None:
            self.goal_color = pygame.Color(self.goal_color_override)
        elif self.with_target:
            self.goal_color = pygame.Color("LightGreen")
        else:
            self.goal_color = pygame.Color("White")
        self.goal_pose = np.array([256, 256, np.pi / 4])  # x, y, theta (in radians)

        # Add collision handling
        self.collision_handeler = self.space.add_collision_handler(0, 0)
        self.collision_handeler.post_solve = self._handle_collision
        self._clear_contacts()  # no teleport lasts from here: reset and _restore place the bodies

        self.max_score = 50 * 100
        self.success_threshold = 0.95  # 95% coverage.

    def grow(self, i, vertices):
        """Grow block i in place by a convex polygon (body frame, px), kept at later resets."""
        obj = self.objects[i]
        obj["grown"] = [*obj.get("grown", []), vertices]
        self._attach(self.blocks[i], vertices)

    def reshape(self, i, shape):
        """Rebuild block i in place as `shape` at angle 0, kept at later resets: the body keeps its
        position and velocity; its growths go, and its mass and moment are the shape's, as a reset
        builds it."""
        old = self.blocks[i]
        block = self.add_shape(shape, old.position, 0, color=self.color, scale=40)
        block.velocity, block.angular_velocity = old.velocity, old.angular_velocity
        self.space.remove(old, *old.shapes)
        self.blocks[i], self.objects[i] = block, {"shape": shape}
        self.block = self.blocks[0]

    def _attach(self, block, vertices):
        """Attach a convex polygon (body frame, px) to the block as one more part at the block's
        density: its mass, centre of gravity and moment become the union's (parallel axes). The
        body frame stays, so the state's pose and every old part stay where they are in the
        world."""
        area = math.fsum(s.area for s in block.shapes)  # the old parts; fsum: in any set order
        old = next(iter(block.shapes))
        part = pymunk.Poly(block, vertices)
        part.color, part.filter = old.color, old.filter
        m0, c0 = block.mass, block.center_of_gravity
        m1 = m0 * part.area / area
        cog = (m0 * c0 + m1 * part.center_of_gravity) / (m0 + m1)
        moment = block.moment + m0 * (c0 - cog).get_length_sqrd()  # the old parts about cog
        moment += pymunk.moment_for_poly(m1, vertices, -cog)  # the new part about cog
        position = block.position
        block.mass, block.moment, block.center_of_gravity = m0 + m1, moment, cog
        block.position = position  # keep the body frame: setting the cog alone would move it
        self.space.add(part)

    def _add_segment(self, a, b, radius):
        shape = pymunk.Segment(self.space.static_body, a, b, radius)
        shape.color = pygame.Color(
            "LightGray"
        )  # https://htmlcolorcodes.com/color-names
        return shape

    def add_circle(self, position, radius):
        body = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        body.position = position
        body.friction = 1
        shape = pymunk.Circle(body, radius)
        shape.color = pygame.Color(getattr(self, "agent_color", "RoyalBlue"))
        self.space.add(body, shape)
        return body

    def add_box(self, position, height, width):
        mass = 1
        inertia = pymunk.moment_for_box(mass, (height, width))
        body = pymunk.Body(mass, inertia)
        body.position = position
        shape = pymunk.Poly.create_box(body, (height, width))
        shape.color = pygame.Color("LightSlateGray")
        self.space.add(body, shape)
        return body

    def add_tee(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):  
        scale=30
        mass = 1
        length = 4
        vertices1 = [
            (-length * scale / 2, scale),
            (length * scale / 2, scale),
            (length * scale / 2, 0),
            (-length * scale / 2, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-scale / 2, scale),
            (-scale / 2, length * scale),
            (scale / 2, length * scale),
            (scale / 2, scale),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body
    
    def add_small_tee(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        vertices1 = [
            (-3 * scale / 2, scale),
            (3 * scale / 2, scale),
            (3 * scale / 2, 0),
            (-3 * scale / 2, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-scale / 2, scale),
            (-scale / 2, 2 * scale),
            (scale / 2, 2 * scale),
            (scale / 2, scale),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices2)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body

    def add_plus(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        vertices1 = [
            (-3 * scale / 2, scale / 2),
            (3 * scale / 2, scale / 2),
            (3 * scale / 2, -scale / 2),
            (-3 * scale / 2, -scale / 2),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-scale / 2, scale / 2),
            (-scale / 2, 3 * scale / 2),
            (scale / 2, scale / 2),
            (scale / 2, 3 * scale / 2),
        ]
        vertices3 = [
            (-scale / 2, -scale / 2),
            (-scale / 2, -3 * scale / 2),
            (scale / 2, -scale / 2),
            (scale / 2, -3 * scale / 2),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices1)
        inertia3 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1 + inertia2 + inertia3)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape3 = pymunk.Poly(body, vertices3)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape3.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        shape3.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity + shape3.center_of_gravity
        ) / 3
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2, shape3)
        return body

    def add_L(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        length = 2
        vertices1 = [
            (0, 0),
            (0, scale * length),
            (scale * length / 2, scale * length),
            (scale * length / 2, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (0, 0),
            (scale * length, 0),
            (scale * length, -scale * length / 2),
            (0, -scale * length / 2),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices2)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body

    def add_Z(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        length = 2
        vertices1 = [
            (0, 0),
            (0, length * scale / 2),
            (length * scale, length * scale / 2),
            (length * scale, 0),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        vertices2 = [
            (-length * scale / 2, 0),
            (length * scale / 2, 0),
            (length * scale / 2, -length * scale / 2),
            (-length * scale / 2, -length * scale / 2),
        ]
        inertia2 = pymunk.moment_for_poly(mass, vertices=vertices2)
        body = pymunk.Body(mass, inertia1 + inertia2)
        shape1 = pymunk.Poly(body, vertices1)
        shape2 = pymunk.Poly(body, vertices2)
        shape1.color = pygame.Color(color)
        shape2.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        shape2.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = (
            shape1.center_of_gravity + shape2.center_of_gravity
        ) / 2
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1, shape2)
        return body

    def add_square(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        vertices1 = [
            (-scale, -scale),
            (-scale, scale),
            (scale, scale),
            (scale, -scale),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1)
        shape1 = pymunk.Poly(body, vertices1)
        shape1.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = shape1.center_of_gravity
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1)
        return body

    def add_disc(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        radius = 2 * scale / np.sqrt(np.pi)  # the area of add_square's at the same scale
        body = pymunk.Body(mass, pymunk.moment_for_circle(mass, 0, radius))
        shape1 = pymunk.Circle(body, radius)
        shape1.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1)
        return body

    def add_triangle(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        side = 4 * scale / 3**0.25  # equilateral, the area of add_square's at the same scale
        r = side / (2 * np.sqrt(3))  # the inradius; the circumradius is 2r
        vertices1 = [(0, -2 * r), (side / 2, r), (-side / 2, r)]  # a vertex toward -y
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1)
        shape1 = pymunk.Poly(body, vertices1)
        shape1.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = shape1.center_of_gravity
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1)
        return body

    def add_I(
        self,
        position,
        angle,
        scale=30,
        color="LightSlateGray",
        mask=pymunk.ShapeFilter.ALL_MASKS(),
    ):
        mass = 1
        vertices1 = [
            (-scale / 2, -scale * 2),
            (-scale / 2, scale * 2),
            (scale / 2, scale * 2),
            (scale / 2, -scale * 2),
        ]
        inertia1 = pymunk.moment_for_poly(mass, vertices=vertices1)
        body = pymunk.Body(mass, inertia1)
        shape1 = pymunk.Poly(body, vertices1)
        shape1.color = pygame.Color(color)
        shape1.filter = pymunk.ShapeFilter(mask=mask)
        body.center_of_gravity = shape1.center_of_gravity
        body.position = position
        body.angle = angle
        body.friction = 1
        self.space.add(body, shape1)
        return body

    def add_shape(self, shape, *args, **kwargs):
        # Dispatch method based on the 'shape' parameter
        if shape == "L":
            return self.add_L(*args, **kwargs)
        elif shape == "T":
            return self.add_tee(*args, **kwargs)
        elif shape == "Z":
            return self.add_Z(*args, **kwargs)
        elif shape == "square":
            return self.add_square(*args, **kwargs)
        elif shape == "I":
            return self.add_I(*args, **kwargs)
        elif shape == "small_tee":
            return self.add_small_tee(*args, **kwargs)
        elif shape == "circle":
            return self.add_disc(*args, **kwargs)
        elif shape == "triangle":
            return self.add_triangle(*args, **kwargs)
        if shape == "+":
            return self.add_plus(*args, **kwargs)
        else:
            raise ValueError(f"Unknown shape type: {shape}")


_PERIODS = (np.pi / 2, 2 * np.pi / 3, np.pi)  # try the finest turn first


def block_polygons(obj):
    """An object's polygons in its body frame, px, as update_env takes it ({shape, grown}): the
    env's own builder's on an empty space (a circle's footprint's 64-gon), then the triangles
    grown onto it. A state's object sits at position + R(angle) v, as pymunk's local_to_world
    maps it."""
    builder = object.__new__(PushTEnv)  # skip __init__: it draws a seed from the global RNG
    builder.space = pymunk.Space()
    body = builder.add_shape(obj["shape"], (0, 0), 0, scale=40)  # as PushTEnv._setup builds it
    geom = pymunk_to_shapely(body, body.shapes)
    polygons = [np.array(g.exterior.coords[:-1]) for g in geom.geoms]
    return polygons + [np.array(t) for t in obj.get("grown", [])]


@functools.lru_cache(maxsize=None)
def block_symmetry(shape, grown=()):
    """An object's rotational symmetry, from its outline (block_polygons' of {shape, grown};
    grown: its triangles as tuples): the finest of _PERIODS (rad) by which the outline turns into
    itself about its area centroid, the one point such a turn keeps, and that centroid (body
    frame, px, rounded to 1e-6 px, so a centre at the origin is the origin itself); else none,
    (2 pi, the origin). e.g. a square's (pi / 2, (0, 0)), a Z's (pi, (20, 0))."""
    outline = unary_union([sg.Polygon(p) for p in block_polygons({"shape": shape, "grown": grown})])
    centre = outline.centroid
    for period in _PERIODS:
        turned = rotate(outline, period, origin=centre, use_radians=True)
        if outline.symmetric_difference(turned).area < 1e-9 * outline.area:
            return period, tuple(float(v) + 0.0 for v in np.round((centre.x, centre.y), 6))
    return 2 * np.pi, (0.0, 0.0)


class PymunkKeypointManager:
    def __init__(
        self,
        local_keypoint_map: Dict[str, np.ndarray],
        color_map: Optional[Dict[str, np.ndarray]] = None,
    ):
        """
        local_keypoint_map:
            "<attribute_name>": (N,2) floats in object local coordinate
        """
        if color_map is None:
            cmap = cm.get_cmap("tab10")
            color_map = dict()
            for i, key in enumerate(local_keypoint_map.keys()):
                color_map[key] = (np.array(cmap.colors[i]) * 255).astype(np.uint8)

        self.local_keypoint_map = local_keypoint_map
        self.color_map = color_map

    @property
    def kwargs(self):
        return {
            "local_keypoint_map": self.local_keypoint_map,
            "color_map": self.color_map,
        }

    @classmethod
    def create_from_pusht_env(cls, env, n_block_kps=9, n_agent_kps=3, seed=0, **kwargs):
        rng = np.random.default_rng(seed=seed)
        local_keypoint_map = dict()
        for name in ["block", "agent"]:
            self = env
            self.space = pymunk.Space()
            if name == "agent":
                self.agent = obj = self.add_circle((256, 400), 15)
                n_kps = n_agent_kps
            else:
                self.block = obj = self.add_tee((256, 300), 0)
                n_kps = n_block_kps

            self.screen = pygame.Surface((512, 512))
            self.screen.fill(pygame.Color("white"))
            draw_options = DrawOptions(self.screen)
            self.space.debug_draw(draw_options)
            # pygame.display.flip()
            img = np.uint8(pygame.surfarray.array3d(self.screen).transpose(1, 0, 2))
            obj_mask = (img != np.array([255, 255, 255], dtype=np.uint8)).any(axis=-1)

            tf_img_obj = cls.get_tf_img_obj(obj)
            xy_img = np.moveaxis(np.array(np.indices((512, 512))), 0, -1)[:, :, ::-1]
            local_coord_img = tf_img_obj.inverse(xy_img.reshape(-1, 2)).reshape(
                xy_img.shape
            )
            obj_local_coords = local_coord_img[obj_mask]

            # furthest point sampling
            init_idx = rng.choice(len(obj_local_coords))
            obj_local_kps = farthest_point_sampling(obj_local_coords, n_kps, init_idx)
            small_shift = rng.uniform(0, 1, size=obj_local_kps.shape)
            obj_local_kps += small_shift

            local_keypoint_map[name] = obj_local_kps

        return cls(local_keypoint_map=local_keypoint_map, **kwargs)

    @staticmethod
    def get_tf_img(pose: Sequence):
        pos = pose[:2]
        rot = pose[2]
        tf_img_obj = st.AffineTransform(translation=pos, rotation=rot)
        return tf_img_obj

    @classmethod
    def get_tf_img_obj(cls, obj: pymunk.Body):
        pose = tuple(obj.position) + (obj.angle,)
        return cls.get_tf_img(pose)

    def get_keypoints_global(
        self, pose_map: Dict[set, Union[Sequence, pymunk.Body]], is_obj=False
    ):
        kp_map = dict()
        for key, value in pose_map.items():
            if is_obj:
                tf_img_obj = self.get_tf_img_obj(value)
            else:
                tf_img_obj = self.get_tf_img(value)
            kp_local = self.local_keypoint_map[key]
            kp_global = tf_img_obj(kp_local)
            kp_map[key] = kp_global
        return kp_map

    def draw_keypoints(self, img, kps_map, radius=1):
        scale = np.array(img.shape[:2]) / np.array([512, 512])
        for key, value in kps_map.items():
            color = self.color_map[key].tolist()
            coords = (value * scale).astype(np.int32)
            for coord in coords:
                cv2.circle(img, coord, radius=radius, color=color, thickness=-1)
        return img

    def draw_keypoints_pose(self, img, pose_map, is_obj=False, **kwargs):
        kp_map = self.get_keypoints_global(pose_map, is_obj=is_obj)
        return self.draw_keypoints(img, kps_map=kp_map, **kwargs)


class PushTKeypointsEnv(PushTEnv):
    def __init__(
        self,
        legacy=False,
        block_cog=None,
        damping=None,
        render_size=96,
        keypoint_visible_rate=1.0,
        agent_keypoints=False,
        draw_keypoints=False,
        reset_to_state=None,
        render_action=False,
        local_keypoint_map: Dict[str, np.ndarray] = None,
        color_map: Optional[Dict[str, np.ndarray]] = None,
    ):
        super().__init__(
            legacy=legacy,
            block_cog=block_cog,
            damping=damping,
            render_size=render_size,
            reset_to_state=reset_to_state,
            render_action=render_action,
        )
        ws = self.window_size

        if local_keypoint_map is None:
            # create default keypoint definition
            kp_kwargs = self.genenerate_keypoint_manager_params()
            local_keypoint_map = kp_kwargs["local_keypoint_map"]
            color_map = kp_kwargs["color_map"]

        # create observation spaces
        Dblockkps = np.prod(local_keypoint_map["block"].shape)
        Dagentkps = np.prod(local_keypoint_map["agent"].shape)
        Dagentpos = 2

        Do = Dblockkps
        if agent_keypoints:
            # blockkp + agnet_pos
            Do += Dagentkps
        else:
            # blockkp + agnet_kp
            Do += Dagentpos
        # obs + obs_mask
        Dobs = Do * 2

        low = np.zeros((Dobs,), dtype=np.float64)
        high = np.full_like(low, ws)
        # mask range 0-1
        high[Do:] = 1.0

        # (block_kps+agent_kps, xy+confidence)
        self.observation_space = spaces.Box(
            low=low, high=high, shape=low.shape, dtype=np.float64
        )

        self.keypoint_visible_rate = keypoint_visible_rate
        self.agent_keypoints = agent_keypoints
        self.draw_keypoints = draw_keypoints
        self.kp_manager = PymunkKeypointManager(
            local_keypoint_map=local_keypoint_map, color_map=color_map
        )
        self.draw_kp_map = None

    @classmethod
    def genenerate_keypoint_manager_params(cls):
        env = PushTEnv()
        kp_manager = PymunkKeypointManager.create_from_pusht_env(env)
        kp_kwargs = kp_manager.kwargs
        return kp_kwargs

    def _get_obs(self):
        # get keypoints
        obj_map = {"block": self.block}
        if self.agent_keypoints:
            obj_map["agent"] = self.agent

        kp_map = self.kp_manager.get_keypoints_global(pose_map=obj_map, is_obj=True)
        # python dict guerentee order of keys and values
        kps = np.concatenate(list(kp_map.values()), axis=0)

        # select keypoints to drop
        n_kps = kps.shape[0]
        visible_kps = self.np_random.random(size=(n_kps,)) < self.keypoint_visible_rate
        kps_mask = np.repeat(visible_kps[:, None], 2, axis=1)

        # save keypoints for rendering
        vis_kps = kps.copy()
        vis_kps[~visible_kps] = 0
        draw_kp_map = {"block": vis_kps[: len(kp_map["block"])]}
        if self.agent_keypoints:
            draw_kp_map["agent"] = vis_kps[len(kp_map["block"]) :]
        self.draw_kp_map = draw_kp_map

        # construct obs
        obs = kps.flatten()
        obs_mask = kps_mask.flatten()
        if not self.agent_keypoints:
            # passing agent position when keypoints are not available
            agent_pos = np.array(self.agent.position)
            obs = np.concatenate([obs, agent_pos])
            obs_mask = np.concatenate([obs_mask, np.ones((2,), dtype=bool)])

        # obs, obs_mask
        obs = np.concatenate([obs, obs_mask.astype(obs.dtype)], axis=0)
        return obs

    def _render_frame(self, mode):
        img = super()._render_frame(mode)
        if self.draw_keypoints:
            self.kp_manager.draw_keypoints(
                img, self.draw_kp_map, radius=int(img.shape[0] / 96)
            )
        return img
