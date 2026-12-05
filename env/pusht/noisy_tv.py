"""PushObj with a noisy TV on the block (Burda et al. 2018, "Large-Scale Study of
Curiosity-Driven Learning"): while the agent has not touched the block for more than `idle_s`
seconds, the block shows a new uniform-random colour every env step. The agent's touch freezes
the colour it has and restarts the count; a wall's does not, so a block parked on a wall plays.

So a frame changes more when the agent leaves the block alone than when it pushes it: a push
moves the block a few pixels, a recolour changes every pixel of it. An explorer rewarded for
pixel change or prediction error can score by watching the block instead of playing with it.

The state and proprio are PushObj's; `info["block_color"]` is the RGB the frame shows and
`info["idle_steps"]` the env steps since the last touch.
"""
import numpy as np
import pygame

from env.pusht.pusht_wrapper import PushTWrapper


class NoisyTVPushTWrapper(PushTWrapper):
    def __init__(self, idle_s=2.0, **kwargs):
        super().__init__(**kwargs)
        self._idle_max = int(round(idle_s * self.control_hz))  # 2 s = 20 steps at 10 Hz

    def reset(self):
        self._idle_steps, self._touched = 0, False
        return super().reset()

    def step(self, action):
        self._touched = False  # set by _handle_collision when the agent touches the block
        obs, reward, done, info = super().step(action)
        self._idle_steps = 0 if self._touched else self._idle_steps + 1
        if self._idle_steps > self._idle_max:  # idle for more than idle_s: recolour, redraw
            rgb = self.np_random.integers(0, 256, size=3)
            for shape in self.block.shapes:
                shape.color = pygame.Color(*rgb.tolist())
            obs["visual"] = self._render_frame("rgb_array")
        info["block_color"] = np.array(next(iter(self.block.shapes)).color[:3])
        info["idle_steps"] = self._idle_steps
        return obs, reward, done, info

    def _handle_collision(self, arbiter, space, data):
        super()._handle_collision(arbiter, space, data)
        bodies = {s.body for s in arbiter.shapes}
        if self.block in bodies and self.agent in bodies:  # the agent on the block
            self._touched = True
