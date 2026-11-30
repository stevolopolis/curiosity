"""The stream as video: each env step's frame, as the model sees it, with the task's goal drawn in.

Drawing only: no env calls and no RNG, so recording leaves the stream unchanged.
"""

import cv2
import numpy as np
import pymunk

from env.pusht.pusht_env import PushTEnv, pymunk_to_shapely

ORANGE, INK = (235, 104, 52), (11, 11, 11)
FONT = cv2.FONT_HERSHEY_SIMPLEX
HEADER = 40  # px of text above each frame
SCALE = 2  # frame upscale, for readability; at 1 the header would not fit the 224 px width
WINDOW = 512  # px; the env draws at this size, then resizes to its render_size
AGENT_RADIUS = 15  # px at WINDOW, as PushTEnv._setup builds the agent


class StreamVideo:
    """Buffers the stream's frames, scaled up, each with the current task's goal drawn on it in
    orange (each block's outline at its goal pose, a ring at the agent's goal position) under a
    header. add() returns the buffered frames every `every` env steps; flush() the rest."""

    def __init__(self, every, policy, environment):
        self.every = every
        self.title = f"policy {policy} | environment {environment}"
        self.env_step = 0
        self._frames = []
        self._task = None

    def set_task(self, index, n_tasks, state_g, world):
        """Draw this task's goal from the next frame on; state_g is the env state at the goal, in
        the world (stage_world) of the task's stage, its objects in the state's order."""
        polygons = []
        for i, obj in enumerate(world["objects"]):
            x, y, angle = state_g[2 + 3 * i : 5 + 3 * i]
            c, s = np.cos(angle), np.sin(angle)
            rot = np.array([[c, s], [-s, c]])  # row vectors: v @ rot = R(angle) v
            polygons += [p @ rot + (x, y) for p in block_polygons(obj)]  # px at WINDOW
        shapes = ", ".join(o["shape"] for o in world["objects"])
        self._task = {
            "label": f"task {index + 1}/{n_tasks}: {shapes}",
            "polygons": polygons,
            "agent": np.asarray(state_g[:2]),
        }

    def add(self, frame, update, loss):
        """Append one env step's frame, drawn on; return the buffer once it holds `every` steps.
        update: updates so far; loss: the last update's train/adajepa_loss (None before one)."""
        self.env_step += 1
        size = frame.shape[0] * SCALE
        px = size / WINDOW
        img = np.full((HEADER + size, size, 3), 255, np.uint8)
        view = img[HEADER:]
        view[:] = cv2.resize(frame, (size, size), interpolation=cv2.INTER_NEAREST)
        polygons = [np.round(p * px).astype(np.int32) for p in self._task["polygons"]]
        cv2.polylines(view, polygons, True, ORANGE, 2, cv2.LINE_AA)
        centre = tuple(int(v) for v in np.round(self._task["agent"] * px))
        cv2.circle(view, centre, round(AGENT_RADIUS * px), ORANGE, 2, cv2.LINE_AA)
        loss = "-" if loss is None else f"{loss:.4g}"
        _text(img, f"{self.title} | {self._task['label']}", 16)
        _text(img, f"env step {self.env_step} | update {update} | adajepa_loss {loss}", 34)
        self._frames.append(img)
        return self.flush() if self.env_step % self.every == 0 else None

    def flush(self):
        """Return the buffered frames and empty the buffer."""
        frames, self._frames = self._frames, []
        return frames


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


def _text(img, text, y):
    cv2.putText(img, text, (6, y), FONT, 0.45, INK, 1, cv2.LINE_AA)
