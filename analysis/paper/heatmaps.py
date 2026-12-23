"""What the report reads from a CEM run's curiosity heatmaps (the trajectory's cem_score_map, the
predicted one, and cem_score_map_true): the plan a probe row executes, a map's best cell, and
checks(run), per probe window the numbers of the report's section on the heatmaps. figures.py's
scoremap draws from them and writes them to scoremap.json.

A cell [i, j] (row i in y, column j in x) has its centre at ((j + 0.5) * SIDE, (i + 0.5) * SIDE)
px, the grid over the env's 512 px frame (online/trajectory.py). A map's best cell is its
np.nanargmax: a score is minus the loss CEM minimises, so the best is the highest."""

import numpy as np
from omegaconf import OmegaConf

from analysis import readout as R

SIDE = R.ARENA_PX / R.SCORE_MAP_CELLS  # px, a cell
FIELDS = ("step", "mapped", "planned", "states", "cem_score_map", "cem_score_map_true",
          "cem_plan_path", "cem_score")
MEDIANS = ("score_margin", "cem_best", "map_best")  # per window their medians; the rest, means


def execute_steps(run):
    """The model steps the run executes of each plan; 1 in a run from before the setting."""
    return int(OmegaConf.load(run / ".hydra" / "config.yaml").policy.get("execute_steps", 1))


def plan_row(t, i, k):
    """The row whose plan row i executes: i where CEM planned, else the last planned row
    before it within the plan's k steps; None within no plan."""
    rows = np.flatnonzero(t["planned"][: i + 1])
    return int(rows[-1]) if len(rows) and i - rows[-1] < k else None


def plan_index(t, field, i):
    """Row i's entry of a field the planned rows hold (cem_plan_path, cem_score); None where CEM
    did not plan."""
    rows = np.flatnonzero(t["planned"])
    assert len(rows) == len(t[field]), (field, len(t[field]), len(rows))
    j = int(np.searchsorted(rows, i))
    return j if j < len(rows) and rows[j] == i else None


def best_cell(cells):
    """A map's best cell (i, j)."""
    return np.unravel_index(np.nanargmax(cells), cells.shape)


def _centres(maps):
    """Each map's best cell's centre (x, y), px: (rows, 2)."""
    i, j = np.unravel_index(np.nanargmax(maps.reshape(len(maps), -1), 1), maps.shape[1:])
    return np.stack([(j + 0.5) * SIDE, (i + 0.5) * SIDE], -1)


def checks(run):
    """Per probe window (10,) of a run that plans at every step, over its 100 probe rows:
    - optimum_distance: the predicted and the true best cells' distance, px (readout scoremap's);
    - plan_to_pred, plan_to_true: the end of the plan CEM executes to each best cell, px;
    - cem_beats_map: the share of rows whose best last-iteration candidate scores at least the
      predicted map's best cell; score_margin the difference, cem_best and map_best the two;
    - true_to_block, pred_to_block: each best cell to the block's centre at the row's start, px;
      cells_to_block: the reachable cells' mean distance to it."""
    k, horizon = execute_steps(run), OmegaConf.load(run / "cem.yaml").horizon
    rows = {}
    for f in sorted((run / "trajectory").glob("steps*.npz"),
                    key=lambda p: int(p.stem[5:].split("-")[0])):
        with np.load(f) as z:
            if not z["mapped"].any():
                continue
            t = {key: z[key] for key in FIELDS}
        steps, pred, true = R._paired_maps(t)
        idx = np.searchsorted(t["step"], steps)
        assert np.array_equal(t["step"][idx], steps) and t["mapped"][idx].all()
        assert all(plan_row(t, int(i), k) == i for i in idx), f"{f}: a probe row of an older plan"
        n = np.array([plan_index(t, "cem_plan_path", int(i)) for i in idx])
        assert np.array_equal(n, [plan_index(t, "cem_score", int(i)) for i in idx])
        end = t["cem_plan_path"][n, -1].astype(np.float64)  # (rows, 2) px, after the last env step
        at_pred, at_true = _centres(pred), _centres(true)
        cem_best = t["cem_score"][n, -1].astype(np.float64).max(-1)  # the last iteration's best
        map_best = np.nanmax(pred.reshape(len(pred), -1), 1)
        block = t["states"][idx, 0, 2:4].astype(np.float64)
        j, i = np.meshgrid(np.arange(R.SCORE_MAP_CELLS), np.arange(R.SCORE_MAP_CELLS))
        cells = np.stack([(j + 0.5) * SIDE, (i + 0.5) * SIDE], -1)  # (cells, cells, 2) x, y
        to_block = np.linalg.norm(cells[None] - block[:, None, None], axis=-1)
        reachable = np.where(np.isfinite(pred), to_block, np.nan).reshape(len(idx), -1)
        for key, v in {"window": (steps - 1) // 1000,
                       "optimum_distance": R._map_errors(pred, true, horizon)["distance"],
                       "plan_to_pred": np.linalg.norm(end - at_pred, axis=-1),
                       "plan_to_true": np.linalg.norm(end - at_true, axis=-1),
                       "cem_beats_map": cem_best >= map_best, "score_margin": cem_best - map_best,
                       "cem_best": cem_best, "map_best": map_best,
                       "true_to_block": np.linalg.norm(at_true - block, axis=-1),
                       "pred_to_block": np.linalg.norm(at_pred - block, axis=-1),
                       "cells_to_block": np.nanmean(reachable, 1)}.items():
            rows.setdefault(key, []).append(v)
    rows = {key: np.concatenate(v) for key, v in rows.items()}
    w = rows.pop("window")
    assert np.array_equal(np.unique(w, return_counts=True)[1], [100] * 10), run
    return {key: np.array([(np.median if key in MEDIANS else np.mean)(v[w == x])
                           for x in range(10)]) for key, v in rows.items()}
