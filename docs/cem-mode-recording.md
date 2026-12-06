# Record candidate representations for exploration analysis

Use `cem_detail_windows` in an online training run to retain the predicted visual features of
selected CEM calls, including standard CEM, DNS and horizon schedules:

```text
cem_detail_windows='[[101,125],[4901,4925],[9901,9925]]'
```

The windows are inclusive loop steps, not CEM iteration numbers. The default is an empty list
(off). `record_trajectory=true` is required. Contact or random steps write no sidecar. This
option does not change evaluation logging or enable any new training run.

Each `cem_details/step<step>_goal<goal>.npz` contains:

- `cem_visual`: float32 `(iterations, candidates, horizon, visual_dimensions)`. These are the
  predicted visual tokens passed to DNS's descriptor function, copied from the scoring forward
  pass; patch and embedding dimensions are flattened per frame. There is no second rollout.
- `cem_actions`: float32 `(iterations, candidates, horizon, action_dimensions)`. These are the
  normalized, projected actions actually scored, with environment-action chunks packed into
  model steps. The ordinary row's `actions` still holds only the executed chunk.
- `cem_pos`, `cem_score`, `cem_plan`, `cem_plan_path`, and available `cem_elite` / `cem_dns`
  fields: the same candidate ordering and meaning as the ordinary trajectory log.
- `cem_horizon`: each iteration's scored horizon. Short iterations have NaN padding in the
  candidate actions and visual features. Exclude padding from distance calculations.
- `step`, `goal`, `schema_version`, `descriptor`, `action_units`, `objective`: alignment and
  interpretation metadata. `goal` here is the planner's batch index, not a target state.

These features describe agent and object appearance. They are not object-only features or the
prediction-error head's hidden activations. Under DNS, `cem_elite` marks new selected parents,
not carried parents. The sidecar holds the current candidate batches, not the carried pool.

The recorder copies features to CPU before a later CUDA-graph rollout can overwrite its
buffers. Every call is written atomically and drained separately from the 500-step row buffer.
Logging adds no model pass, random draw, simulator step or gradient update. Copying and
compression add wall time.

At 10 iterations, 200 candidates, 5 model steps and 384 visual dimensions, features alone take
15.36 MB per call before compression (153.6 GB for 10,000 calls). Use selected windows. Future
analyses can compare the flattened visual trajectories, physical agent paths, or a declared
normalized combination. Existing logs cannot recover exact historical DNS neighborhoods.
