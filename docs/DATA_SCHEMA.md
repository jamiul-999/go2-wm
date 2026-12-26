# HDF5 dataset schema

A shard contains one group per complete episode:

```text
/episodes/<episode_id>/
  obs                 float [T, obs_dim]
  actions             float [T, action_dim]
  rewards             float [T]
  next_obs            float [T, obs_dim]
  terminated          bool  [T]
  truncated           bool  [T]
  ground_truth_obs    optional [T, state_dim]
  high_level_commands optional [T, command_dim]
  low_level_actions   optional [T, actuator_dim]
  rgb                 optional [F, H, W, C]
  depth               optional [F, H, W] or [F, H, W, 1]
  frame_timestamps    optional [F]
  sim_timestamps      optional [T]
```

Episode group attributes:
- `num_transitions`
- `metadata_json`: seed, simulator/task/controller identifiers, domain parameters, terrain and configuration details.

The writer validates required transition-array lengths and finite floating-point values. Camera frames may be lower-rate than control transitions; frame timestamps therefore align to the camera stream, not necessarily one-to-one with T. Extend the collector adapter to attach complete camera arrays after rollout when using asynchronous/low-rate cameras.

The `obs` field is the observation actually provided to the model/policy. Ground truth is a separate optional evaluation-only stream. Never train on `ground_truth_obs` unless the research question explicitly defines it as an input.
