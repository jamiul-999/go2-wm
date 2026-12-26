# Go2 rollout NPZ schema

The checkpoint-backed recorder writes one episode per invocation to
`go2_rollout.npz`, plus `rollout_manifest.json`. The NPZ is deliberately
compatible with the original Phase 1 arrays while separating policy inputs,
controller outputs, applied targets and simulator state.

## Time and transition alignment

Each row at index (t) represents one control transition:

`ground_truth__*` and `obs__*` describe the state available before the action.
`policy_action_raw`, `environment_action`, `command_twist` describe the
decision/control sent for that transition.
`rewards[t]`, `terminated[t]`, `truncated[t]` describe its result.
`next_ground_truth__*` and `next_obs__*` describe the post-step state returned
by the environment. The recorder disables auto-reset, so a terminal row is not
silently paired with a new episode's initial state.

`episode_id` is currently all zero because this CLI records one episode.
`timestep` is zero-based within that episode. Simulator time is also stored in
`ground_truth__sim_time` and its next-state equivalent.

## Preserved observations

For every observation group, the recorder stores:

- `obs__actor`, `next_obs__actor`
- `obs__critic`, `next_obs__critic`

These are the actual model/controller observations, including any observation
noise, relative-state transforms or feature transforms configured by the task.
They are not raw simulator ground truth.

## Action and command arrays

| Key | Meaning |
|---|---|
| `actions` | Backward-compatible alias for raw actor output. |
| `policy_action_raw` | Actor output before RSL-RL wrapper clipping. |
| `environment_action` | Action actually passed to `env.step`, after matching the wrapper's configured clipping. |
| `applied_joint_pos_target` | Processed joint-position targets in the action term's target-joint order, in radians. |
| `command_twist` | High-level Go2 command read before the transition. |
| `next_command_twist` | Command read after the transition; it may differ when the command manager resamples. |
| `rewards` | Scalar reward returned by the simulator. |
| `terminated`, `truncated` | Separate environment terminal and time-limit flags. |
| `episode_id`, `timestep` | Episode and within-episode row identifiers. |

The Go2 policy action is the low-level controller output, not the high-level
planner action. For the current velocity task, `command_twist` is the
high-level command. The action pipeline applies the configured action clipping,
joint-position scale/default offset and encoder-bias correction before writing
joint targets. The manifest records the action-term configuration and target
joint ordering. Do not interpret raw policy outputs as joint angles.

## Simulator ground truth

For every field below, two arrays are created:
`ground_truth__FIELD` and `next_ground_truth__FIELD`.

| Field suffix | Shape per transition | Meaning |
|---|---:|---|
| `sim_time` | scalar | Simulator time in seconds. |
| `base_pose_w` | 7 | Root-link position (m) and quaternion (w, x, y, z), world frame. |
| `base_velocity_w` | 6 | Root-link linear velocity (m/s) and angular velocity (rad/s), world frame. |
| `joint_pos` | 12 | Absolute simulator joint positions (rad), entity joint order. |
| `joint_vel` | 12 | Simulator joint velocities (rad/s), entity joint order. |
| `joint_acc` | 12 | Simulator joint accelerations, entity joint order. |
| `joint_pos_target_entity_order` | 12 | Joint position targets, entity joint order. |
| `joint_vel_target_entity_order` | 12 | Joint velocity targets, entity joint order. |
| `joint_effort_target_entity_order` | 12 | Joint effort targets, entity joint order. |
| `foot_site_pose_w` | 4 × 7 | Foot site poses in world frame, FR, FL, RR, RL order. |
| `foot_site_velocity_w` | 4 × 6 | Foot site linear/angular velocities in world frame. |
| `foot_found` | 4 | Raw contact sensor found/count values, in contact-sensor primary order. |
| `foot_force` | 4 × 3 | Raw net contact force vectors from the task's netforce contact sensor. |
| `foot_current_air_time`, `foot_last_air_time` | 4 | Current and previous swing duration (seconds), where exposed. |
| `foot_current_contact_time`, `foot_last_contact_time` | 4 | Current and previous contact duration (seconds), where exposed. |
| `actuator_ctrl` | actuator count | MuJoCo actuator control inputs, actuator order. |

The foot site order and contact sensor primary-name order are both recorded in
the manifest. The current Go2 flat/rough task configures the feet as FR, FL, RR,
RL. The raw contact force array comes from the ContactSensor with
`reduce="netforce"`; it is not the critic observation's signed-log-transformed
`foot_contact_forces` feature.

The task's `foot_height` critic observation is also retained in
`obs__critic`; the ground-truth foot pose is provided separately.

## Episode-level randomization and reset arrays

Where exposed by the pinned mjlab runtime, the NPZ includes:

- `domain__encoder_bias`
- `domain__geom_friction`
- `domain__body_ipos`
- `reset__default_root_state`
- `reset__default_joint_pos`
- `reset__default_joint_vel`

These are episode/run-level values and therefore are not repeated for every
transition. The manifest also records configured event functions, modes and
parameters. Verify the arrays are present in the manifest's
`domain_randomization_arrays_saved` field before assuming a parameter was
captured in a particular runtime.

## Provenance in rollout_manifest.json

The manifest records checkpoint path and SHA-256, simulator Git commit,
installed package versions, seed, task, control/physics timestep, decimation,
joint/actuator/foot ordering, action clipping and transformation configuration,
randomization event config, and the actual ground-truth field list.

## Research-use cautions

1. Split data by complete episode, never by randomly splitting adjacent rows.
2. Keep simulator ground truth out of the model-input feature set unless the
   experiment explicitly studies privileged-state inputs.
3. Keep high-level commands and low-level joint actions distinct.
4. Preserve terminal transitions and do not join across episode boundaries.
5. This script currently records one episode per invocation. A multi-episode
   collector should assign globally unique episode IDs and persist each episode's
   randomization values and reset metadata.
6. The optional MP4 is for visual inspection. It is not a synchronized robot
   camera sensor dataset; the current Go2 flat task does not add an RGB/depth
   camera sensor.
7. Simulator state is simulator ground truth, not physical Go2 ground truth.
   It does not establish sim-to-real validity or counterfactual real-world regret.
