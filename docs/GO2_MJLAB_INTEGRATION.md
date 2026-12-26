# Go2 simulator integration contract

## Supported starting point

Use the official [Unitree RL mjlab repository](https://github.com/unitreerobotics/unitree_rl_mjlab) as the primary research simulation stack and its documented Go2 flat task as the initial smoke-test task. Use [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) later only if SDK/controller integration is required.

Upstream dependencies and APIs change. Before running:
1. Clone the official repository.
2. Record `git rev-parse HEAD`; do not use a floating `main` branch as the only experiment identifier.
3. Follow that exact checkout's setup instructions and requirements.
4. Confirm the Go2 task identifier from that checkout's task list.
5. Record Python, MuJoCo, mjlab, Warp, CUDA and driver versions.

The upstream task is not assumed to expose a Gymnasium environment or any particular Python method. Do not write a guessed adapter around an imagined API.

## Phase 1 acceptance checklist

- [ ] Environment installs in the chosen runtime without dependency overrides.
- [ ] Official Go2 flat task is listed and instantiated.
- [ ] A known-good locomotion policy checkpoint is available and its provenance/hash recorded.
- [ ] Policy inference produces valid actions with expected dimensions and finite values.
- [ ] Go2 stands, walks, turns and recovers/terminates as expected in short visual runs.
- [ ] Observation and action ordering are inspected from the pinned source/config.
- [ ] A short rollout records state, action, reward, next observation and terminal status.
- [ ] Auto-reset behavior is understood; terminal observations are captured before reset.

Use a conservative number of parallel environments for the first smoke test (for example, 32–128) and scale only after memory/runtime measurements. Do not begin with thousands of environments on a constrained GPU.

## Adapter boundary

Implement a small project-specific adapter after inspecting the pinned upstream task. It should provide:

- `reset(seed) -> observation, info`
- `step(high_level_command) -> transition`
- `close()`
- `metadata() -> dict`

This is the **project adapter contract**, not a claim that mjlab itself implements these methods. The adapter may wrap a vectorized environment and a fixed locomotion policy. It must preserve the terminal observation for each environment before any auto-reset.

The fixed low-level policy receives the observation format expected by its checkpoint. The research planner initially operates on a high-level command such as `[vx, vy, yaw_rate]`. Record both that command and the resulting low-level actuator/joint action. Do not assume command ranges or action units: read them from the pinned task and policy configuration.

## Observation schema

Create a mapping table from the exact upstream observation tensor to named fields. Candidate fields, only where actually exposed:

- 12 actuated joint positions and 12 joint velocities
- base position/orientation and linear/angular velocity
- IMU orientation, angular velocity and acceleration
- foot contact state/forces
- commanded body velocity

Keep three representations distinct:
1. policy/model input observation,
2. simulator ground-truth state used only for evaluation,
3. optional sensor observations (camera/IMU with realistic noise and delay).

Never append ground-truth-only values to model input by accident.

## Camera and modality

The pinned Go2 robot XML has no camera by default. The project adapter can optionally add an Mjlab CameraSensorCfg to robot/base_link; the default collection setting is 64×64 depth, with RGB optional, an 80-degree vertical FOV, and asynchronous sampling every five control steps. Camera frames are stored separately from transition-aligned state arrays with simulation timestamps. Invalid depth values are set to zero and paired with a binary depth_valid mask. This capture path is code-present but still requires a short camera-enabled run on the exact Kaggle/Mjlab runtime before it is called integration-verified.

The collector also stores the pinned task's raw accelerometer and gyro sensor streams plus per-transition joint/base/contact/foot-site state. These are distinct from the 44-D planner observation and from privileged simulator ground truth. Verify the sensor frame, sign, scaling, and timestamp alignment before using them as physical sensor equivalents.

The current JEPA implementation consumes numeric proprioceptive state. Recording depth frames does not automatically make the current JEPA visual or multimodal. A visual encoder/JEPA and image-conditioned planner context remain a separate extension after real depth capture has been verified.

## Phase 2 simulator inspection

Record and, where evidence permits, validate:
- robot body/joint masses, inertias and centre of mass
- joint axes, limits, damping and friction
- actuator type, control mode, effort/velocity limits and scaling
- foot collision geometry and contact parameters
- ground friction and terrain geometry
- simulation timestep, control decimation/frequency, solver and integrator
- sensor update rates, noise, delays and coordinate conventions

Simulation-only inspection is not physical calibration. Calibration requires real Go2 measurements/specifications/logs. If none are available, report the configuration as simulator baseline and list unvalidated physical assumptions.

## Phase 3 collection safety

Use a fixed, verified locomotion controller during data generation. Do not use random actuator-space actions as a substitute for a locomotion policy. Begin with short episodes on flat ground; progressively introduce one randomization family at a time. Record all randomization values per episode. Keep nominal, randomized-ID and explicitly held-out OOD conditions identifiable in the manifest.


## Implemented randomization controls

The pinned adapter uses the Mjlab 1.6.0 domain-randomization API. In addition to the task's friction, encoder-bias and COM events, it can add startup events for physically consistent body mass/inertia scaling (dr.pseudo_inertia) and actuator PD-gain/effort-limit scaling (dr.pd_gains, dr.effort_limits). The collection profiles separate nominal, randomized training, low-friction OOD, COM-shift OOD, mass-scale OOD and actuator-shift OOD conditions. These events are code-configured; the realized model-array values and locomotion stability still need to be checked on the target runtime. See the pinned Mjlab 1.6.0 domain-randomization API: https://mujocolab.github.io/mjlab/v1.6.0/source/randomization.html.


## Planner observation corruption and sensor OOD

The 44-D planner state can be passed through a deterministic corruption stream.
It supports seeded Gaussian noise on base angular velocity, joint position and
joint velocity; a configurable delay (0–100 control steps); and dropout of
those three feature groups. The fixed PPO locomotion policy continues to use
the clean Mjlab actor observation, so these profiles test high-level planner
observation robustness rather than low-level policy sensor-fault tolerance.
The stream stores source-observation timestamps, and the oracle adapter receives
the recorded corruption settings for deterministic prefix replay. Unit tests
cover reproducibility, group boundaries, delay timestamps and invalid inputs;
a real Kaggle replay test is still required.


## Terrain and disturbance robustness

The flat Go2 task can opt into a rough-terrain OOD mode without swapping the
low-level PPO actor contract: the adapter copies the terrain generator from the
pinned Unitree rough config into the flat task config and retains the flat
actor observation group. A separate push profile re-adds the pinned
`push_by_setting_velocity` interval event removed by play mode. Both flags are
recorded in episode metadata and replayed during oracle candidate simulation.
These config adaptations require a short real Mjlab validation; they are not
simulator evidence merely because the code imports or unit tests pass.
