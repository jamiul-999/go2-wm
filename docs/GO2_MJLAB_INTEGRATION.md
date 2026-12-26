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

The default Go2 flat task must not be assumed to contain a configured camera. If RGB/depth is part of the study, explicitly add a robot-mounted camera, specify resolution/FOV/pose/frame rate, and verify frame timestamps against simulation timestamps. Start with proprioception-only collection and add vision only after the numeric pipeline is stable. Do not label proprioception-only records as visual or multimodal.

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
