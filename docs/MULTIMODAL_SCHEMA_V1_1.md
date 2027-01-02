# Multimodal episode schema 1.1

Schema 1.1 extends the episode-oriented HDF5 format without changing required transition arrays. Control-rate arrays (`obs`, `actions`, `rewards`, `next_obs`, `terminated`, `truncated`) retain their alignment. Higher-rate/asynchronous sensors keep their native sample count and carry their own timestamps.

| Stream | Array | Timestamp array | Shape |
|---|---|---|---|
| Model observation | `obs`, `next_obs` | control index / optional `timestamps` | `[T, features]` |
| High-level command | `high_level_commands` | control index | `[T, command_dim]` |
| Low-level action | `low_level_actions` | control index | `[T, actuator_dim]` |
| IMU acceleration | `imu_accel` | `imu_timestamps` | `[N_imu, 3]` |
| IMU angular velocity | `imu_gyro` | `imu_timestamps` | `[N_imu, 3]` |
| RGB camera | `rgb` | `rgb_timestamps` | `[N_rgb, H, W, C]` or encoded frames |
| Depth camera | `depth` | `depth_timestamps` | `[N_depth, H, W]` |
| Depth validity | `depth_valid` | shares `depth_timestamps` | same shape as `depth`, uint8/bool |
| Contact state | `contact_state` | `contact_timestamps` | `[N_contact, ...]` |
| Contact force | `contact_force` | `contact_timestamps` | `[N_contact, 3]` |

`N_imu`, `N_rgb`, `N_depth` and `N_contact` are independent of control transition count `T`. Each stream timestamp array must match its sample count and be strictly increasing. Do not duplicate or interpolate sensor samples merely to force equal array lengths.

## Compatibility and validation

- Schema 1.0 remains readable and writable; legacy RGB/depth may use `frame_timestamps`.
- Schema 1.1 is selected when any typed asynchronous stream is written.
- IMU acceleration/gyro and contact force are three-vectors.
- Missing timestamps, empty streams, sample-count mismatch, non-finite values and non-monotonic timestamps are rejected.
- Sensor calibration, coordinate frame, units, sensor IDs and clock synchronization policy belong in episode `metadata_json`.
- Each modality is stored as its own HDF5 dataset; episode remains the split unit.

## Research rules

1. Keep model observations separate from privileged simulator ground truth.
2. Split by episode, never by sensor frame.
3. Store raw streams separately; derive synchronized control-rate features only in a preprocessing step that records its method.
4. RGB/depth must come from configured simulator sensors, not the rollout MP4.
5. Preserve timestamp clock domain and units. The schema does not itself synchronize clocks.
6. Do not synthesize fake visual data to fill an unavailable camera stream.

## Pinned Go2 collection implementation

The project adapter can add a 64×64 body-mounted camera to the pinned Go2
`base_link` at collection time; by default it samples asynchronously every
five control steps. Depth-only capture is the storage-conscious option. RGB is
optional. Invalid depth pixels are encoded as zero with a binary `depth_valid`
mask. The stock task's existing MuJoCo accelerometer and gyro are captured as
`imu_accel` and `imu_gyro` streams at the control clock. Coordinate frame and
units must be verified before comparing against physical sensors.
