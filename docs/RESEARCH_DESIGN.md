# Research design

## Working title
**When Should a World Model Be Trusted? Decision-Aware Error Recognition for Model-Based Reinforcement Learning**

Platform: Unitree Go2 quadruped in simulation. Physical Go2 evaluation is conditional on access to hardware or suitable real-robot data.

## 1. Problem and central contribution
A world model can have low average prediction error but still mislead a planner by ranking candidate actions incorrectly. Conversely, a large prediction error may not change the selected action. Prediction error and decision risk are therefore not interchangeable.

**Research question:** Before an action is executed, can we estimate whether the world model is likely to mis-rank candidate action sequences enough to cause meaningful planning regret?

The contribution is a decision-aware reliability assessment for action-conditioned world models, not simply a new dynamics architecture.

## 2. Hypotheses
- H1: Conventional prediction uncertainty/error indicators do not identify every case where model errors change the planner's action ranking.
- H2: Pre-decision features such as predicted action costs, ranking margin, ensemble disagreement and predicted constraint proximity improve high-regret detection over uncertainty-only thresholds.
- H3: Risk-estimator calibration and utility degrade under held-out dynamics/terrain shifts; OOD evaluation exposes this.
- H4: Deterministic dynamics, probabilistic ensembles and action-conditioned JEPA-style latent dynamics differ in prediction quality, uncertainty behavior and downstream decision regret.

These are hypotheses to test, not results to assume.

## 3. Operational definitions
Initially use a verified high-level Go2 locomotion interface. A planner proposes command sequences (for example forward velocity, lateral velocity and yaw rate); a fixed, verified low-level locomotion policy converts commands to actuator controls. Record both action levels. This avoids simultaneously learning low-level quadrupedal control.

For initial state s and candidate command sequence a, define finite-horizon simulator cost C(s,a), with lower values better. The model-based planner selects a_model = argmin_a C_model(s,a). Evaluate the same candidate sequences in the simulator from equivalent copies/resets of the same initial condition. The best candidate in this finite evaluated set is a_best = argmin_a C_sim(s,a).

Define finite-set regret:
R(s) = C_sim(s,a_model) - C_sim(s,a_best).

This is regret relative to the evaluated candidate set, not the globally optimal policy. For reward-maximization implementations, use max_a G_sim(s,a) - G_sim(s,a_model). Choose a practically meaningful threshold epsilon on validation data, then define high-regret label y = 1[R > epsilon]. Retain continuous regret as well.

### Anti-leakage rule
The risk estimator may use only information available before executing the selected action: current observations, candidate actions, model-predicted trajectories/costs, predicted ranking margins, predictive variance/disagreement and predicted constraint proximity. Actual simulator outcomes, future residuals, realized regret and post-action observations are labels/audit data only; never estimator inputs.

## 4. Model comparison
All models used for planning must be action-conditioned and compared with common episode splits, modalities, candidate sequences and prediction horizons wherever technically possible.

1. **Deterministic action-conditioned MLP:** predicts next-state delta and reward/cost; simple point-prediction baseline.
2. **Probabilistic action-conditioned ensemble:** Gaussian MLP members trained with episode-level bootstrap. Report within-member predictive variance (aleatoric proxy) and between-member disagreement (epistemic proxy) separately. Neither is automatically calibrated decision risk.
3. **Action-conditioned JEPA-style model:** encodes observations and predicts future latent state conditioned on the action/command. Evaluate latent prediction plus downstream physical/decision metrics. Latent loss is not directly comparable to state RMSE.
4. **Optional JEPA ensemble:** only after the single JEPA model is stable. A single JEPA predictor is not inherently probabilistic.

Dreamer/RSSM, transformers, diffusion and object-centric models are deferred unless results reveal a specific limitation they address. Report parameter count, training/inference cost and MPC rollout cost. If matched comparisons are impossible, state the limitation.

## 5. Decision-aware risk estimator
Build a decision dataset:
1. Sample initial states and meaningful candidate action sequences.
2. Score candidates with the learned model and record predicted costs and model-selected action.
3. Evaluate the same candidates in the simulator from equivalent initial conditions; control seeds/disturbances or use paired repeated rollouts if stochasticity matters.
4. Compute finite-set regret and high-regret labels.
5. Train on pre-decision features only; store outcomes as targets and audit fields.

Compare at least:
- uncertainty-only threshold baseline;
- decision-feature baseline, such as predicted cost/action-ranking margin;
- combined decision-aware estimator.

Predict P(R > epsilon | pre-decision features) and/or continuous regret. Tune thresholds on validation data only. Candidate-set generation and coverage must be documented.

## 6. Planner intervention
Test utility, not just prediction. Compare standard MPC, uncertainty-triggered fallback and decision-risk-triggered fallback. The current offline implementation uses the same uncertainty-penalized candidate fallback for both triggers; only their pre-decision trigger scores and validation-selected thresholds differ. Report that shared fallback and both intervention rates explicitly. Measure regret/failure reduction against task performance, intervention rate and conservatism.

Simulator replay labels are finite-candidate simulator references, not global optimality. The current adapter reconstructs state from a seed and high-level command prefix and gates labels on planner-observation mismatch. It does not snapshot every MuJoCo integration buffer, controller recurrent state, sensor queue, or random-number-generator state. Until a pinned-runtime replay audit demonstrates complete reproducibility, reports must not call these labels exact simulator ground truth.

## 7. Evaluation
**Prediction:** state-delta and reward/cost MAE/RMSE; multi-step rollout error by horizon; predictive interval coverage and sharpness; latent metrics plus downstream physical metrics for JEPA.

**Decision:** candidate action-ranking agreement; top-action disagreement; regret distribution/high-regret rate; task cost/return; falls and constraint violations; control smoothness.

**Risk estimation:** AUROC/AUPRC; Brier score/log loss; reliability diagrams/calibration error; false-negative rate at operational threshold; selective risk/risk-coverage; intervention utility. AUROC alone is insufficient.

Split by complete episodes and, where relevant, initial-state families, terrain and domain parameters. Keep train, validation, test-ID and predefined test-OOD separate. Never split adjacent timesteps randomly or tune on test/OOD results.

## 8. Sim-to-real claim boundaries
Keep three claims distinct:
1. Simulation robustness across held-out simulated conditions.
2. Real-data prediction transfer on recorded physical trajectories for actions actually observed.
3. Physical closed-loop planning/intervention utility.

Simulation supports only the first. Recorded real trajectories do not provide counterfactual outcomes for unexecuted actions, so they cannot alone establish real-world regret or closed-loop safety. Those claims require controlled physical interventions or another defensible counterfactual design. Do not claim physical deployment without it.

## 9. Scope and compute
Minimum sequence: Go2 simulator/controller → numeric proprioceptive dataset → EDA/splits → deterministic MLP → probabilistic ensemble → decision-regret labels → risk estimator → MPC intervention. Add camera/RGB and JEPA after the numeric/action-conditioned pipeline is reliable. This is sequencing for risk control, not a claim that vision is unimportant.

Start with short pilots; profile throughput, storage and training before scaling. Kaggle GPU/CUDA compatibility varies. Keep data/EDA CPU-compatible. 500–1,000 episodes is only an initial planning range, not a claim of statistical sufficiency.

## 10. What would support the central claim?
The claim requires: strictly pre-decision estimator inputs; improved high-regret detection over uncertainty-only baselines on held-out episodes; meaningful calibration or continuous regret accuracy; improved downstream outcomes from risk-triggered intervention at a reported task-performance cost; and robustness under relevant OOD tests. If these fail, report and analyze the failure rather than presenting ordinary prediction accuracy as decision-aware reliability.
