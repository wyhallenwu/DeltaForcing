# Ablation studies — configs, protocol, and paper correspondence

Maps every config in `configs/ablate/` to its exact table row / figure panel
in the paper, states what each variant tests, and records the observed
results. All numbers are VBench dimensions on the full 100-case interactive
benchmark. Loss/symbol context: [`docs/method.md`](method.md).

Config-key dictionary (paper symbol → YAML key):

| Paper symbol | Config key | Default |
|---|---|---|
| `z_0` (threshold) | `delta_z_offset` | `1.0` |
| `γ_z` (sharpness) | `delta_z_gamma` | `1.5` |
| `λ_cont` (fallback) | `lambda_cont` | `0.5` |
| `s_k` auto-balance | `delta_cont_balance` | `auto` (ablated: `fixed` ⇒ `s_k = 1`) |
| persistent gate | `delta_gate_mode` | `zscore` (ablated: `window` = per-sequence sliding window) |

## 1. Protocol (identical for all 8 variants)

- Start from the stage-1 checkpoint (step 700); train 1000 additional steps
  (700 → 1700) — the reduced ablation budget. The reference row is the full
  model under the same budget.
- Exactly **one** knob differs from `configs/longlive_train_long.yaml` per
  variant; data, schedule, seeds, and effective batch are identical.
- Evaluate the final checkpoint on all 100 cases; report VBench Subject
  Consistency / Background Consistency / Motion Smoothness / Dynamic Degree.
- Run everything: `bash scripts/train/launch_ablations.sh [NGPU]`
  (sequential, skip-if-finished, per-variant retry); per-variant evaluation
  commands in [`docs/reproduce.md`](reproduce.md).

Default reference: **Subj 96.63 / Bg 94.82 / Smooth 98.71 / Dyn 92.32**.

## 2. Sensitivity sweep (paper Fig. 6, right table)

| Config file | Row in Fig. 6 | Change | Subj | Bg | Smooth | Dyn | Reading |
|---|---|---|---|---|---|---|---|
| `sensitivity_threshold_z0_0.5.yaml` | `z_0 = 0.5` (early gating) | `delta_z_offset` 1.0→0.5 | 96.74 | 94.90 | 98.82 | **87.95** | Gate opens too often: marginal consistency gain, motion clearly suppressed (−4.4 Dyn) — over-stabilization end. |
| `sensitivity_threshold_z0_2.0.yaml` | `z_0 = 2.0` (rare gating) | `delta_z_offset` 1.0→2.0 | **95.12** | **93.28** | 98.41 | 92.87 | Gate almost never closes → approaches naive DMD: transition drift returns (−1.5 Subj / −1.5 Bg); also indirectly re-proves the gate is necessary. |
| `sensitivity_sharpness_gamma_z_0.75.yaml` | `γ_z = 0.75` (soft gate) | `delta_z_gamma` 1.5→0.75 | 96.21 | 94.12 | 98.69 | 91.96 | Gradual partial gating: mild degradation — robust to softness. |
| `sensitivity_sharpness_gamma_z_3.0.yaml` | `γ_z = 3.0` (near-binary) | `delta_z_gamma` 1.5→3.0 | 96.35 | 94.24 | **98.12** | 91.42 | Hard on/off switching: smoothness dips (gate chatter), otherwise robust. |
| `sensitivity_fallback_lambda_cont_0.25.yaml` | `λ_cont = 0.25` | `lambda_cont` 0.5→0.25 | **95.88** | **93.81** | 98.52 | 92.43 | Weak momentum anchor: DMD suppressed with too little guidance in its place → consistency drops. |
| `sensitivity_fallback_lambda_cont_1.0.yaml` | `λ_cont = 1.0` | `lambda_cont` 0.5→1.0 | 96.63 | 94.58 | 98.80 | **89.61** | Strong anchor: motion damped (−2.7 Dyn) — same over-stabilization direction as `z_0 = 0.5`. |

**Takeaway:** stable across `z_0 ∈ [0.5, 2]`, `γ_z ∈ [0.75, 3]`,
`λ_cont ∈ [0.25, 1]`, with interpretable opposite-direction failures at the
endpoints — consistency degrades when gating is too rare, dynamics degrade
when gating (or the fallback) is too strong. The defaults sit at the joint
optimum of the four metrics.

## 3. Structural ablations (paper Appendix, `tab:ablation_structural`)

| Config file | Table row | Change | Subj | Bg | Smooth | Dyn | Reading |
|---|---|---|---|---|---|---|---|
| `structural_no_scale_balancing.yaml` | w/o scale balancing | `delta_cont_balance` auto→fixed (`s_k = 1`) | 96.42 | 94.35 | 98.74 | **89.27** | Raw `L_cont` is ~an order of magnitude larger than `L_DMD`; without `s_k` the momentum branch over-weights gated steps and dampens motion — exactly the loss-scale analysis prediction. |
| `structural_sliding_window_gate.yaml` | sliding-window gate | `delta_gate_mode` zscore→window | **95.63** | **93.60** | 98.49 | 91.75 | Per-sequence sliding-window statistics spend most of each sequence in warm-up and miss transition spikes → part of the removed drift re-appears. Justifies persistent Welford→EMA statistics. |

## 4. Component ablations (paper Fig. 6, left panels — qualitative)

Expressible with the knobs above (no dedicated configs):

- **w/o continuity loss** (`lambda_cont: 0`): trust region alone keeps
  appearance and local motion consistent, but global scene layout drifts —
  nothing anchors the prediction to the accumulated trajectory.
- **w/o adaptive trust region** (limit `delta_z_offset → ∞`, i.e. naive DMD):
  mode-seeking failure (persistent camera panning) — biased DMD gradients
  amplified without reliability control.

Every config file in `configs/ablate/` carries a self-describing header with
its paper row, knob, default→ablated values, and the observed result.
