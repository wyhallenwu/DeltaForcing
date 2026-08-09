# Method — Delta Forcing in detail

This document expands the README's method summary into the full picture:
the training objective, the per-chunk descriptor stream, the persistent
z-score gate, scale balancing, and where each piece lives in the code.

## 1. Setting

The student `G_θ` is a causal streaming video generator (Wan2.1-T2V-1.3B with
local attention, attention sinks, and KV re-caching at prompt switches) that
produces a 60 s video as a sequence of 3-latent-frame chunks, conditioned on a
schedule of prompts `{P_1 … P_6}` switching every 10 s. The teacher is the
bidirectional Wan2.1-T2V-14B, used **only** to provide scores (it never
generates and receives no gradients).

Plain DMD distillation in this streaming setting fails in two directions:

- **Drift** — reverse-KL is mode-seeking; at and after prompt switches the
  teacher's guidance is momentarily unreliable (its conditional changed while
  the rollout context did not), and uniformly-weighted DMD gradients amplify
  biased directions (identity/layout drift, runaway camera motion).
- **Freezing** — hard continuity constraints (or history-conditioned teachers)
  suppress the very dynamics the generator should keep.

Delta Forcing arbitrates between the two with a trust gate driven by the
**teacher's own** behaviour.

## 2. Objective

For each generator-update chunk `k`:

```
L  =  w_k · L_DMD  +  λ_cont · (1 − w_k) · s_k · L_cont
```

- `L_DMD` — standard distribution-matching loss (teacher score − critic score).
- `L_cont` — motion-continuity ("momentum") term: penalizes deviation of the
  student's current chunk from the motion extrapolated from its own recent
  trajectory. It anchors the prediction to the accumulated rollout when
  teacher guidance is untrusted.
- `w_k ∈ (0,1)` — the trust gate (next section).
- `s_k` — automatic scale balance (Section 5).
- `λ_cont` — user-facing fallback strength (default 0.5).

## 3. Teacher self-consistency signal

The gate must know *when the teacher is unreliable* — without comparing
teacher to student (which would conflate student error with teacher
unreliability). Delta Forcing therefore measures the teacher's
**self-consistency across chunks**:

1. On **every** chunk (not only generator-update chunks) run a dedicated
   no-CFG teacher probe at a fixed pre-shift timestep
   (`delta_desc_timestep: 500`) on the rolled-out latents.
2. Decode the tail of the chunk (last 6 latent frames, stride 2) through the
   VAE and embed with DINOv2; take the CLS token and **L2-normalize** it.
   This is the chunk descriptor `f_k = Φ(chunk_k)`; normalization is essential
   because raw DINO norms drift per checkpoint and would poison both the
   displacement scale and `L_cont`.
3. The displacement between adjacent chunks is `d^R_k = ‖f_k − f_{k−1}‖`.

In steady state `d^R` is small and stable; at a prompt switch the teacher's
descriptor jumps — a spike in `d^R_k` marks exactly the chunks where DMD
guidance should be attenuated.

**Cadence matters.** Descriptors are computed on every chunk even though
generator updates happen every `dfake_gen_update_ratio = 5` steps. If
descriptors existed only on generator-update chunks, displacements would be
measured over 5-chunk spans: transition spikes get diluted, each ~13-chunk
sequence yields only 2–3 observations, and the switch chunk rarely coincides
with an observation — the gate then degenerates to `w ≈ 1` almost everywhere.
The per-chunk stream restores the intended per-chunk cadence at the cost of
one extra no-CFG teacher forward per chunk.

## 4. Persistent z-score gate

Raw thresholds on `d^R` are brittle (the scale depends on content and drifts
over training), so the gate standardizes displacements against **persistent
running statistics**:

```
z_k = (d^R_k − μ) / σ̂
w_k = σ( −γ_z (z_k − z_0) )
```

- Statistics `μ, σ̂` warm up exactly (Welford) for the first `delta_min_obs`
  observations, then switch to an EMA with momentum `delta_stat_momentum`
  (0.05). Updates clip `d^R` at `μ + 4σ̂` so switch spikes do not contaminate
  the steady-state statistics.
- Statistics persist **across sequences** (they are model state, not
  per-sequence buffers). A per-sequence sliding window instead spends most of
  every sequence in warm-up and misses early transitions — this is precisely
  the `structural_sliding_window_gate` ablation, which re-admits part of the
  drift (see `docs/ablations.md`).
- Gate statistics are *not* checkpointed; they re-warm within ~10 chunks
  after a restart.

Behaviour with the default `z_0 = 1.0`, `γ_z = 1.5`: steady state sits around
`w ≈ 0.9`; at prompt switches `z` spikes to ≥ 1.5 and the gate drops to
`w ≈ 0.1–0.3`, handing the loss over to the continuity term for the duration
of the transition.

## 5. Automatic scale balancing

Raw `L_cont` is roughly an order of magnitude larger than `L_DMD` (~7.6× in
our measurements). Without compensation, gated steps over-weight the momentum
branch and dampen motion (`structural_no_scale_balancing` ablation: dynamic
degree 92.32 → 89.27). The balance factor

```
s_k = ema(L_DMD) / ema(L_cont)
```

keeps the two branches on a common scale, so `λ_cont` becomes an
interpretable *relative* momentum strength. `delta_cont_scale_init: 0.13`
seeds the ratio near its converged value.

## 6. Training schedule

| Stage | Steps | What trains | Loss |
|---|---|---|---|
| 1 — causal init | 0 → 700 | full student | plain DMD (`dmd`) |
| 2 — Delta Forcing | 700 → 3700 | LoRA (rank 256) on the student | gated objective above |

Critic updates run every step; generator updates every
`dfake_gen_update_ratio = 5` steps. The descriptor stream and gate-statistic
updates run in both the generator and critic passes so the statistics see
every chunk. In-training validation (every 100 steps) replays the exact
interactive-inference path — including KV re-caching and global-sink handling
at prompt switches — so validation videos are directly comparable to
deployment behaviour.

## 7. Symbol ↔ config ↔ code map

| Symbol / concept | Config key (default) | Code |
|---|---|---|
| probe timestep | `delta_desc_timestep` (500) | `_teacher_descriptor()` — `model/streaming_training_delta_forcing.py` |
| descriptor Φ | `dino_*` keys | `_extract_dino_feature()` — `model/streaming_training_delta_dino.py` |
| per-chunk stream | — | `_update_delta_stream()` (called in generator & critic passes) |
| `z_0` threshold | `delta_z_offset` (1.0) | `_gate_from_displacement()` — `model/streaming_training_delta_gate.py` |
| `γ_z` sharpness | `delta_z_gamma` (1.5) | idem |
| statistics EMA | `delta_stat_momentum` (0.05), `delta_min_obs` (8), `delta_stat_clip_sigmas` (4.0) | idem |
| gate mode | `delta_gate_mode` (`zscore`; `window` = ablation baseline) | idem |
| `λ_cont` | `lambda_cont` (0.5) | `compute_generator_loss()` |
| `s_k` balance | `delta_cont_balance` (`auto`), `delta_cont_scale_init` (0.13) | `_cont_scale()` / `_update_loss_emas()` |
| variant selection | `streaming_model_variant` (`delta_forcing`, the default) | `trainer/distillation.py` dispatch |

Logged wandb keys: `delta_trust_weight` (w_k), `disp_z` (z_k), `cont_scale`
(s_k), plus the displacement statistics — the gate's full behaviour is
inspectable on every run.
