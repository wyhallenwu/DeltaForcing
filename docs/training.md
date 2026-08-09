# Training — detailed

## 1. Two-stage recipe

| Stage | Config | Steps | Trains | Loss | Validation |
|---|---|---|---|---|---|
| 1 — causal init | `configs/longlive_train_init.yaml` | 0 → 700 | full student | plain DMD | none |
| 2 — Delta Forcing | `configs/longlive_train_long.yaml` | 700 → 3700 | LoRA rank 256 | gated objective | every 100 steps |

Stage 2 starts from `logs_stage1/checkpoint_model_000700/model.pt`
(`generator_ckpt` in the stage-2 config).

```bash
bash scripts/train/train_stage1.sh 8
bash scripts/train/train_stage2.sh 8
```

Both wrappers are thin `torchrun` calls: per-rank batch is 1, so the
**effective batch equals the number of GPUs**. Pass a different GPU count as
the first argument; everything else adapts.

## 2. Checkpointing & resume

- Checkpoints are written every `log_iters` steps (stage 2 default: 50) as
  `checkpoint_model_<step>/model.pt`, keeping the most recent
  `max_checkpoints` (default 10) — older ones are **deleted**.
- Training **auto-resumes** from the latest checkpoint in `--logdir`; safe to
  kill and relaunch at any time (progress since the last checkpoint is
  re-run).
- For runs whose intermediate checkpoints you will need later (evolution
  studies, cherry-picking across steps), use
  `configs/longlive_train_long_dense_ckpt.yaml`: `log_iters: 100`,
  `max_checkpoints: 0` (0 = never delete). ~2.7 GB per LoRA checkpoint.
- Gate statistics are not checkpointed; they re-warm within ~10 chunks after
  a resume.

## 3. In-training validation

Every 100 steps stage 2 renders the first benchmark case with the **exact
interactive-inference code path** — same KV re-caching at prompt switches,
same global-sink handling, fixed validation seed with full RNG save/restore —
and logs the video plus gate telemetry (`delta_trust_weight`, `disp_z`,
`cont_scale`) to wandb. Validation behaviour is therefore directly
representative of deployment inference.

## 4. Launchers for real-world clusters

| Script | When | Behaviour |
|---|---|---|
| `scripts/train/launch_resilient.sh <config> <logdir> <target_step> [min_gpus] [min_free_gib]` | shared nodes, co-tenant processes, flaky NCCL | probes CUDA-healthy GPUs sorted by free memory; **waits** (memory gate) instead of crash-looping when fewer than `min_gpus` cards have `min_free_gib` free; retries until the target checkpoint exists; auto-resume absorbs transient NCCL aborts |
| `scripts/train/launch_slurm_example.sbatch` | SLURM | template; select stage via `STAGE=`, GPUs via `NGPU=` |
| `scripts/train/launch_ablations.sh [NGPU]` | ablation sweep | sequential queue over `configs/ablate/*`, skip-if-finished, per-variant retry |

Practical notes from our runs:

- **Co-tenancy**: another process on the same GPU shifts your rank's ceiling;
  the memory gate exists because launching into a doomed configuration wastes
  a full model-load cycle (~10 min) per attempt.
- **Transient NCCL timeouts** (SIGABRT from a stalled collective under
  co-tenant load): not a code bug; the resilient launcher's retry + auto-resume
  handles them. Sub-process-group collectives have their own ~10 min timeout
  independent of `init_process_group(timeout=…)`.
- Set `NCCL_NVLS_ENABLE=0` to reclaim ~1 GB/GPU of NVLS buffers if you are
  within a whisker of the memory ceiling (costs some collective bandwidth).

## 5. Key stage-2 config knobs

| Key (default) | Meaning |
|---|---|
| `streaming_model_variant` (`delta_forcing`) | training scheme; empty also resolves to Delta Forcing |
| `dfake_gen_update_ratio` (5) | critic steps per generator step |
| `delta_desc_timestep` (500) | fixed timestep of the per-chunk teacher probe |
| `delta_z_offset` (1.0) / `delta_z_gamma` (1.5) | gate threshold `z_0` / sharpness `γ_z` |
| `lambda_cont` (0.5) | fallback strength `λ_cont` |
| `delta_cont_balance` (`auto`) | automatic scale balancing `s_k` (`fixed` = ablation) |
| `delta_gate_mode` (`zscore`) | persistent gate (`window` = sliding-window ablation baseline) |
| `delta_stat_momentum` (0.05), `delta_min_obs` (8), `delta_stat_clip_sigmas` (4.0) | persistent statistics: EMA momentum, Welford warm-up length, spike clipping |
| `log_iters` / `max_checkpoints` | checkpoint cadence / retention (0 = keep all) |
| `val_*` keys | in-training validation (benchmark index, rollout length, seed, global sink) |

Full symbol ↔ code mapping: [`docs/method.md`](method.md) §7. Ablation
semantics of each knob: [`docs/ablations.md`](ablations.md).

## 6. Monitoring

- wandb: losses, grad norms, and the gate telemetry
  (`delta_trust_weight` should sit ≈ 0.9 in steady state and dip to
  0.1–0.3 at prompt switches; `cont_scale` converges near 0.13).
- `logs_*/train.out`: per-step timing lines; generator steps are the slow
  ones (~2–4× a critic step).
- Healthy stage-2 throughput on 8 × H200: roughly 100–130 steps/hour
  including validation.
