# Delta Forcing

**Trust-gated distribution matching for stable interactive long-video generation.**

<p>
  <a href="#-method">Method</a> ·
  <a href="#-installation">Installation</a> ·
  <a href="#-training">Training</a> ·
  <a href="#-inference--evaluation">Inference</a> ·
  <a href="#-reproducing-the-paper">Reproducing the paper</a> ·
  <a href="#-citation">Citation</a> ·
  <a href="#-acknowledgements">Acknowledgements</a>
</p>

---

## 🧠 Method

Delta Forcing trains a causal streaming video generator (chunk-wise
autoregressive rollout in the LongLive style) with DMD distillation, and
modulates the loss with a **teacher self-consistency trust gate**:

```
L   =  w_k · L_DMD  +  λ_cont · (1 − w_k) · s_k · L_cont

w_k =  σ( −γ_z (z_k − z_0) ),        z_k = (d^R_k − μ) / σ̂
```

| Piece | What it is |
|---|---|
| `d^R_k` | teacher displacement between adjacent chunks — DINOv2 CLS descriptors (L2-normalized) from a dedicated no-CFG teacher probe run on **every** chunk |
| `μ, σ̂` | persistent running statistics of `d^R` (Welford warm-up → EMA) |
| `w_k` | sigmoid trust gate: open in steady state, closes at prompt switches |
| `L_cont` | motion-continuity (momentum) term that takes over when the gate closes |
| `s_k` | automatic scale balance `ema(L_DMD)/ema(L_cont)` between the two loss scales |

**Why:** streaming generation faces a stability↔reactivity tension — naive DMD
drifts at prompt switches (mode-seeking on unreliable teacher guidance), while
hard continuity constraints freeze motion. The gate resolves it: consistency in
steady state, controlled transitions at switches.

📖 Detailed docs: [`method`](docs/method.md) · [`installation`](docs/installation.md) ·
[`training`](docs/training.md) · [`inference`](docs/inference.md) ·
[`reproduce`](docs/reproduce.md) · [`ablations`](docs/ablations.md)

## 📁 Repository layout

```
model/
├─ streaming_training_delta_dino.py     descriptor Φ (DINOv2 CLS) + gating base
├─ streaming_training_delta_gate.py     persistent z-score gate (Welford → EMA)
├─ streaming_training_delta_forcing.py  per-chunk descriptor stream ← THE METHOD
└─ dmd*.py                              DMD / prompt-switch DMD backbones
trainer/distillation.py                 training loop, in-training validation
pipeline/                               causal inference (interactive / streaming)
configs/
├─ longlive_train_init.yaml             stage 1 — causal initialization
├─ longlive_train_long.yaml             stage 2 — Delta Forcing (default)
├─ longlive_train_long_dense_ckpt.yaml  stage 2 with permanent 100-step ckpts
└─ ablate/*.yaml                        ablations, named after their paper rows
eval/interactive_benchmark.jsonl        100-case interactive benchmark
scripts/
├─ train/                               stage wrappers · resilient launcher · ablation queue · SLURM template
└─ eval/                                benchmark inference · per-checkpoint eval pipeline
docs/                                   detailed docs (method · installation · training · inference · reproduce · ablations)
```

## 🔧 Installation

```bash
conda create -n forcing python=3.10 -y
conda activate forcing
pip install torch torchvision          # CUDA build matching your driver
pip install omegaconf einops peft transformers diffusers imageio imageio-ffmpeg \
            wandb flash-attn fastapi uvicorn scikit-learn matplotlib
```

Models (place under `wan_models/`):

| Role | Model |
|---|---|
| Teacher (score only) | `Wan2.1-T2V-14B` |
| Student / generator init | `Wan2.1-T2V-1.3B` |

## 🚀 Training

Two stages; multi-GPU via torchrun (per-rank batch 1 ⇒ effective batch = #GPUs).
Training **auto-resumes** from the latest checkpoint in the logdir.

```bash
# stage 1 — causal init (700 steps, plain DMD)
bash scripts/train/train_stage1.sh 8

# stage 2 — Delta Forcing (700 → 3700, LoRA, validation every 100 steps)
bash scripts/train/train_stage2.sh 8

# stage 2 with dense permanent checkpoints (every 100 steps, no rotation):
bash scripts/train/train_stage2.sh 8 configs/longlive_train_long_dense_ckpt.yaml
```

| Situation | Use |
|---|---|
| Shared / flaky nodes | `scripts/train/launch_resilient.sh` — retry loop + per-GPU free-memory gate |
| SLURM cluster | `scripts/train/launch_slurm_example.sbatch` |
| All 8 ablations | `scripts/train/launch_ablations.sh` — sequential, skip-if-finished |

## 🎬 Inference & evaluation

```bash
# benchmark inference for one config on one GPU
bash scripts/eval/run_interactive_eval.sh configs/eval_shards_<name>/shard_0.yaml 0

# checkpoint → sharded eval configs (7-way parallel evaluation)
python scripts/eval/eval_ckpt_to_gallery.py --name my_experiment \
  --generator_ckpt logs_stage1/checkpoint_model_000700/model.pt \
  --lora_ckpt logs_stage2/checkpoint_model_003700/model.pt
# → run each configs/eval_shards_my_experiment/shard_<i>.yaml on a spare GPU;
#   videos accumulate under videos/my_experiment/
```

Details: [`docs/inference.md`](docs/inference.md).

## 📊 Reproducing the paper

All quantitative results are computed on the **100-case interactive benchmark**
(`eval/interactive_benchmark.jsonl`): 6 consecutive 10-second prompts per case,
60 s per video, prompt switches at frames 40/80/120/160/200. Unless noted
otherwise, generate videos with the final stage-2 checkpoint (or the released
checkpoint `viskoplatform/delta-forcing` on HuggingFace) and seed 0; the seed
sensitivity range used in the paper is 0–5.

**Step 0 — generate the videos (common to every table):**

```bash
python scripts/eval/eval_ckpt_to_gallery.py --name delta_forcing_final \
  --generator_ckpt logs_stage1/checkpoint_model_000700/model.pt \
  --lora_ckpt logs_stage2/checkpoint_model_003700/model.pt
# → 7 shard configs; run each (any spare GPU):
bash scripts/eval/run_interactive_eval.sh configs/eval_shards_delta_forcing_final/shard_<i>.yaml <gpu>
# → videos/delta_forcing_final/shard_*/rank0-<case>-<seed>_lora.mp4  (100 videos)
```

### Table 1 — VBench comparison (`tab:vbench`)

Six VBench dimensions (Subject Consistency, Background Consistency, Motion
Smoothness, Aesthetic Quality, Imaging Quality, Dynamic Degree) over the 100
benchmark videos.

1. Generate videos as in Step 0.
2. Run the official [VBench](https://github.com/Vchitect/VBench) toolkit in
   *custom input* mode on `videos/delta_forcing_final/**/*.mp4` for the six
   dimensions above; report the per-dimension mean × 100.
3. Baseline rows: generate videos for each open-source baseline (SkyReels-V2,
   MAGI-1, CausVid, Self-Forcing, LongLive, …) from their official checkpoints
   **on the same benchmark prompts** (segment-wise conditioning where the
   baseline supports prompt switching; single concatenated prompt otherwise),
   then score identically.

### Table 2 — Long-CLIP & VideoAlign alignment (`tab:alignment`)

Per-segment text-video alignment plus holistic preference scores.

1. Split each 60 s video into its six 10 s segments (600 segment clips).
2. **Long-CLIP columns:** score each segment against its own prompt with
   [Long-CLIP](https://github.com/beichenzbc/Long-CLIP) (`LongCLIP-L`); report
   the mean per segment index (6 columns) and the overall mean.
3. **VideoAlign columns:** score the full 60 s videos with
   [VideoAlign](https://github.com/KwaiVGI/VideoAlign) (VQ / MQ / TA heads and
   overall); report means. VideoAlign is used **only** as an offline metric —
   it plays no role in training.
4. Baselines: same procedure on each baseline's videos from Table 1.

### Table 3 — User study (`tab:user_study`)

Human preference by average rank. Protocol: for each sampled benchmark case,
raters see the anonymized, shuffled videos of all compared methods side by side
and rank them on the studied axes (overall quality, cross-segment consistency,
prompt following, motion naturalness); the table reports mean rank per method.

### Fig. 6 (right) — gate-hyperparameter sensitivity

Six one-knob variants of the default configuration
(`z_0 ∈ {0.5, 2.0}`, `γ_z ∈ {0.75, 3.0}`, `λ_cont ∈ {0.25, 1.0}`), each
trained 700 → 1700 under an identical schedule, then scored as in Table 1
(Subject/Background Consistency, Motion Smoothness, Dynamic Degree).

```bash
bash scripts/train/launch_ablations.sh 8   # trains all sensitivity + structural variants
```

Full details: [`docs/reproduce.md`](docs/reproduce.md) · [`docs/ablations.md`](docs/ablations.md) §2.

### Appendix table — structural ablations (`tab:ablation_structural`)

Two structural variants trained by the same command:
`structural_no_scale_balancing.yaml` (fixed `s_k = 1`) and
`structural_sliding_window_gate.yaml` (per-sequence sliding-window gate).
Scored as in Table 1. Details: [`docs/ablations.md`](docs/ablations.md) §3.

## ✏️ Prompting tips

- Keep the subject's identity/appearance description **identical across
  prompts**; append only the incremental change.
- **Anchor the subject to the frame center** in every prompt.
- Try a few seeds (0–5 is usually enough).

## 📖 Citation

If you find this work useful, please cite:

```bibtex
@article{wu2026delta,
  title={Delta Forcing: Trust Region Steering for Interactive Autoregressive Video Generation},
  author={Wu, Yuheng and Gao, Xiangbo and Chen, Tianhao and Chen, Xinghao and Yin, Qing and Tu, Zhengzhong and Lee, Dongman},
  journal={arXiv preprint arXiv:2605.14382},
  year={2026}
}
```

## 🙏 Acknowledgements

This codebase builds on prior open-source work:

- [LongLive](https://github.com/NVlabs/LongLive) — streaming long-video tuning framework
- [Wan2.1](https://github.com/Wan-Video/Wan2.1) — base video diffusion models
- [MemFlow](https://github.com/KlingAIResearch/MemFlow/tree/main) — memory/flow design references
- [VBench](https://github.com/Vchitect/VBench) · [Long-CLIP](https://github.com/beichenzbc/Long-CLIP) · [VideoAlign](https://github.com/KwaiVGI/VideoAlign) — evaluation metrics
