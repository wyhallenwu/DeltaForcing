# Reproducing every table in the paper

All quantitative results use the **100-case interactive benchmark**
(`eval/interactive_benchmark.jsonl`; structure in
[`docs/inference.md`](inference.md) §1). Videos come from the final stage-2
checkpoint — either retrained via [`docs/training.md`](training.md) or the
released checkpoint (`viskoplatform/delta-forcing` on HuggingFace:
`generator.pt` + `lora.pt` map directly onto `generator_ckpt` / `lora_ckpt`).
Default reporting seed is 0; the paper's seed range for robustness checks is
0–5.

## Step 0 — generate the videos (common to all tables)

```bash
python scripts/eval/eval_ckpt_to_gallery.py --name delta_forcing_final \
  --generator_ckpt logs_stage1/checkpoint_model_000700/model.pt \
  --lora_ckpt logs_stage2/checkpoint_model_003700/model.pt

for i in 0 1 2 3 4 5 6; do
  bash scripts/eval/run_interactive_eval.sh \
    configs/eval_shards_delta_forcing_final/shard_$i.yaml $i &
done; wait
# → videos/delta_forcing_final/shard_*/rank0-<case>-0_lora.mp4  (100 videos)
```

Baseline videos (for Tables 1–3): generate from each baseline's official
checkpoint **on the same benchmark prompts** — segment-wise prompt switching
where the baseline supports it, otherwise the concatenated prompt — with the
baseline's default inference settings at matched resolution/duration.

## Table 1 — VBench comparison (`tab:vbench`)

Columns: Subject Consistency · Background Consistency · Motion Smoothness ·
Aesthetic Quality · Imaging Quality · Dynamic Degree.

1. Collect the 100 mp4s per method (Step 0).
2. Run the official [VBench](https://github.com/Vchitect/VBench) toolkit in
   *custom input* mode over each method's videos, evaluating exactly the six
   dimensions above.
3. Report the per-dimension mean × 100. One row per method; #Params from each
   model's official release.

## Table 2 — Long-CLIP & VideoAlign alignment (`tab:alignment`)

1. Split every 60 s video into its six 10 s segments (600 clips per method),
   keeping the segment ↔ prompt pairing from the benchmark.
2. **Long-CLIP** (`LongCLIP-L`, [repo](https://github.com/beichenzbc/Long-CLIP)):
   score each segment against **its own** segment prompt (long-context text
   encoder handles the full prompt); report the mean per segment index
   (columns S1…S6) and the overall mean. Falling per-segment scores expose
   prompt-following decay over the timeline.
3. **VideoAlign** ([repo](https://github.com/KwaiVGI/VideoAlign)): score the
   full 60 s videos; report the VQ (visual quality), MQ (motion quality),
   TA (text alignment) heads and the overall mean. VideoAlign is used purely
   as an offline metric — it plays no role in training.
4. Same procedure for every baseline row.

## Table 3 — User study (`tab:user_study`)

Human preference by average rank:

1. Sample benchmark cases; for each case show raters the compared methods'
   videos **side by side, anonymized and order-shuffled**, with the segment
   prompts visible next to the timeline.
2. Raters rank the methods per case on the studied axes (overall quality,
   cross-segment consistency, prompt following, motion naturalness).
3. Report the mean rank per method per axis (lower = better).

## Fig. 6 (right) — gate-hyperparameter sensitivity

Six one-knob variants around the default (`z_0 ∈ {0.5, 2.0}`,
`γ_z ∈ {0.75, 3.0}`, `λ_cont ∈ {0.25, 1.0}`), identical schedule/budget
(700 → 1700), scored as Table 1 on the four reported dimensions.

```bash
bash scripts/train/launch_ablations.sh 8      # trains all variants sequentially
# then Step-0-style evaluation per variant, e.g.:
python scripts/eval/eval_ckpt_to_gallery.py --name ablate_threshold_z0_0.5 \
  --generator_ckpt logs_stage1/checkpoint_model_000700/model.pt \
  --lora_ckpt logs_ablate/sensitivity_threshold_z0_0.5/checkpoint_model_001700/model.pt
```

Row ↔ config file mapping and the recorded numbers:
[`docs/ablations.md`](ablations.md) §2.

## Appendix — structural ablations (`tab:ablation_structural`)

Same pipeline over the two structural variants
(`structural_no_scale_balancing.yaml`, `structural_sliding_window_gate.yaml`),
trained by the same ablation launcher and scored as Table 1.
Details and readings: [`docs/ablations.md`](ablations.md) §3.
