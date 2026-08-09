# Inference & evaluation — detailed

## 1. The interactive benchmark

`eval/interactive_benchmark.jsonl` — 100 cases; each line is one case with six
sequential 10-second prompts describing **consecutive events in the same
continuous scene** (no cuts): persistent entities are re-described in every
prompt, actions evolve incrementally. A 60 s / 240-frame rollout switches
prompts at frames 40 / 80 / 120 / 160 / 200. `eval/shards/` pre-splits the
100 cases into 7 shards for parallel single-GPU evaluation.

## 2. Running inference

Direct, one config on one GPU:

```bash
bash scripts/eval/run_interactive_eval.sh <config.yaml> [GPU]
# = CUDA_VISIBLE_DEVICES=$GPU python interactive_inference.py --config_path <config.yaml>
```

Inference behaviour is fully config-driven; the important keys:

| Key | Meaning |
|---|---|
| `generator_ckpt` / `lora_ckpt` | stage-1 base weights + stage-2 LoRA |
| `data_path` | benchmark (or shard) jsonl |
| `output_folder` | where the mp4s land |
| `num_output_frames` (240) | rollout length |
| `switch_frame_indices` (40,80,…,200) | prompt-switch frames |
| `seed` (N) | runs seeds `0 … N−1` per case |
| `seed_list` ("5,7") | runs exactly these seeds (overrides `seed`); useful to extend coverage without recomputing existing seeds |
| `global_sink` (true) | attention-sink handling across switches — must match training-time validation |

Output naming: `rank0-<case_idx>-<seed>_lora.mp4`.

## 3. Batch evaluation of a checkpoint

```bash
python scripts/eval/eval_ckpt_to_gallery.py --name my_experiment \
  --generator_ckpt logs_stage1/checkpoint_model_000700/model.pt \
  --lora_ckpt logs_stage2/checkpoint_model_003700/model.pt
```

generates `configs/eval_shards_my_experiment/shard_{0..6}.yaml` (7-way split
of the benchmark, one GPU each) plus a SLURM launcher; run the shards on any
free GPUs. Results accumulate under `videos/my_experiment/shard_*/` with a
`shard_mapping.json` that maps shard-local indices back to global case ids.

Timing: one 60 s video ≈ 3–4 min on one H200; a full 100-case evaluation
≈ 1 GPU-day, or ~1.5 h when the 7 shards run in parallel.

## 4. Evaluating many checkpoints (evolution / cherry-picking)

Loop the same generator over multiple `--lora_ckpt` checkpoints with distinct
`--name`s (e.g. `myexp_step2000`, `myexp_step2100`, …). Combined with the
dense-checkpoint training config this yields a per-100-steps evolution series;
each point is an independent 7-shard evaluation, so spare-GPU capacity can
follow training in near-real time.

## 5. Metrics

The repo produces the videos; quantitative scoring uses the official external
toolkits — [VBench](https://github.com/Vchitect/VBench) for the six
consistency/quality/motion dimensions,
[Long-CLIP](https://github.com/beichenzbc/Long-CLIP) for per-segment text
alignment, [VideoAlign](https://github.com/KwaiVGI/VideoAlign) for holistic
preference. Exact per-table procedures: [`docs/reproduce.md`](reproduce.md).
