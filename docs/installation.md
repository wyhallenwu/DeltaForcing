# Installation — detailed

## 1. Environment

```bash
conda create -n forcing python=3.10 -y
conda activate forcing

# PyTorch: pick the CUDA build matching your driver (H100/H200: CUDA 12.x)
pip install torch torchvision

pip install omegaconf einops peft transformers diffusers imageio imageio-ffmpeg \
            wandb flash-attn scikit-learn matplotlib
```

Notes:

- `flash-attn` builds against your local CUDA toolkit; on clusters prefer a
  prebuilt wheel matching your torch/CUDA versions.
- `peft` + `transformers` version pairs occasionally disagree on internal
  modules under distributed launch; `utils/lora_utils.py` ships a shim that
  no-ops the missing tensor-parallel hook when `transformers` lacks it —
  nothing to configure, but keep it if you upgrade either package.
- DINOv2 weights are pulled automatically through `transformers`
  (`AutoModel`) on first use.

## 2. Models

Place (or symlink) under `wan_models/`:

| Role | Model | Used for |
|---|---|---|
| Teacher | `Wan2.1-T2V-14B` | score evaluation only (no generation, no gradients) |
| Student init | `Wan2.1-T2V-1.3B` | causal generator (stage 1 trains it; stage 2 adds LoRA) |

Both are the official releases from the
[Wan2.1](https://github.com/Wan-Video/Wan2.1) project. Symlinks are fine:

```bash
ln -s /path/to/Wan2.1-T2V-14B  wan_models/Wan2.1-T2V-14B
ln -s /path/to/Wan2.1-T2V-1.3B wan_models/Wan2.1-T2V-1.3B
```

## 3. Data / prompts

Training prompts and the benchmark ship with the repo (`eval/`,
`example/`). No external dataset download is required for the standard
two-stage recipe.

## 4. wandb

Runs log to the project configured by `wandb_entity` / `wandb_project` in the
YAML configs. `wandb login` once, or set `WANDB_API_KEY`. Every config carries
an explicit `wandb_run_name` so runs are identifiable; the trainer appends a
job suffix.

## 5. Hardware envelope

- Reference setup: 8 × H200 (140 GB). Stage-2 peak memory is ~95–115 GB per
  rank depending on world size (fewer ranks ⇒ larger FSDP shards per rank).
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (set by the launch
  scripts) avoids fragmentation-induced OOM near the ceiling.
- Validation-during-training runs the full interactive rollout and fits within
  the same budget (no_grad).

## 6. Optional environment variables

| Variable | Effect |
|---|---|
| `CUSTOM_FONT_PATH` | font used for annotation overlays in inference visualizations (falls back to matplotlib default) |
| `WANDB_MODE=offline` | run without a wandb server |
