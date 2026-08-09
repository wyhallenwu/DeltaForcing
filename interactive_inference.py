# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# To view a copy of this license, visit http://www.apache.org/licenses/LICENSE-2.0
#
# No warranties are given. The work is provided "AS IS", without warranty of any kind, express or implied.
#
# SPDX-License-Identifier: Apache-2.0
import argparse
import json
import os
from typing import List
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from tqdm import tqdm
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.data.distributed import DistributedSampler
from torchvision.io import write_video
from torchvision import transforms  # noqa: F401
from einops import rearrange
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import font_manager
from sklearn.manifold import TSNE
from transformers import AutoImageProcessor, AutoModel

from utils.misc import set_seed
from utils.distributed import barrier  
from utils.memory import gpu, get_cuda_free_memory_gb, DynamicSwapInstaller

from pipeline.interactive_causal_inference import (
    InteractiveCausalInferencePipeline,
)
from utils.dataset import MultiTextDataset

CUSTOM_FONT_PATH = os.environ.get("CUSTOM_FONT_PATH", "")
FIXED_FIGURE_SIZE = (8.4, 6.6)


def _configure_matplotlib_font():
    if not os.path.isfile(CUSTOM_FONT_PATH):
        print(f"Warning: custom font not found at {CUSTOM_FONT_PATH}, using matplotlib default font.")
        return

    font_manager.fontManager.addfont(CUSTOM_FONT_PATH)
    font_name = font_manager.FontProperties(fname=CUSTOM_FONT_PATH).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rcParams["font.serif"] = [font_name]
    plt.rcParams["axes.unicode_minus"] = False


_configure_matplotlib_font()

_DINOV2_CACHE = {"model_name": None, "processor": None, "model": None, "device": None}


def _extract_prompt_segments(prompts_list) -> List[str]:
    segments: List[str] = []
    for segment in prompts_list:
        if isinstance(segment, (list, tuple)):
            segments.append(str(segment[0]))
        else:
            segments.append(str(segment))
    return segments


def _compute_pca_projection(frame_features: torch.Tensor) -> torch.Tensor:
    centered = frame_features - frame_features.mean(dim=0, keepdim=True)
    rank = min(2, centered.shape[0], centered.shape[1])
    if rank == 0:
        return torch.zeros(centered.shape[0], 2, dtype=torch.float32)
    if rank == 1:
        basis = torch.nn.functional.normalize(centered[:, :1], dim=0, eps=1e-6)
        projection = centered @ basis
        zeros = torch.zeros_like(projection)
        return torch.cat([projection, zeros], dim=1)

    _, _, v = torch.pca_lowrank(centered, q=rank)
    projection = centered @ v[:, :rank]
    if projection.shape[1] == 1:
        projection = torch.cat([projection, torch.zeros_like(projection)], dim=1)
    return projection[:, :2]


def _compute_tsne_projection(frame_features: torch.Tensor) -> torch.Tensor:
    features = frame_features.detach().to(dtype=torch.float32, device="cpu")
    num_frames = features.shape[0]
    if num_frames == 0:
        return torch.zeros(0, 2, dtype=torch.float32)
    if num_frames == 1:
        return torch.zeros(1, 2, dtype=torch.float32)
    if num_frames == 2:
        return torch.tensor([[0.0, 0.0], [1.0, 0.0]], dtype=torch.float32)

    # Keep perplexity valid for short sequences while remaining stable for longer ones.
    perplexity = max(2, min(30, (num_frames - 1) // 3))
    tsne = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=42,
    )
    projection = tsne.fit_transform(features.numpy())
    return torch.from_numpy(projection).to(dtype=torch.float32)


def _get_dinov2_components(model_name: str, device: torch.device):
    cached_name = _DINOV2_CACHE["model_name"]
    cached_device = _DINOV2_CACHE["device"]
    if (
        cached_name == model_name
        and _DINOV2_CACHE["processor"] is not None
        and _DINOV2_CACHE["model"] is not None
        and cached_device == str(device)
    ):
        return _DINOV2_CACHE["processor"], _DINOV2_CACHE["model"]

    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.eval()
    model.to(device=device)

    _DINOV2_CACHE["model_name"] = model_name
    _DINOV2_CACHE["processor"] = processor
    _DINOV2_CACHE["model"] = model
    _DINOV2_CACHE["device"] = str(device)
    return processor, model


def _extract_dinov2_frame_features(
    video_frames: torch.Tensor,
    *,
    model_name: str,
    device: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    processor, model = _get_dinov2_components(model_name, device)
    video_frames = video_frames.detach().to(device="cpu", dtype=torch.uint8)
    features = []

    with torch.no_grad():
        for start in range(0, video_frames.shape[0], batch_size):
            batch = video_frames[start:start + batch_size].numpy()
            images = [frame for frame in batch]
            inputs = processor(images=images, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}
            outputs = model(**inputs)
            batch_features = outputs.last_hidden_state[:, 0].detach().to(device="cpu", dtype=torch.float32)
            features.append(batch_features)

    return torch.cat(features, dim=0) if features else torch.zeros(0, 0, dtype=torch.float32)


def _analyze_dinov2_feature_drift(
    frame_features: torch.Tensor,
    switch_frame_indices: List[int],
) -> dict:
    frame_features = frame_features.detach().to(device="cpu", dtype=torch.float32)
    num_frames = frame_features.shape[0]
    normalized = torch.nn.functional.normalize(frame_features, dim=-1, eps=1e-6)

    if num_frames > 1:
        prev_cosine = (normalized[1:] * normalized[:-1]).sum(dim=-1)
    else:
        prev_cosine = torch.zeros(0, dtype=torch.float32)

    boundaries = [0] + [int(x) for x in switch_frame_indices if 0 <= int(x) < num_frames] + [num_frames]
    chunk_cosine_to_first = []
    for chunk_idx in range(len(boundaries) - 1):
        start = boundaries[chunk_idx]
        end = boundaries[chunk_idx + 1]
        if end <= start:
            continue
        chunk = normalized[start:end]
        first = chunk[:1]
        cosine_to_first = (chunk * first).sum(dim=-1)
        chunk_cosine_to_first.append(
            {
                "chunk_index": chunk_idx,
                "start_frame": int(start),
                "end_frame": int(end),
                "cosine_to_first": cosine_to_first,
            }
        )

    return {
        "frame_features": frame_features,
        "prev_cosine": prev_cosine,
        "chunk_cosine_to_first": chunk_cosine_to_first,
        "switch_frame_indices": [int(x) for x in switch_frame_indices],
    }


def _save_dinov2_feature_visualization(
    *,
    analysis: dict,
    switch_frame_indices: List[int],
    save_path: str,
) -> dict:
    prev_cosine = analysis["prev_cosine"].to(torch.float32)
    chunk_cosine_to_first = analysis["chunk_cosine_to_first"]
    num_frames = int(analysis["frame_features"].shape[0])

    fig, axes = plt.subplots(2, 1, figsize=FIXED_FIGURE_SIZE)
    ax_prev, ax_chunk = axes

    if prev_cosine.numel() > 0:
        frame_axis = torch.arange(1, num_frames, dtype=torch.int64)
        ax_prev.plot(frame_axis.numpy(), prev_cosine.numpy(), color="#1f77b4", linewidth=2.2)
    ax_prev.set_title("DINOv2 Cosine Similarity to Previous Frame")
    ax_prev.set_xlabel("Frame Index")
    ax_prev.set_ylabel("Cosine similarity")
    ax_prev.grid(alpha=0.22)

    for switch_idx, switch_frame in enumerate(switch_frame_indices):
        ax_prev.axvline(switch_frame, color="#9467bd", linestyle="--", linewidth=1.4, alpha=0.85)
        label_y = ax_prev.get_ylim()[1] if ax_prev.get_ylim()[1] > 0 else 1.0
        ax_prev.text(
            switch_frame + 0.2,
            label_y * 0.98,
            f"S{switch_idx + 1}",
            color="#9467bd",
            fontsize=8,
            va="top",
        )

    chunk_palette = ["#2E86AB", "#F18F01", "#C73E1D", "#6A4C93", "#2A9D8F", "#8D99AE"]
    chunk_summary = []
    for entry in chunk_cosine_to_first:
        chunk_idx = entry["chunk_index"]
        cosine_to_first = entry["cosine_to_first"].to(torch.float32)
        x = torch.arange(cosine_to_first.shape[0], dtype=torch.int64)
        color = chunk_palette[chunk_idx % len(chunk_palette)]
        ax_chunk.plot(
            x.numpy(),
            cosine_to_first.numpy(),
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=3.4,
            label=f"S{chunk_idx}",
        )
        chunk_summary.append(
            {
                "chunk_index": int(chunk_idx),
                "start_frame": int(entry["start_frame"]),
                "end_frame": int(entry["end_frame"]),
                "mean_cosine_to_first": float(cosine_to_first.mean().item()),
                "min_cosine_to_first": float(cosine_to_first.min().item()),
            }
        )

    ax_chunk.set_title("DINOv2 Cosine Similarity to First Frame of Each Chunk")
    ax_chunk.set_xlabel("Frame offset within chunk")
    ax_chunk.set_ylabel("Cosine similarity")
    ax_chunk.grid(alpha=0.22)
    if chunk_cosine_to_first:
        ax_chunk.legend(loc="best", fontsize=8, frameon=False)

    fig.tight_layout()
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    return {
        "num_frames": num_frames,
        "prev_cosine_mean": float(prev_cosine.mean().item()) if prev_cosine.numel() else 0.0,
        "prev_cosine_min": float(prev_cosine.min().item()) if prev_cosine.numel() else 0.0,
        "switch_frame_indices": [int(x) for x in switch_frame_indices],
        "chunk_summaries": chunk_summary,
    }


def _build_uniform_switch_indices(num_frames: int, interval: int) -> List[int]:
    if interval <= 0:
        return []
    return [frame_idx for frame_idx in range(interval, num_frames, interval)]


def _lighten_color(color, amount: float = 0.45):
    rgba = np.array(matplotlib.colors.to_rgba(color), dtype=np.float32)
    white = np.array([1.0, 1.0, 1.0, rgba[3]], dtype=np.float32)
    mixed = rgba * (1.0 - amount) + white * amount
    mixed[3] = rgba[3]
    return tuple(mixed.tolist())


def _build_segment_cmap(base_color: str) -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list(
        f"segment_{base_color}",
        [_lighten_color(base_color, amount=0.62), matplotlib.colors.to_rgba(base_color)],
    )


def _plot_pca_trajectory(
    ax,
    projection: torch.Tensor,
    switch_frame_indices: List[int],
    *,
    annotate_every: int | None = None,
    show_title: bool = True,
    legend_loc: str = "best",
    large_text: bool = False,
):
    coords = projection.detach().cpu().numpy()
    num_frames = coords.shape[0]
    if num_frames == 0:
        ax.set_title("Latent Trajectory (empty)")
        return

    if num_frames == 1:
        ax.scatter(coords[:, 0], coords[:, 1], color="#1f77b4", s=70)
        ax.set_title("Latent Trajectory (single frame)")
        return

    segment_boundaries = [0]
    segment_boundaries.extend(int(np.clip(x, 0, num_frames)) for x in switch_frame_indices)
    segment_boundaries.append(num_frames)
    segment_boundaries = sorted(set(segment_boundaries))

    segment_palette = [
        "#2E86AB",
        "#F18F01",
        "#C73E1D",
        "#6A4C93",
        "#2A9D8F",
        "#8D99AE",
    ]

    # Base path in neutral gray so the overall geometry stays legible.
    ax.plot(
        coords[:, 0],
        coords[:, 1],
        color="#D0D4DB",
        linewidth=5.8,
        alpha=0.65,
        solid_capstyle="round",
        zorder=1,
    )

    legend_handles = []
    annotate_every = annotate_every or max(1, num_frames // 8)
    segment_colors = []
    frame_label_fontsize = 20 if large_text else 8
    switch_label_fontsize = 25 if large_text else 11
    axis_label_fontsize = 25 if large_text else 11
    tick_label_fontsize = 20 if large_text else 10
    legend_fontsize = 11 if large_text else 8
    endpoint_label_fontsize = 20 if large_text else 9

    for seg_idx in range(len(segment_boundaries) - 1):
        start = segment_boundaries[seg_idx]
        end = segment_boundaries[seg_idx + 1]
        if end - start <= 0:
            continue

        color = segment_palette[seg_idx % len(segment_palette)]
        segment_colors.append(color)
        seg_coords = coords[start:end]
        cmap = _build_segment_cmap(color)
        progress = np.linspace(0.15, 1.0, len(seg_coords))

        if len(seg_coords) > 1:
            points = seg_coords.reshape(-1, 1, 2)
            segments = np.concatenate([points[:-1], points[1:]], axis=1)
            line_progress = np.linspace(0.2, 1.0, len(segments))
            line_collection = LineCollection(
                segments,
                cmap=cmap,
                array=line_progress,
                linewidths=3.4,
                alpha=0.98,
                capstyle="round",
                zorder=3,
            )
            ax.add_collection(line_collection)

            arrow_steps = max(1, len(seg_coords) // 4)
            for local_idx in range(0, len(seg_coords) - 1, arrow_steps):
                dx = seg_coords[local_idx + 1, 0] - seg_coords[local_idx, 0]
                dy = seg_coords[local_idx + 1, 1] - seg_coords[local_idx, 1]
                ax.annotate(
                    "",
                    xy=(seg_coords[local_idx + 1, 0], seg_coords[local_idx + 1, 1]),
                    xytext=(seg_coords[local_idx, 0], seg_coords[local_idx, 1]),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        color=color,
                        lw=1.5,
                        alpha=0.85,
                        shrinkA=4,
                        shrinkB=4,
                    ),
                    zorder=4,
                )

        ax.scatter(
            seg_coords[:, 0],
            seg_coords[:, 1],
            c=progress,
            cmap=cmap,
            s=52,
            edgecolors="white",
            linewidths=0.85,
            zorder=5,
        )
        ax.scatter(
            seg_coords[0, 0],
            seg_coords[0, 1],
            s=150,
            color=color,
            linewidths=2.3,
            marker="x",
            zorder=7,
        )
        ax.scatter(
            seg_coords[-1, 0],
            seg_coords[-1, 1],
            s=128,
            color=color,
            edgecolors="white",
            linewidths=1.35,
            marker="s",
            zorder=6,
        )
        legend_handles.append(
            plt.Line2D(
                [0],
                [0],
                color=color,
                lw=2.8,
                marker="o",
                markersize=6,
                markerfacecolor=color,
                markeredgecolor="white",
                label=f"interaction{seg_idx + 1}",
            )
        )

    for switch_idx, switch_frame in enumerate(switch_frame_indices):
        if not (0 < switch_frame < num_frames):
            continue
        post_xy = coords[switch_frame]
        switch_color = segment_colors[min(switch_idx + 1, len(segment_colors) - 1)]
        center = coords.mean(axis=0)
        direction = post_xy - center
        norm = np.linalg.norm(direction)
        if norm < 1e-6:
            direction = np.array([1.0, 1.0], dtype=np.float32)
            norm = np.linalg.norm(direction)
        unit = direction / norm
        x_span = max(coords[:, 0].max() - coords[:, 0].min(), 1e-6)
        y_span = max(coords[:, 1].max() - coords[:, 1].min(), 1e-6)
        label_xy = post_xy + np.array([0.06 * x_span * unit[0], 0.06 * y_span * unit[1]])

        ax.scatter(
            [post_xy[0]],
            [post_xy[1]],
            s=168,
            color=switch_color,
            linewidths=2.6,
            marker="x",
            zorder=10,
        )
        ax.text(
            label_xy[0],
            label_xy[1],
            f"S{switch_idx + 1}",
            color=switch_color,
            fontsize=switch_label_fontsize,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=11,
        )

    ax.scatter(
        [coords[0, 0]],
        [coords[0, 1]],
        s=178,
        color="#111827",
        edgecolors="white",
        linewidths=1.55,
        marker="*",
        zorder=12,
    )
    ax.text(
        coords[0, 0],
        coords[0, 1],
        "  start",
        fontsize=endpoint_label_fontsize,
        color="#111827",
        va="center",
        zorder=12,
    )
    ax.scatter(
        [coords[-1, 0]],
        [coords[-1, 1]],
        s=142,
        color="#111827",
        edgecolors="white",
        linewidths=1.55,
        marker="X",
        zorder=12,
    )
    ax.text(
        coords[-1, 0],
        coords[-1, 1],
        "  end",
        fontsize=endpoint_label_fontsize,
        color="#111827",
        va="center",
        zorder=12,
    )

    if show_title:
        ax.set_title("Latent Trajectory")
    ax.set_xlabel("PC1", fontsize=axis_label_fontsize)
    ax.set_ylabel("PC2", fontsize=axis_label_fontsize)
    ax.tick_params(axis="both", labelsize=tick_label_fontsize)
    ax.grid(alpha=0.18, linestyle="--")
    ax.set_facecolor("#FAFBFC")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_aspect("equal", adjustable="datalim")

def _save_feature_drift_visualization(
    *,
    analysis: dict,
    prompts: List[str],
    switch_frame_indices: List[int],
    save_path: str,
    trajectory_save_path: str | None = None,
    tsne_save_path: str | None = None,
) -> dict:
    frame_features = analysis["frame_features"].to(torch.float32)
    frame_l2 = analysis["frame_l2"].to(torch.float32)
    frame_cosine = analysis["frame_cosine"].to(torch.float32)
    chunk_l2 = analysis["chunk_l2"].to(torch.float32)
    chunk_cosine = analysis["chunk_cosine"].to(torch.float32)
    chunk_size = int(analysis["chunk_size"])

    projection = _compute_pca_projection(frame_features)
    num_frames = frame_features.shape[0]
    frame_axis = torch.arange(1, num_frames, dtype=torch.int64)
    chunk_axis = torch.arange(1, chunk_l2.shape[0] + 1, dtype=torch.int64)

    fig, axes = plt.subplots(2, 2, figsize=FIXED_FIGURE_SIZE)
    ax_frame_l2, ax_frame_cos, ax_chunk, ax_traj = axes.flatten()

    if frame_l2.numel() > 0:
        ax_frame_l2.plot(frame_axis.numpy(), frame_l2.numpy(), color="#1f77b4", linewidth=2)
    ax_frame_l2.set_title("Frame Drift (Normalized latent RMSE)")
    ax_frame_l2.set_xlabel("Frame Index")
    ax_frame_l2.set_ylabel("RMSE vs previous frame")

    if frame_cosine.numel() > 0:
        ax_frame_cos.plot(frame_axis.numpy(), frame_cosine.numpy(), color="#d62728", linewidth=2)
    ax_frame_cos.set_title("Frame Drift (Cosine distance)")
    ax_frame_cos.set_xlabel("Frame Index")
    ax_frame_cos.set_ylabel("1 - cosine")

    if chunk_l2.numel() > 0:
        ax_chunk.plot(chunk_axis.numpy(), chunk_l2.numpy(), label="Chunk RMSE", color="#2ca02c", linewidth=2)
    if chunk_cosine.numel() > 0:
        ax_chunk.plot(chunk_axis.numpy(), chunk_cosine.numpy(), label="Chunk cosine", color="#ff7f0e", linewidth=2)
    ax_chunk.set_title(f"Chunk Drift (chunk_size={chunk_size})")
    ax_chunk.set_xlabel("Chunk Index")
    ax_chunk.set_ylabel("Distance vs previous chunk")
    if chunk_l2.numel() > 0 or chunk_cosine.numel() > 0:
        ax_chunk.legend()

    _plot_pca_trajectory(
        ax_traj,
        projection,
        switch_frame_indices,
    )

    for ax in [ax_frame_l2, ax_frame_cos]:
        for switch_idx, switch_frame in enumerate(switch_frame_indices):
            ax.axvline(switch_frame, color="#9467bd", linestyle="--", linewidth=1.5, alpha=0.85)
            label_y = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 1.0
            ax.text(
                switch_frame + 0.2,
                label_y * 0.95,
                f"S{switch_idx + 1}",
                color="#9467bd",
                fontsize=8,
                va="top",
            )

    for switch_idx, switch_frame in enumerate(switch_frame_indices):
        boundary_chunk = switch_frame / max(chunk_size, 1)
        ax_chunk.axvline(boundary_chunk, color="#9467bd", linestyle="--", linewidth=1.5, alpha=0.85)
        clamped_frame = min(max(switch_frame, 0), num_frames - 1)
    # title = " | ".join(f"[{idx}] {prompt[:42]}" for idx, prompt in enumerate(prompts))
    # fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    if trajectory_save_path:
        traj_fig, traj_ax = plt.subplots(figsize=FIXED_FIGURE_SIZE)
        _plot_pca_trajectory(
            traj_ax,
            projection,
            switch_frame_indices,
            show_title=False,
            legend_loc="top",
            large_text=True,
        )
        traj_fig.tight_layout()
        traj_fig.savefig(trajectory_save_path, dpi=220, bbox_inches="tight")
        plt.close(traj_fig)

    if tsne_save_path:
        tsne_projection = _compute_tsne_projection(frame_features)
        tsne_fig, tsne_ax = plt.subplots(figsize=FIXED_FIGURE_SIZE)
        _plot_pca_trajectory(
            tsne_ax,
            tsne_projection,
            switch_frame_indices,
            show_title=False,
            legend_loc="top",
            large_text=True,
        )
        tsne_ax.set_xlabel("t-SNE 1", fontsize=25)
        tsne_ax.set_ylabel("t-SNE 2", fontsize=25)
        tsne_fig.tight_layout()
        tsne_fig.savefig(tsne_save_path, dpi=220, bbox_inches="tight")
        plt.close(tsne_fig)

    switch_summaries = []
    for switch_frame in switch_frame_indices:
        entry = {"switch_frame": int(switch_frame)}
        if 0 < switch_frame < num_frames:
            entry["frame_rmse_at_switch"] = float(frame_l2[switch_frame - 1].item())
            entry["frame_cosine_at_switch"] = float(frame_cosine[switch_frame - 1].item())
        chunk_idx = switch_frame // max(chunk_size, 1)
        if 0 < chunk_idx < len(chunk_l2) + 1:
            entry["chunk_rmse_near_switch"] = float(chunk_l2[chunk_idx - 1].item())
            entry["chunk_cosine_near_switch"] = float(chunk_cosine[chunk_idx - 1].item())
        switch_summaries.append(entry)

    return {
        "num_frames": int(num_frames),
        "chunk_size": chunk_size,
        "frame_rmse_mean": float(frame_l2.mean().item()) if frame_l2.numel() else 0.0,
        "frame_cosine_mean": float(frame_cosine.mean().item()) if frame_cosine.numel() else 0.0,
        "chunk_rmse_mean": float(chunk_l2.mean().item()) if chunk_l2.numel() else 0.0,
        "chunk_cosine_mean": float(chunk_cosine.mean().item()) if chunk_cosine.numel() else 0.0,
        "switch_summaries": switch_summaries,
    }


def _save_feature_drift_zoom_visualization(
    *,
    analysis: dict,
    prompts: List[str],
    switch_frame_indices: List[int],
    save_path: str,
    window_radius: int = 3,
) -> List[dict]:
    frame_l2 = analysis["frame_l2"].to(torch.float32)
    frame_cosine = analysis["frame_cosine"].to(torch.float32)
    num_drifts = frame_l2.shape[0]

    if not switch_frame_indices or num_drifts == 0:
        return []

    num_switches = len(switch_frame_indices)
    fig, axes = plt.subplots(num_switches, 2, figsize=FIXED_FIGURE_SIZE, squeeze=False)
    zoom_summaries = []

    for row_idx, switch_frame in enumerate(switch_frame_indices):
        drift_idx = switch_frame - 1
        start_idx = max(0, drift_idx - window_radius)
        end_idx = min(num_drifts, drift_idx + window_radius + 1)
        x = torch.arange(start_idx + 1, end_idx + 1, dtype=torch.int64)
        local_rmse = frame_l2[start_idx:end_idx]
        local_cosine = frame_cosine[start_idx:end_idx]

        ax_rmse = axes[row_idx, 0]
        ax_cosine = axes[row_idx, 1]

        ax_rmse.plot(x.numpy(), local_rmse.numpy(), color="#1f77b4", linewidth=2, marker="o")
        ax_cosine.plot(x.numpy(), local_cosine.numpy(), color="#d62728", linewidth=2, marker="o")

        for ax, values, ylabel in [
            (ax_rmse, local_rmse, "RMSE vs previous frame"),
            (ax_cosine, local_cosine, "1 - cosine"),
        ]:
            ax.axvline(switch_frame, color="#9467bd", linestyle="--", linewidth=1.5, alpha=0.85)
            if 0 <= drift_idx - start_idx < len(values):
                peak_value = values[drift_idx - start_idx].item()
                ax.scatter([switch_frame], [peak_value], color="#9467bd", s=70, zorder=3)
            ax.set_xlabel("Frame Index")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.25)

        from_prompt = prompts[min(row_idx, len(prompts) - 1)]
        to_prompt = prompts[min(row_idx + 1, len(prompts) - 1)]
        title = f"Switch {row_idx + 1} around frame {switch_frame}: [{from_prompt[:28]}] -> [{to_prompt[:28]}]"
        ax_rmse.set_title(f"{title} | Local RMSE")
        ax_cosine.set_title(f"{title} | Local cosine")

        zoom_entry = {
            "switch_frame": int(switch_frame),
            "window_radius": int(window_radius),
            "window_frame_indices": x.tolist(),
            "local_frame_rmse": [float(v) for v in local_rmse.tolist()],
            "local_frame_cosine": [float(v) for v in local_cosine.tolist()],
        }
        if 0 <= drift_idx < num_drifts:
            zoom_entry["frame_rmse_at_switch"] = float(frame_l2[drift_idx].item())
            zoom_entry["frame_cosine_at_switch"] = float(frame_cosine[drift_idx].item())
        zoom_summaries.append(zoom_entry)

    fig.tight_layout()
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return zoom_summaries




# ----------------------------- Argument parsing -----------------------------
parser = argparse.ArgumentParser("Interactive causal inference")
parser.add_argument("--config_path", type=str, help="Path to the config file")
args = parser.parse_args()

config = OmegaConf.load(args.config_path)
if not hasattr(config, "enable_dinov2_analysis"):
    config.enable_dinov2_analysis = False
if not hasattr(config, "dinov2_model_name"):
    config.dinov2_model_name = "facebook/dinov2-base"
if not hasattr(config, "dinov2_batch_size"):
    config.dinov2_batch_size = 8
if not hasattr(config, "dinov2_switch_interval"):
    config.dinov2_switch_interval = 160
# seed_values = parse_int_list(config.seed, "seed")
seed_values = list(range(config.seed))
config.seed = seed_values[0]

# ----------------------------- Distributed setup -----------------------------
if "LOCAL_RANK" in os.environ:
    os.environ["NCCL_CROSS_NIC"] = "1"
    os.environ["NCCL_DEBUG"] = os.environ.get("NCCL_DEBUG", "INFO")
    os.environ["NCCL_TIMEOUT"] = os.environ.get("NCCL_TIMEOUT", "1800")
    
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", str(local_rank)))
    
    # Set device first
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")
    
    # Initialize process group with backend and timeout
    if not dist.is_initialized():
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=torch.distributed.constants.default_pg_timeout
        )
    
    set_seed(seed_values[0] + local_rank)
    print(f"[Rank {rank}] Initialized distributed processing on device {device}")
else:
    local_rank = 0
    rank = 0
    device = torch.device("cuda")
    set_seed(seed_values[0])
    print(f"Single GPU mode on device {device}")


low_memory = get_cuda_free_memory_gb(device) < 40
torch.set_grad_enabled(False)

pipeline = InteractiveCausalInferencePipeline(config, device=device)

if config.generator_ckpt:
    state_dict = torch.load(config.generator_ckpt, map_location="cpu")
    raw_gen_state_dict = state_dict["generator_ema" if config.use_ema else "generator"]

    if config.use_ema:
        def _clean_key(name: str) -> str:
            return name.replace("_fsdp_wrapped_module.", "")

        cleaned_state_dict = {_clean_key(k): v for k, v in raw_gen_state_dict.items()}
        missing, unexpected = pipeline.generator.load_state_dict(
            cleaned_state_dict, strict=False
        )
        if local_rank == 0:
            if missing:
                print(f"[Warning] {len(missing)} parameters missing: {missing[:8]} ...")
            if unexpected:
                print(f"[Warning] {len(unexpected)} unexpected params: {unexpected[:8]} ...")
    else:
        pipeline.generator.load_state_dict(raw_gen_state_dict)

# --------------------------- LoRA support (optional) ---------------------------
from utils.lora_utils import configure_lora_for_model
import peft

pipeline.is_lora_enabled = False
if getattr(config, "adapter", None) and configure_lora_for_model is not None:
    if local_rank == 0:
        print(f"LoRA enabled with config: {config.adapter}")
        print("Applying LoRA to generator (inference)...")
    # After loading base weights, apply LoRA wrapper to the generator's transformer model
    pipeline.generator.model = configure_lora_for_model(
        pipeline.generator.model,
        model_name="generator",
        lora_config=config.adapter,
        is_main_process=(local_rank == 0),
    )

    # Load LoRA weights (if lora_ckpt is provided)
    lora_ckpt_path = getattr(config, "lora_ckpt", None)
    if lora_ckpt_path:
        if local_rank == 0:
            print(f"Loading LoRA checkpoint from {lora_ckpt_path}")
        lora_checkpoint = torch.load(lora_ckpt_path, map_location="cpu")
        # Support both formats: containing the `generator_lora` key or a raw LoRA state dict
        if isinstance(lora_checkpoint, dict) and "generator_lora" in lora_checkpoint:
            peft.set_peft_model_state_dict(pipeline.generator.model, lora_checkpoint["generator_lora"])  # type: ignore
        else:
            peft.set_peft_model_state_dict(pipeline.generator.model, lora_checkpoint)  # type: ignore
        if local_rank == 0:
            print("LoRA weights loaded for generator")
    else:
        if local_rank == 0:
            print("No LoRA checkpoint specified; using base weights with LoRA adapters initialized")

    pipeline.is_lora_enabled = True

# Move pipeline to appropriate dtype and device
print("dtype", pipeline.generator.model.dtype)
pipeline = pipeline.to(dtype=torch.bfloat16)
if low_memory:
    DynamicSwapInstaller.install_model(pipeline.text_encoder, device=device)
pipeline.generator.to(device=device)
pipeline.vae.to(device=device)

# ----------------------------- Build dataset -----------------------------
# Parse switch_frame_indices
if isinstance(config.switch_frame_indices, int):
    switch_frame_indices: List[int] = [int(config.switch_frame_indices)]
else:
    switch_frame_indices: List[int] = [
        int(x) for x in str(config.switch_frame_indices).split(",") if str(x).strip()
    ]

# Create dataset
dataset = MultiTextDataset(config.data_path)

# Validate number of segments & switch_frame_indices length
num_segments = len(dataset[0]["prompts_list"])
assert len(switch_frame_indices) == num_segments - 1, (
    "The number of switch_frame_indices should be the number of prompt segments minus 1"
)

print("Number of segments:", num_segments)
print("Switch frame indices:", switch_frame_indices)
print("Seed values:", seed_values)

num_prompts_total = len(dataset)
print(f"Number of prompt lines: {num_prompts_total}")

if dist.is_initialized():
    sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
else:
    sampler = SequentialSampler(dataset)

dataloader = DataLoader(dataset, batch_size=1, sampler=sampler, num_workers=0, drop_last=False)

# Create output directory
if local_rank == 0:
    os.makedirs(config.output_folder, exist_ok=True)

if dist.is_initialized():
    dist.barrier()

# ----------------------------- Inference loop -----------------------------
for i, batch_data in tqdm(enumerate(dataloader), disable=(local_rank != 0)):
    idx = batch_data["idx"].item()
    prompts_list: List[str] = batch_data["prompts_list"]  # type: ignore

    if dist.is_initialized():
        rank = dist.get_rank()
    else:
        rank = 0

    # Determine model type for filename
    if hasattr(pipeline, 'is_lora_enabled') and pipeline.is_lora_enabled:
        model_type = "lora"
    elif getattr(config, 'use_ema', False):
        model_type = "ema"
    else:
        model_type = "regular"

    for seed in seed_values:
        set_seed(seed + local_rank)

        sampled_noise = torch.randn(
            [
                config.num_samples,
                config.num_output_frames,
                16,
                60,
                104,
            ],
            device=device,
            dtype=torch.bfloat16,
        )

        video, latents = pipeline.inference(
            noise=sampled_noise,
            text_prompts_list=prompts_list,
            switch_frame_indices=switch_frame_indices,
            return_latents=True,
        )

        prompts_for_sample = _extract_prompt_segments(prompts_list)
        drift_analysis = pipeline.analyze_feature_drift(
            latents=latents,
            switch_frame_indices=switch_frame_indices,
        )

        current_video = rearrange(video, "b t c h w -> b t h w c").cpu() * 255.0

        for sample_idx in range(config.num_samples):
            if config.save_with_index:
                output_path = os.path.join(config.output_folder, f"rank{rank}-{idx}-{seed}_{model_type}.mp4")
                drift_base = os.path.join(config.output_folder, f"rank{rank}-{idx}-{seed}_{model_type}")
            else:
                # Use the first prompt segment as the filename prefix to avoid overly long names
                short_name = prompts_for_sample[0][:100].replace("/", "_")
                output_path = os.path.join(config.output_folder, f"rank{rank}-{short_name}-{seed}_{model_type}.mp4")
                drift_base = os.path.join(config.output_folder, f"rank{rank}-{short_name}-{seed}_{model_type}")
            write_video(output_path, current_video[sample_idx].to(torch.uint8), fps=16)

            per_seed_analysis = {
                key: value[sample_idx] if isinstance(value, torch.Tensor) and value.shape[0] == config.num_samples else value
                for key, value in drift_analysis.items()
            }
            figure_path = f"{drift_base}_feature_drift.png"
            trajectory_figure_path = f"{drift_base}_latent_trajectory.png"
            tsne_figure_path = f"{drift_base}_latent_trajectory_tsne.png"
            summary = _save_feature_drift_visualization(
                analysis=per_seed_analysis,
                prompts=prompts_for_sample,
                switch_frame_indices=switch_frame_indices,
                save_path=figure_path,
                trajectory_save_path=trajectory_figure_path,
                tsne_save_path=tsne_figure_path,
            )
            zoom_summary = _save_feature_drift_zoom_visualization(
                analysis=per_seed_analysis,
                prompts=prompts_for_sample,
                switch_frame_indices=switch_frame_indices,
                save_path=f"{drift_base}_feature_drift_zoom.png",
            )
            summary["prompts"] = prompts_for_sample
            summary["switch_frame_indices"] = [int(x) for x in switch_frame_indices]
            summary["zoom_windows"] = zoom_summary
            summary["video_path"] = output_path

            if config.enable_dinov2_analysis:
                dino_frame_features = _extract_dinov2_frame_features(
                    current_video[sample_idx],
                    model_name=str(config.dinov2_model_name),
                    device=device,
                    batch_size=int(config.dinov2_batch_size),
                )
                dino_switch_frame_indices = _build_uniform_switch_indices(
                    num_frames=int(current_video[sample_idx].shape[0]),
                    interval=int(config.dinov2_switch_interval),
                )
                dino_analysis = _analyze_dinov2_feature_drift(
                    dino_frame_features,
                    switch_frame_indices=dino_switch_frame_indices,
                )
                dino_summary = _save_dinov2_feature_visualization(
                    analysis=dino_analysis,
                    switch_frame_indices=dino_switch_frame_indices,
                    save_path=f"{drift_base}_dinov2_feature_drift.png",
                )
                summary["dinov2_analysis"] = dino_summary

            with open(f"{drift_base}_feature_drift.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)

    if config.inference_iter != -1 and i >= config.inference_iter:
        break

if dist.is_initialized():
    dist.destroy_process_group() 
