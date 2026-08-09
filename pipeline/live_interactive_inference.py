# Copyright (c) 2025
# SPDX-License-Identifier: Apache-2.0
"""Streaming variant of InteractiveCausalInferencePipeline for live demo.

Keeps KV/crossattn/VAE state alive across a user session. A single worker
thread drains a prompt queue and emits per-block pixel frames via a callback.
Switches prompts at 10s segment boundaries using the inherited
`_recache_after_switch` primitive, but reading its context from a rolling
latent history buffer instead of a giant `output` tensor.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import torch

from pipeline.interactive_causal_inference import InteractiveCausalInferencePipeline


@dataclass
class FrameBlock:
    prompt_id: int
    start_pixel_frame: int
    pixel_frames: torch.Tensor        # [T, 3, H, W], float in [0, 1], CPU
    is_new_prompt_head: bool
    active_prompt: str


@dataclass
class _PromptMessage:
    prompt_id: int
    prompt: str


class LiveInteractiveCausalInferencePipeline(InteractiveCausalInferencePipeline):
    """Persistent-session variant. Call `open_session` then `run_worker_loop`."""

    def __init__(self, args, device, **kwargs):
        super().__init__(args, device, **kwargs)

        self._session_active: bool = False
        self._history_latents: Optional[torch.Tensor] = None  # [B, H, C, H, W]
        self._history_len: int = 0
        self._history_capacity: int = 0
        self._current_start_frame: int = 0
        self._active_cond_dict: Optional[dict] = None
        self._active_prompt_id: int = 0
        self._active_prompt_text: str = ""
        self._active_prompt_frames_remaining: int = 0
        self._prompt_queue: "queue.Queue[_PromptMessage]" = queue.Queue()
        self._stop_event: threading.Event = threading.Event()
        self._next_prompt_id: int = 0
        self._next_pixel_frame_idx: int = 0
        self._batch_size: int = 1
        self._seed: int = 0
        self._new_prompt_head_pending: bool = False

        self.frames_per_prompt_latent: int = int(
            getattr(args, "frames_per_prompt_latent", 40)
        )
        self.instant_switch_on_submit: bool = bool(
            getattr(args, "instant_switch_on_submit", False)
        )

    # ------------------------------------------------------------------ public
    def open_session(self, initial_prompt: str, seed: int = 0, batch_size: int = 1):
        """Initialize (or reset) caches and encode the first prompt.

        KV, cross-attn and history-latent tensors are allocated on the first
        session and REUSED across subsequent sessions — reallocating them
        every time leaks memory because torch's CUDA allocator doesn't
        always reclaim the pool before the next allocation.
        """
        assert not self._session_active, "Session already open"
        self._batch_size = batch_size
        self._seed = seed
        self._stop_event.clear()
        self._current_start_frame = 0
        self._next_pixel_frame_idx = 0
        self._next_prompt_id = 0
        self._history_len = 0
        self._new_prompt_head_pending = True

        device = next(self.generator.parameters()).device
        dtype = next(self.generator.parameters()).dtype

        local_attn_cfg = getattr(self.args.model_kwargs, "local_attn_size", -1)
        if local_attn_cfg != -1:
            kv_cache_size = local_attn_cfg * self.frame_seq_length
        else:
            kv_cache_size = 32760

        need_alloc = (
            self.kv_cache1 is None
            or len(self.kv_cache1) == 0
            or self.kv_cache1[0]["k"].shape[0] != batch_size
            or self.kv_cache1[0]["k"].shape[1] != kv_cache_size
            or self.kv_cache1[0]["k"].device != device
            or self.kv_cache1[0]["k"].dtype != dtype
        )
        if need_alloc:
            self._initialize_kv_cache(
                batch_size=batch_size,
                dtype=dtype,
                device=device,
                kv_cache_size_override=kv_cache_size,
            )
            self._initialize_crossattn_cache(batch_size=batch_size, dtype=dtype, device=device)
        else:
            # Reuse existing tensors; just reset contents.
            for cache in self.kv_cache1:
                cache["k"].zero_()
                cache["v"].zero_()
                cache["global_end_index"].zero_()
                cache["local_end_index"].zero_()
            for blk in self.crossattn_cache:
                blk["k"].zero_()
                blk["v"].zero_()
                blk["is_init"] = False

        self.generator.model.local_attn_size = self.local_attn_size
        self._set_all_modules_max_attention_size(self.local_attn_size)

        # Rolling latent history for _recache_after_switch context.
        cap = (self.local_attn_size if self.local_attn_size != -1 else 16) + self.num_frame_per_block
        if (
            self._history_latents is None
            or self._history_capacity != cap
            or self._history_latents.shape[0] != batch_size
            or self._history_latents.device != device
            or self._history_latents.dtype != dtype
        ):
            self._history_capacity = cap
            self._history_latents = torch.zeros(
                [batch_size, cap, 16, 60, 104], device=device, dtype=dtype
            )
        else:
            self._history_latents.zero_()

        # Reset VAE streaming cache once per session.
        self.vae.model.clear_cache()

        self._active_prompt_id = self._next_prompt_id
        self._next_prompt_id += 1
        self._active_prompt_text = initial_prompt
        self._active_cond_dict = self.text_encoder(text_prompts=[initial_prompt] * batch_size)
        self._active_prompt_frames_remaining = self.frames_per_prompt_latent
        self._session_active = True

    def submit_prompt(self, prompt: str) -> int:
        """Enqueue a follow-up prompt. Returns prompt_id assigned by the session."""
        pid = self._next_prompt_id
        self._next_prompt_id += 1
        self._prompt_queue.put(_PromptMessage(prompt_id=pid, prompt=prompt))
        return pid

    def queue_size(self) -> int:
        return self._prompt_queue.qsize()

    def stop_session(self):
        self._stop_event.set()
        # Unblock a blocking get() in the worker.
        try:
            self._prompt_queue.put_nowait(_PromptMessage(prompt_id=-1, prompt="__stop__"))
        except Exception:
            pass

    def close_session(self):
        """End the current session but KEEP the large tensors allocated so
        the next session can reuse them (prevents GPU memory fragmentation)."""
        self._session_active = False
        self._active_cond_dict = None
        try:
            self.vae.model.clear_cache()
        except Exception:
            pass
        # Drain any leftover queue items.
        try:
            while True:
                self._prompt_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def hard_reset(self):
        """Fully free every piece of session-bound model state so the next
        `open_session` rebuilds everything from scratch. Use this for
        'New Scene' to guarantee a clean slate — at the cost of re-allocating
        KV tensors (~3-4 GB) and re-priming VAE cache.
        """
        self._session_active = False
        self._active_cond_dict = None
        self.kv_cache1 = None
        self.crossattn_cache = None
        self._history_latents = None
        self._history_capacity = 0
        self._history_len = 0
        self._current_start_frame = 0
        self._next_pixel_frame_idx = 0
        self._next_prompt_id = 0
        self._new_prompt_head_pending = True
        # Clear any stale module attributes that forward passes may have
        # stamped on the generator (e.g., block_mask from a prior
        # _recache_after_switch).
        try:
            if hasattr(self.generator.model, "block_mask"):
                self.generator.model.block_mask = None
        except Exception:
            pass
        try:
            self.vae.model.clear_cache()
        except Exception:
            pass
        # Drain queue.
        try:
            while True:
                self._prompt_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # ----------------------------------------------------------------- worker
    def run_worker_loop(
        self,
        frame_callback: Callable[[FrameBlock], None],
        *,
        status_callback: Optional[Callable[[str], None]] = None,
    ):
        """Blocking loop; run in a dedicated thread. Emits pixel blocks."""
        assert self._session_active, "Call open_session() first"
        # `torch.set_grad_enabled` is thread-local: the main thread's
        # no-grad state does NOT inherit to this worker. Without this
        # block, every generator forward saves activations for backward,
        # and a single 3-frame step balloons to 50+ GB.
        # NB: intentionally use no_grad NOT inference_mode — the generator
        # creates tensors that get assigned back into the KV cache dicts,
        # and inference_mode taints them so later out-of-mode zero_()
        # (on the next session) throws.
        with torch.no_grad():
            self._run_worker_loop_inner(frame_callback, status_callback=status_callback)

    def _run_worker_loop_inner(
        self,
        frame_callback: Callable[[FrameBlock], None],
        *,
        status_callback: Optional[Callable[[str], None]] = None,
    ):
        device = next(self.generator.parameters()).device
        dtype = next(self.generator.parameters()).dtype
        generator = torch.Generator(device=device)
        generator.manual_seed(self._seed)

        last_status = ""

        def set_status(s):
            nonlocal last_status
            if status_callback is not None and s != last_status:
                status_callback(s)
                last_status = s

        try:
            while not self._stop_event.is_set():
                # Idle when current segment is done and no queued prompts.
                if self._active_prompt_frames_remaining <= 0 and self._prompt_queue.empty():
                    set_status("idle")
                    try:
                        msg = self._prompt_queue.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if self._stop_event.is_set() or msg.prompt_id == -1:
                        break
                    self._apply_prompt_switch(msg)

                # Pop queued prompt if segment is done, or instant-switch policy.
                if self._active_prompt_frames_remaining <= 0:
                    try:
                        msg = self._prompt_queue.get_nowait()
                    except queue.Empty:
                        continue
                    if self._stop_event.is_set() or msg.prompt_id == -1:
                        break
                    self._apply_prompt_switch(msg)
                elif self.instant_switch_on_submit and not self._prompt_queue.empty():
                    try:
                        msg = self._prompt_queue.get_nowait()
                        if msg.prompt_id == -1:
                            break
                        self._apply_prompt_switch(msg)
                    except queue.Empty:
                        pass

                set_status("generating")

                # Sample noise for this block (latent space).
                noise_block = torch.randn(
                    [self._batch_size, self.num_frame_per_block, 16, 60, 104],
                    device=device,
                    dtype=dtype,
                    generator=generator,
                )

                denoised = self._denoise_block(noise_block)

                # Append to rolling history (for future recache).
                self._append_history(denoised)

                # VAE streaming decode: use_cache=True so temporal context
                # carries across blocks AND across prompt switches.
                with torch.no_grad():
                    pixel = self.vae.decode_to_pixel(denoised, use_cache=True)
                pixel = (pixel * 0.5 + 0.5).clamp(0, 1)
                # pixel: [B, T_pixel, 3, 480, 832]
                n_pixel_frames = int(pixel.shape[1])

                block = FrameBlock(
                    prompt_id=self._active_prompt_id,
                    start_pixel_frame=self._next_pixel_frame_idx,
                    pixel_frames=pixel[0].detach().to(device="cpu", dtype=torch.float32),
                    is_new_prompt_head=self._new_prompt_head_pending,
                    active_prompt=self._active_prompt_text,
                )
                self._new_prompt_head_pending = False
                self._next_pixel_frame_idx += n_pixel_frames

                self._current_start_frame += self.num_frame_per_block
                self._active_prompt_frames_remaining -= self.num_frame_per_block

                try:
                    frame_callback(block)
                except Exception as e:
                    print(f"[live-pipeline] frame_callback error: {e}")
        finally:
            set_status("idle")

    # ---------------------------------------------------------------- helpers
    def _append_history(self, denoised: torch.Tensor):
        """denoised: [B, num_frame_per_block, C, H, W]"""
        assert self._history_latents is not None
        n = denoised.shape[1]
        cap = self._history_capacity
        if self._history_len + n <= cap:
            self._history_latents[:, self._history_len:self._history_len + n] = denoised
            self._history_len += n
        else:
            # Shift left, append new at tail.
            shift = self._history_len + n - cap
            self._history_latents[:, : cap - n] = self._history_latents[:, shift : self._history_len].clone()
            self._history_latents[:, cap - n :] = denoised
            self._history_len = cap

    def _apply_prompt_switch(self, msg: _PromptMessage):
        """Swap active prompt and warm the KV cache with history + new prompt."""
        new_cond = self.text_encoder(text_prompts=[msg.prompt] * self._batch_size)
        # Override-style recache reads from self._history_latents via __our__ method below.
        self._recache_after_switch_streaming(new_cond)
        self._active_cond_dict = new_cond
        self._active_prompt_id = msg.prompt_id
        self._active_prompt_text = msg.prompt
        self._active_prompt_frames_remaining = self.frames_per_prompt_latent
        self._new_prompt_head_pending = True

    def _recache_after_switch_streaming(self, new_conditional_dict: dict):
        """Like InteractiveCausalInferencePipeline._recache_after_switch, but
        reads recache context from self._history_latents instead of a full
        output tensor.
        """
        if not self.global_sink:
            for block_idx in range(self.num_transformer_blocks):
                cache = self.kv_cache1[block_idx]
                cache["k"].zero_()
                cache["v"].zero_()

        for blk in self.crossattn_cache:
            blk["k"].zero_()
            blk["v"].zero_()
            blk["is_init"] = False

        if self._current_start_frame == 0 or self._history_len == 0:
            return

        if self.local_attn_size == -1:
            num_recache_frames = min(self._current_start_frame, self._history_len)
        else:
            num_recache_frames = min(self.local_attn_size, self._current_start_frame, self._history_len)
        if num_recache_frames <= 0:
            return

        recache_start_frame = self._current_start_frame - num_recache_frames
        frames_to_recache = self._history_latents[:, self._history_len - num_recache_frames : self._history_len].contiguous()

        device = frames_to_recache.device
        batch_size = frames_to_recache.shape[0]

        block_mask = self.generator.model._prepare_blockwise_causal_attn_mask(
            device=device,
            num_frames=num_recache_frames,
            frame_seqlen=self.frame_seq_length,
            num_frame_per_block=self.num_frame_per_block,
            local_attn_size=self.local_attn_size,
        )
        context_timestep = torch.ones(
            [batch_size, num_recache_frames], device=device, dtype=torch.int64
        ) * self.args.context_noise

        self.generator.model.block_mask = block_mask
        with torch.no_grad():
            self.generator(
                noisy_image_or_video=frames_to_recache,
                conditional_dict=new_conditional_dict,
                timestep=context_timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=recache_start_frame * self.frame_seq_length,
                sink_recache_after_switch=not self.global_sink,
            )

        for blk in self.crossattn_cache:
            blk["k"].zero_()
            blk["v"].zero_()
            blk["is_init"] = False

    def _denoise_block(self, noise_block: torch.Tensor) -> torch.Tensor:
        """One-block multi-step denoise + clean-context cache update.
        Mirrors InteractiveCausalInferencePipeline.inference()'s inner block.
        """
        batch_size = noise_block.shape[0]
        current_num_frames = noise_block.shape[1]
        device = noise_block.device
        cond_in_use = self._active_cond_dict

        noisy_input = noise_block
        denoised_pred = None
        timestep = None
        for index, current_timestep in enumerate(self.denoising_step_list):
            timestep = torch.ones(
                [batch_size, current_num_frames], device=device, dtype=torch.int64
            ) * current_timestep

            _, denoised_pred = self.generator(
                noisy_image_or_video=noisy_input,
                conditional_dict=cond_in_use,
                timestep=timestep,
                kv_cache=self.kv_cache1,
                crossattn_cache=self.crossattn_cache,
                current_start=self._current_start_frame * self.frame_seq_length,
            )
            if index < len(self.denoising_step_list) - 1:
                next_timestep = self.denoising_step_list[index + 1]
                noisy_input = self.scheduler.add_noise(
                    denoised_pred.flatten(0, 1),
                    torch.randn_like(denoised_pred.flatten(0, 1)),
                    next_timestep * torch.ones(
                        [batch_size * current_num_frames], device=device, dtype=torch.long
                    ),
                ).unflatten(0, denoised_pred.shape[:2])

        # Clean-context cache update (mirrors interactive_causal_inference.py:307-315).
        context_timestep = torch.ones_like(timestep) * self.args.context_noise
        self.generator(
            noisy_image_or_video=denoised_pred,
            conditional_dict=cond_in_use,
            timestep=context_timestep,
            kv_cache=self.kv_cache1,
            crossattn_cache=self.crossattn_cache,
            current_start=self._current_start_frame * self.frame_seq_length,
        )
        return denoised_pred
