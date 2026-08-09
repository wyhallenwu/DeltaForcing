# Persistent z-score gate base for Delta Forcing: converts teacher descriptor
# displacements into z-scores against running statistics (Welford warmup ->
# EMA) and maps them through a sigmoid trust gate. The main method in
# streaming_training_delta_forcing.py subclasses this and adds the per-chunk
# descriptor stream.
import time
import torch
import torch.distributed as dist
from typing import Tuple, Dict, Any

from utils.debug_option import DEBUG, LOG_GPU_MEMORY
from utils.memory import log_gpu_memory
from model.streaming_training_delta_dino import StreamingTrainingModel as DeltaDinoV1


class StreamingTrainingModel(DeltaDinoV1):
    """Delta Forcing with a persistent z-score trust gate (v2)."""

    def __init__(self, base_model, config):
        super().__init__(base_model, config)

        # ----- v2 gate hyper-parameters ------------------------------------
        # z0 : z-score at which the gate is half-open (w = 0.5).
        self.delta_z_offset = float(getattr(config, "delta_z_offset", 1.0))
        # gamma_z : gate sharpness in z-units.
        self.delta_z_gamma = float(getattr(config, "delta_z_gamma", 1.5))
        # EMA momentum for the persistent displacement statistics.
        self.delta_stat_momentum = float(getattr(config, "delta_stat_momentum", 0.05))
        # Number of observations before the gate activates (global, once).
        self.delta_min_obs = int(getattr(config, "delta_min_obs", 8))
        # Clip displacements entering the EMA at mu + this many sigmas.
        self.delta_stat_clip_sigmas = float(getattr(config, "delta_stat_clip_sigmas", 4.0))
        # Use exact (Welford) statistics for the first N observations, then
        # switch to the EMA. A small-sample EMA underestimates the variance
        # (measured sigma 0.13 vs true 0.21 at n=6), which would make the gate
        # over-aggressive right after warm-up.
        self.delta_welford_n = int(getattr(config, "delta_welford_n", 64))

        # ----- persistent displacement statistics (survive reset_state) ----
        self._disp_mean = 0.0
        self._disp_var = 0.0      # Welford: M2/(n-1); EMA phase: EMA variance
        self._disp_m2 = 0.0       # Welford running sum of squared deviations
        self._disp_count = 0

        if DEBUG and (not dist.is_initialized() or dist.get_rank() == 0):
            print(f"[DeltaV2] z-gate: z0={self.delta_z_offset}, gamma_z={self.delta_z_gamma}, "
                  f"momentum={self.delta_stat_momentum}, min_obs={self.delta_min_obs}")

    # NOTE: reset_state() is inherited — it clears the per-sequence descriptor
    # pairing and Q^R, but the persistent _disp_* statistics live on `self` and
    # deliberately survive it.

    def _gate_from_displacement(self, teacher_disp: torch.Tensor):
        """Compute (w_k, z_k) from the persistent statistics, then fold the
        current displacement into the EMA (after gating, so it never
        contaminates its own reference)."""
        d = float(teacher_disp.detach())
        if self._disp_count >= self.delta_min_obs and self._disp_var > 0:
            sigma = max(self._disp_var ** 0.5, 1e-6)
            z = (d - self._disp_mean) / sigma
            w = torch.sigmoid(torch.tensor(
                -self.delta_z_gamma * (z - self.delta_z_offset),
                device=teacher_disp.device, dtype=teacher_disp.dtype,
            ))
        else:
            z = 0.0
            w = torch.ones_like(teacher_disp)

        # Statistics update with outlier clipping.
        if self._disp_count >= self.delta_min_obs and self._disp_var > 0:
            sigma = max(self._disp_var ** 0.5, 1e-6)
            d_upd = min(d, self._disp_mean + self.delta_stat_clip_sigmas * sigma)
        else:
            d_upd = d
        if self._disp_count < self.delta_welford_n:
            # Exact running statistics (Welford) — unbiased for small n.
            self._disp_count += 1
            delta = d_upd - self._disp_mean
            self._disp_mean += delta / self._disp_count
            self._disp_m2 += delta * (d_upd - self._disp_mean)
            if self._disp_count > 1:
                self._disp_var = self._disp_m2 / (self._disp_count - 1)
        else:
            # EMA phase, seeded by the Welford estimates: adapts to sustained
            # new dynamics over ~1/momentum observations.
            m = self.delta_stat_momentum
            delta = d_upd - self._disp_mean
            self._disp_mean += m * delta
            self._disp_var = (1.0 - m) * (self._disp_var + m * delta * delta)
            self._disp_count += 1
        return w, z

    def compute_generator_loss(self,
        chunk: torch.Tensor,
        chunk_info: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Same structure as v1, with the sliding-window gate (Eq. 8-9)
        replaced by the persistent z-score gate."""
        _t_loss_start = time.time()
        if (not dist.is_initialized() or dist.get_rank() == 0) and LOG_GPU_MEMORY:
            log_gpu_memory("StreamingTrain-Model(v2): Before compute generator loss", device=self.device, rank=dist.get_rank() if dist.is_initialized() else 0)

        chunk_start_frame = chunk_info["chunk_start_frame"]
        conditional_dict = self._get_current_conditional_dict(chunk_start_frame)
        unconditional_dict = self.state["conditional_info"]["unconditional_dict"]
        gradient_mask = chunk_info.get("gradient_mask", None)

        dmd_loss, dmd_log_dict, aux_dict = self.base_model.compute_distribution_matching_loss_with_teacher_pred(
            image_or_video=chunk,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            gradient_mask=gradient_mask,
            denoised_timestep_from=chunk_info["denoised_timestep_from"],
            denoised_timestep_to=chunk_info["denoised_timestep_to"]
        )

        total_loss = dmd_loss
        continuity_loss = torch.tensor(0.0, device=chunk.device, dtype=dmd_loss.dtype)
        teacher_disp = torch.tensor(0.0, device=chunk.device, dtype=dmd_loss.dtype)
        trust_weight = torch.tensor(1.0, device=chunk.device, dtype=dmd_loss.dtype)
        disp_z = 0.0

        use_delta_forcing = self.enable_switch_aux

        if use_delta_forcing:
            student_feature = self._extract_dino_feature(
                chunk, gradient_mask, requires_grad=True
            )
            teacher_feature = self._extract_dino_feature(
                aux_dict["pred_real_x0"], gradient_mask, requires_grad=False
            )

            last_student_feature = self.state.get("last_student_feature")
            last_student_delta = self.state.get("last_student_delta")
            last_teacher_feature = self.state.get("last_teacher_feature")

            student_delta = None

            # ----- Design 1 (unchanged): student momentum preservation ------
            if last_student_feature is not None:
                student_delta = student_feature - last_student_feature
                if last_student_delta is not None:
                    continuity_loss = (student_delta - last_student_delta).pow(2).sum(dim=1).mean()

            # ----- Design 2 (v2): persistent z-score reliability gate -------
            if last_teacher_feature is not None:
                teacher_disp = (teacher_feature - last_teacher_feature).norm(dim=1).mean()
                trust_weight, disp_z = self._gate_from_displacement(teacher_disp)

                total_loss = (
                    trust_weight * dmd_loss
                    + self.lambda_cont * (1.0 - trust_weight) * continuity_loss
                )

            self.state["last_student_feature"] = student_feature.detach()
            self.state["last_student_delta"] = student_delta.detach() if student_delta is not None else None
            self.state["last_teacher_feature"] = teacher_feature.detach()
        else:
            self.state["last_student_feature"] = None
            self.state["last_student_delta"] = None
            self.state["last_teacher_feature"] = None

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"[StreamingTrain-Model] Delta Forcing(v2): enabled={use_delta_forcing}, "
                  f"L_DMD={dmd_loss.item():.4f}, L_cont={continuity_loss.item():.4f}, "
                  f"d^R_k={teacher_disp.item():.4f}, mu={self._disp_mean:.4f}, "
                  f"sigma={max(self._disp_var, 0.0) ** 0.5:.4f}, z={disp_z:.2f}, "
                  f"n={self._disp_count}, w_k={trust_weight.item():.4f}, total={total_loss.item():.4f}")

        dmd_log_dict.update({
            "delta_forcing_enabled": torch.tensor(1 if use_delta_forcing else 0, device=chunk.device),
            "delta_continuity_loss": continuity_loss.detach(),
            "delta_teacher_disp": teacher_disp.detach(),
            "delta_teacher_baseline": torch.tensor(self._disp_mean, device=chunk.device),
            "delta_disp_sigma": torch.tensor(max(self._disp_var, 0.0) ** 0.5, device=chunk.device),
            "delta_disp_z": torch.tensor(float(disp_z), device=chunk.device),
            "delta_trust_weight": trust_weight.detach(),
        })

        dmd_log_dict.update({
            "loss_time": time.time() - _t_loss_start,
            "new_frames_supervised": chunk_info.get("new_frames_generated", chunk.shape[1]),
        })

        return total_loss, dmd_log_dict
