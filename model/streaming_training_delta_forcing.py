# Delta Forcing — per-chunk descriptor stream with a persistent z-score trust
# gate (the default and only training scheme of this repo).
#
# Every chunk gets a dedicated no-CFG teacher probe at a fixed timestep; the
# DINOv2 descriptor displacement between adjacent chunks feeds running
# statistics (Welford warmup -> EMA), and the resulting z-score drives the
# sigmoid trust gate w_k that balances L_DMD against the motion-continuity
# term. Gate statistics update on every chunk, so transition spikes are neither
# diluted nor missed regardless of the generator-update cadence.

import time
import torch
import torch.distributed as dist
from typing import Tuple, Dict, Any, Optional

from utils.debug_option import DEBUG, LOG_GPU_MEMORY
from utils.memory import log_gpu_memory
from model.streaming_training_delta_gate import StreamingTrainingModel as DeltaGateBase


class StreamingTrainingModel(DeltaGateBase):
    """Delta Forcing with a per-chunk descriptor stream (v3)."""

    def __init__(self, base_model, config):
        super().__init__(base_model, config)

        # Fixed (pre-shift) timestep for the teacher descriptor forward.
        self.delta_desc_timestep = float(getattr(config, "delta_desc_timestep", 500.0))
        # "zscore" (persistent stats, self-calibrating) or "window" (paper Eq. 8-9).
        self.delta_gate_mode = str(getattr(config, "delta_gate_mode", "zscore")).lower()

        # ----- L_cont <-> L_DMD scale balancing -----------------------------
        # Measured raw scales: L_DMD ~ 0.15 (median) vs L_cont ~ 1.1 — a 7.6x
        # imbalance, so whenever the gate closes the momentum term dominates
        # the applied loss by 5-30x. "auto" normalizes L_cont to the DMD scale
        # via the EMA ratio s = ema(L_DMD)/ema(L_cont); lambda_cont then reads
        # as the RELATIVE strength of the momentum term at a fully closed gate.
        self.delta_cont_balance = str(getattr(config, "delta_cont_balance", "auto")).lower()
        self.delta_balance_momentum = float(getattr(config, "delta_balance_momentum", 0.05))
        # Fallback scale before both EMAs are ready (~= measured 0.148/1.132).
        self.delta_cont_scale_init = float(getattr(config, "delta_cont_scale_init", 0.13))
        self._ema_dmd = None
        self._ema_cont = None

        if not dist.is_initialized() or dist.get_rank() == 0:
            print(f"[DeltaV3] per-chunk stream: desc_timestep={self.delta_desc_timestep}, "
                  f"gate_mode={self.delta_gate_mode}, cont_balance={self.delta_cont_balance}")

    def _cont_scale(self) -> float:
        """Scale factor applied to L_cont so it lives on the DMD loss scale."""
        if self.delta_cont_balance != "auto":
            return 1.0
        if self._ema_dmd is None or self._ema_cont is None or self._ema_cont <= 1e-8:
            return self.delta_cont_scale_init
        # Clamp: guards against transient EMA distortion early in training.
        return min(max(self._ema_dmd / self._ema_cont, 1e-3), 10.0)

    def _update_loss_emas(self, dmd_loss=None, continuity_loss=None):
        m = self.delta_balance_momentum
        if dmd_loss is not None:
            v = float(dmd_loss)
            self._ema_dmd = v if self._ema_dmd is None else (1 - m) * self._ema_dmd + m * v
        if continuity_loss is not None:
            v = float(continuity_loss)
            if v > 0:
                self._ema_cont = v if self._ema_cont is None else (1 - m) * self._ema_cont + m * v

    # ------------------------------------------------------------------ utils
    def _desc_timestep_tensor(self, batch_size: int, num_frame: int) -> torch.Tensor:
        """Fixed descriptor timestep with the same shift/clamp as the critic path."""
        t = torch.full(
            [batch_size, num_frame], self.delta_desc_timestep,
            device=self.device, dtype=torch.float32,
        )
        shift = getattr(self.base_model, "timestep_shift", 1.0)
        if shift > 1:
            t = shift * (t / 1000) / (1 + (shift - 1) * (t / 1000)) * 1000
        return t.clamp(self.base_model.min_step, self.base_model.max_step)

    @torch.no_grad()
    def _teacher_descriptor(
        self,
        chunk: torch.Tensor,
        conditional_dict: dict,
        gradient_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """f^R_k = Phi(x_hat_real_k) from a single no-CFG teacher forward at a
        fixed timestep. CFG is skipped on purpose: the descriptor only needs a
        consistent per-chunk probe of the teacher's denoised estimate."""
        batch_size, num_frame = chunk.shape[:2]
        t = self._desc_timestep_tensor(batch_size, num_frame)
        noisy = self.scheduler.add_noise(
            chunk.detach().flatten(0, 1),
            torch.randn_like(chunk.detach().flatten(0, 1)),
            t.flatten(0, 1),
        ).unflatten(0, (batch_size, num_frame))
        _, pred_real_x0 = self.base_model.real_score(
            noisy_image_or_video=noisy,
            conditional_dict=conditional_dict,
            timestep=t,
        )
        return self._extract_dino_feature(pred_real_x0, gradient_mask, requires_grad=False)

    def _gate_window(self, teacher_disp: torch.Tensor):
        """Paper Eq. 8-9 gate on the per-sequence window Q^R (current excluded)."""
        window = self.state["teacher_disp_window"]
        if len(window) > 0:
            baseline = torch.stack(window).mean()
            w = torch.sigmoid(self.delta_gamma * (baseline + self.delta_tau - teacher_disp))
        else:
            baseline = torch.zeros_like(teacher_disp)
            w = torch.ones_like(teacher_disp)
        window.append(teacher_disp.detach())
        if len(window) > self.delta_window_size:
            del window[0]
        return w, baseline

    def _update_delta_stream(
        self,
        chunk: torch.Tensor,
        chunk_info: Dict[str, Any],
        conditional_dict: dict,
        student_feature: Optional[torch.Tensor] = None,
    ):
        """Advance the per-chunk descriptor stream (Alg. 1 lines 21-25, 29) and
        return (trust_weight, continuity_loss, diagnostics).

        `student_feature` carries gradients on generator chunks; on critic
        chunks it is computed here under no_grad (history only)."""
        gradient_mask = chunk_info.get("gradient_mask", None)

        if student_feature is None:
            student_feature = self._extract_dino_feature(
                chunk, gradient_mask, requires_grad=False
            )
        teacher_feature = self._teacher_descriptor(chunk, conditional_dict, gradient_mask)

        last_student_feature = self.state.get("last_student_feature")
        last_student_delta = self.state.get("last_student_delta")
        last_teacher_feature = self.state.get("last_teacher_feature")

        continuity_loss = torch.tensor(0.0, device=chunk.device, dtype=student_feature.dtype)
        teacher_disp = torch.tensor(0.0, device=chunk.device, dtype=student_feature.dtype)
        trust_weight = torch.tensor(1.0, device=chunk.device, dtype=student_feature.dtype)
        disp_z = 0.0
        baseline = 0.0

        student_delta = None
        # ----- Design 1: adjacent-chunk student momentum (Eq. 7) --------------
        if last_student_feature is not None:
            student_delta = student_feature - last_student_feature
            if last_student_delta is not None:
                continuity_loss = (student_delta - last_student_delta).pow(2).sum(dim=1).mean()

        # ----- Design 2: adjacent-chunk teacher reliability -------------------
        if last_teacher_feature is not None:
            teacher_disp = (teacher_feature - last_teacher_feature).norm(dim=1).mean()
            if self.delta_gate_mode == "window":
                trust_weight, b = self._gate_window(teacher_disp)
                baseline = float(b)
            else:
                trust_weight, disp_z = self._gate_from_displacement(teacher_disp)
                baseline = self._disp_mean

        # Advance caches (all detached history).
        self.state["last_student_feature"] = student_feature.detach()
        self.state["last_student_delta"] = student_delta.detach() if student_delta is not None else None
        self.state["last_teacher_feature"] = teacher_feature.detach()

        diag = {
            "teacher_disp": teacher_disp,
            "trust_weight": trust_weight,
            "disp_z": disp_z,
            "baseline": baseline,
        }
        return trust_weight, continuity_loss, diag

    def _log_stream_line(self, tag, dmd_loss, continuity_loss, diag, total_loss):
        if not dist.is_initialized() or dist.get_rank() == 0:
            scale_txt = f", s={diag['cont_scale']:.3f}" if "cont_scale" in diag else ""
            print(f"[StreamingTrain-Model] Delta Forcing(v3/{tag}): "
                  f"L_DMD={float(dmd_loss):.4f}, L_cont={float(continuity_loss):.4f}{scale_txt}, "
                  f"d^R_k={float(diag['teacher_disp']):.4f}, base={float(diag['baseline']):.4f}, "
                  f"z={float(diag['disp_z']):.2f}, n={self._disp_count}, "
                  f"w_k={float(diag['trust_weight']):.4f}, total={float(total_loss):.4f}")

    # ------------------------------------------------------------- loss paths
    def compute_generator_loss(self,
        chunk: torch.Tensor,
        chunk_info: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        _t_loss_start = time.time()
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
        diag = {"teacher_disp": 0.0, "trust_weight": 1.0, "disp_z": 0.0, "baseline": 0.0}

        if self.enable_switch_aux:
            # Student descriptor WITH gradients (L_cont backprops through it).
            student_feature = self._extract_dino_feature(
                chunk, gradient_mask, requires_grad=True
            )
            trust_weight, continuity_loss, diag = self._update_delta_stream(
                chunk, chunk_info, conditional_dict, student_feature=student_feature
            )
            # Eq. 6 on this (generator) chunk, with L_cont normalized to the
            # DMD loss scale (see _cont_scale).
            self._update_loss_emas(dmd_loss=dmd_loss.detach(), continuity_loss=continuity_loss.detach())
            cont_scale = self._cont_scale()
            total_loss = trust_weight * dmd_loss \
                + self.lambda_cont * (1.0 - trust_weight) * cont_scale * continuity_loss
            diag["cont_scale"] = cont_scale
            self._log_stream_line("gen", dmd_loss, continuity_loss, diag, total_loss)

        dmd_log_dict.update({
            "delta_forcing_enabled": torch.tensor(1 if self.enable_switch_aux else 0, device=chunk.device),
            "delta_continuity_loss": continuity_loss.detach(),
            "delta_teacher_disp": torch.as_tensor(float(diag["teacher_disp"]), device=chunk.device),
            "delta_teacher_baseline": torch.as_tensor(float(diag["baseline"]), device=chunk.device),
            "delta_disp_sigma": torch.tensor(max(self._disp_var, 0.0) ** 0.5, device=chunk.device),
            "delta_disp_z": torch.as_tensor(float(diag["disp_z"]), device=chunk.device),
            "delta_trust_weight": torch.as_tensor(float(diag["trust_weight"]), device=chunk.device),
            "delta_cont_scale": torch.as_tensor(float(diag.get("cont_scale", 1.0)), device=chunk.device),
        })
        dmd_log_dict.update({
            "loss_time": time.time() - _t_loss_start,
            "new_frames_supervised": chunk_info.get("new_frames_generated", chunk.shape[1]),
        })
        return total_loss, dmd_log_dict

    def compute_critic_loss(self, chunk: torch.Tensor, chunk_info: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        # Advance the descriptor stream for this chunk BEFORE the critic loss
        # (no generator gradient here — history/statistics only).
        if self.enable_switch_aux:
            chunk_start_frame = chunk_info["chunk_start_frame"]
            conditional_dict = self._get_current_conditional_dict(chunk_start_frame)
            with torch.no_grad():
                trust_weight, continuity_loss, diag = self._update_delta_stream(
                    chunk.detach(), chunk_info, conditional_dict, student_feature=None
                )
            # Critic chunks contribute to the L_cont scale statistics too.
            self._update_loss_emas(continuity_loss=continuity_loss)
            self._log_stream_line("critic", 0.0, continuity_loss, diag, 0.0)
        return super().compute_critic_loss(chunk, chunk_info)
