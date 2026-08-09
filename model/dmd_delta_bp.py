# Adopted from https://github.com/guandeh17/Self-Forcing
# SPDX-License-Identifier: Apache-2.0
import torch.nn.functional as F
from typing import Optional, Tuple
import torch
import time

from model.base import SelfForcingModel
from utils.memory import log_gpu_memory
import torch.distributed as dist
from utils.debug_option import DEBUG, LOG_GPU_MEMORY


class DMDDelta(SelfForcingModel):
    def __init__(self, args, device):
        """
        Initialize the DMD (Distribution Matching Distillation) module.
        This class is self-contained and compute generator and fake score losses
        in the forward pass.
        """
        super().__init__(args, device)
        self.num_frame_per_block = getattr(args, "num_frame_per_block", 1)
        self.same_step_across_blocks = getattr(args, "same_step_across_blocks", True)
        self.min_num_training_frames = getattr(args, "min_num_training_frames", 21)
        self.num_training_frames = getattr(args, "num_training_frames", 21)

        if self.num_frame_per_block > 1:
            self.generator.model.num_frame_per_block = self.num_frame_per_block

        self.independent_first_frame = getattr(args, "independent_first_frame", False)
        if self.independent_first_frame:
            self.generator.model.independent_first_frame = True
        if args.gradient_checkpointing:
            self.generator.enable_gradient_checkpointing()
            self.fake_score.enable_gradient_checkpointing()

        # this will be init later with fsdp-wrapped modules
        self.inference_pipeline: SelfForcingTrainingPipeline = None

        # Step 2: Initialize all dmd hyperparameters
        self.num_train_timestep = args.num_train_timestep
        self.min_step = int(0.02 * self.num_train_timestep)
        self.max_step = int(0.98 * self.num_train_timestep)
        if hasattr(args, "real_guidance_scale"):
            self.real_guidance_scale = args.real_guidance_scale
            self.fake_guidance_scale = args.fake_guidance_scale
        else:
            self.real_guidance_scale = args.guidance_scale
            self.fake_guidance_scale = 0.0
        self.timestep_shift = getattr(args, "timestep_shift", 1.0)
        self.ts_schedule = getattr(args, "ts_schedule", True)
        self.ts_schedule_max = getattr(args, "ts_schedule_max", False)
        self.min_score_timestep = getattr(args, "min_score_timestep", 0)

        if getattr(self.scheduler, "alphas_cumprod", None) is not None:
            self.scheduler.alphas_cumprod = self.scheduler.alphas_cumprod.to(device)
        else:
            self.scheduler.alphas_cumprod = None

        # NOTE(YH): added for switch delta
        # ===== Switch-aware Delta DMD =====
        self.enable_switch_delta_dmd = getattr(args, "enable_switch_delta_dmd", True)

        # number of chunks after switch to supervise
        self.switch_delta_num_chunks = getattr(args, "switch_delta_num_chunks", 4)

        # chunk size in frames; default fallback to num_frame_per_block
        self.switch_chunk_size = getattr(
            args, "switch_chunk_size", max(1, self.num_frame_per_block)
        )

        # weights
        self.switch_delta_weight = getattr(args, "switch_delta_weight", 1.0)
        self.switch_cont_weight = getattr(args, "switch_cont_weight", 0.25)

        # delta decay: w_k = exp(-decay * k)
        self.switch_delta_decay = getattr(args, "switch_delta_decay", 0.7)

        # use global delta for first chunk and local delta for later chunks
        self.switch_use_global_first = getattr(args, "switch_use_global_first", True)

        # feature mode: "mean" or "pool"
        self.switch_feature_mode = getattr(args, "switch_feature_mode", "mean")

        # optional latent detach flags
        self.teacher_delta_detach = getattr(args, "teacher_delta_detach", True)

    def _compute_kl_grad(
        self, noisy_image_or_video: torch.Tensor,
        estimated_clean_image_or_video: torch.Tensor,
        timestep: torch.Tensor,
        conditional_dict: dict, unconditional_dict: dict,
        normalization: bool = True
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the KL grad (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - noisy_image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - estimated_clean_image_or_video: a tensor with shape [B, F, C, H, W] representing the estimated clean image or video.
            - timestep: a tensor with shape [B, F] containing the randomly generated timestep.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - normalization: a boolean indicating whether to normalize the gradient.
        Output:
            - kl_grad: a tensor representing the KL grad.
            - kl_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        # Step 1: Compute the fake score
        _, pred_fake_image_cond = self.fake_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep
        )

        if self.fake_guidance_scale != 0.0:
            _, pred_fake_image_uncond = self.fake_score(
                noisy_image_or_video=noisy_image_or_video,
                conditional_dict=unconditional_dict,
                timestep=timestep
            )
            pred_fake_image = pred_fake_image_cond + (
                pred_fake_image_cond - pred_fake_image_uncond
            ) * self.fake_guidance_scale
        else:
            pred_fake_image = pred_fake_image_cond

        # Step 2: Compute the real score
        # We compute the conditional and unconditional prediction
        # and add them together to achieve cfg (https://arxiv.org/abs/2207.12598)
        _, pred_real_image_cond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=conditional_dict,
            timestep=timestep
        )

        _, pred_real_image_uncond = self.real_score(
            noisy_image_or_video=noisy_image_or_video,
            conditional_dict=unconditional_dict,
            timestep=timestep
        )

        pred_real_image = pred_real_image_cond + (
            pred_real_image_cond - pred_real_image_uncond
        ) * self.real_guidance_scale

        # Step 3: Compute the DMD gradient (DMD paper eq. 7).
        grad = (pred_fake_image - pred_real_image)

        # TODO: Change the normalizer for causal teacher
        if normalization:
            # Step 4: Gradient normalization (DMD paper eq. 8).
            p_real = (estimated_clean_image_or_video - pred_real_image)
            normalizer = torch.abs(p_real).mean(dim=[1, 2, 3, 4], keepdim=True)
            grad = grad / normalizer
        grad = torch.nan_to_num(grad)

        return grad, {
            "dmdtrain_gradient_norm": torch.mean(torch.abs(grad)).detach(),
            "timestep": timestep.detach(),
            "pred_real_image": pred_real_image.detach(),
            "pred_fake_image": pred_fake_image.detach(),
        }

    def compute_distribution_matching_loss(
        self,
        image_or_video: torch.Tensor,
        conditional_dict: dict,
        unconditional_dict: dict,
        gradient_mask: Optional[torch.Tensor] = None,
        denoised_timestep_from: int = 0,
        denoised_timestep_to: int = 0
    ) -> Tuple[torch.Tensor, dict]:
        """
        Compute the DMD loss (eq 7 in https://arxiv.org/abs/2311.18828).
        Input:
            - image_or_video: a tensor with shape [B, F, C, H, W] where the number of frame is 1 for images.
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - gradient_mask: a boolean tensor with the same shape as image_or_video indicating which pixels to compute loss .
        Output:
            - dmd_loss: a scalar tensor representing the DMD loss.
            - dmd_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        original_latent = image_or_video

        batch_size, num_frame = image_or_video.shape[:2]

        with torch.no_grad():
            # Step 1: Randomly sample timestep based on the given schedule and corresponding noise
            min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
            max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
            timestep = self._get_timestep(
                min_timestep,
                max_timestep,
                batch_size,
                num_frame,
                self.num_frame_per_block,
                uniform_timestep=True
            )

            # TODO:should we change it to `timestep = self.scheduler.timesteps[timestep]`?
            if self.timestep_shift > 1:
                timestep = self.timestep_shift * \
                    (timestep / 1000) / \
                    (1 + (self.timestep_shift - 1) * (timestep / 1000)) * 1000
            timestep = timestep.clamp(self.min_step, self.max_step)

            noise = torch.randn_like(image_or_video)
            noisy_latent = self.scheduler.add_noise(
                image_or_video.flatten(0, 1),
                noise.flatten(0, 1),
                timestep.flatten(0, 1)
            ).detach().unflatten(0, (batch_size, num_frame))

            # Step 2: Compute the KL grad
            grad, dmd_log_dict = self._compute_kl_grad(
                noisy_image_or_video=noisy_latent,
                estimated_clean_image_or_video=original_latent,
                timestep=timestep,
                conditional_dict=conditional_dict,
                unconditional_dict=unconditional_dict
            )

        if gradient_mask is not None:
            dmd_loss = 0.5 * F.mse_loss(original_latent.double(
            )[gradient_mask], (original_latent.double() - grad.double()).detach()[gradient_mask], reduction="mean")
        else:
            dmd_loss = 0.5 * F.mse_loss(original_latent.double(
            ), (original_latent.double() - grad.double()).detach(), reduction="mean")
        return dmd_loss, dmd_log_dict

    def generator_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and compute the DMD loss.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - generator_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        if (not dist.is_initialized() or dist.get_rank() == 0) and LOG_GPU_MEMORY:
            log_gpu_memory(f"Generator loss: Before generator unroll", device=self.device, rank=dist.get_rank())
        # Step 1: Unroll generator to obtain fake videos
        slice_last_frames = getattr(self.args, "slice_last_frames", 21)
        _t_gen_start = time.time()
        if DEBUG and dist.get_rank() == 0:
            print(f"generator_rollout")
        pred_image, gradient_mask, denoised_timestep_from, denoised_timestep_to = self._run_generator(
            image_or_video_shape=image_or_video_shape,
            conditional_dict=conditional_dict,
            initial_latent=initial_latent,
            slice_last_frames=slice_last_frames
        )
        if dist.get_rank() == 0 and DEBUG:
            print(f"pred_image: {pred_image.shape}")
            if gradient_mask is not None:   
                print(f"gradient_mask: {gradient_mask[0, :, 0, 0, 0]}")
            else:
                print(f"gradient_mask: None")
        gen_time = time.time() - _t_gen_start
        if (not dist.is_initialized() or dist.get_rank() == 0) and LOG_GPU_MEMORY:
            log_gpu_memory(f"Generator loss: After generator unroll", device=self.device, rank=dist.get_rank())
        # Step 2: Compute the DMD loss
        _t_loss_start = time.time()
        dmd_loss, dmd_log_dict = self.compute_distribution_matching_loss(
            image_or_video=pred_image,
            conditional_dict=conditional_dict,
            unconditional_dict=unconditional_dict,
            gradient_mask=gradient_mask,
            denoised_timestep_from=denoised_timestep_from,
            denoised_timestep_to=denoised_timestep_to
        )
        
        total_loss = dmd_loss

        # Optional: switch-aware multi-chunk delta DMD
        fake_latent = dmd_log_dict["pred_fake_image"]
        real_latent = dmd_log_dict["pred_real_image"]
        if self.enable_switch_delta_dmd:
            switch_loss, switch_log_dict = self.compute_switch_rollout_loss(
                student_video=fake_latent,
                teacher_video=real_latent,
                conditional_dict=conditional_dict,
            )
            total_loss = total_loss + switch_loss
            dmd_log_dict.update(switch_log_dict)
        else:
            dmd_log_dict.update({
                "switch_loss": torch.tensor(0.0, device=pred_image.device),
                "switch_delta_loss": torch.tensor(0.0, device=pred_image.device),
                "switch_cont_loss": torch.tensor(0.0, device=pred_image.device),
                "switch_valid_samples": torch.tensor(0, device=pred_image.device),
            })
            
        try:
            loss_val = total_loss.item()
        except Exception:
            loss_val = float('nan')
        loss_time = time.time() - _t_loss_start

        dmd_log_dict.update({
            "gen_time": gen_time,
            "loss_time": loss_time,
            "total_generator_loss": torch.tensor(loss_val, device=self.device)
        })

        return total_loss, dmd_log_dict

    def critic_loss(
        self,
        image_or_video_shape,
        conditional_dict: dict,
        unconditional_dict: dict,
        clean_latent: torch.Tensor,
        initial_latent: torch.Tensor = None
    ) -> Tuple[torch.Tensor, dict]:
        """
        Generate image/videos from noise and train the critic with generated samples.
        The noisy input to the generator is backward simulated.
        This removes the need of any datasets during distillation.
        See Sec 4.5 of the DMD2 paper (https://arxiv.org/abs/2405.14867) for details.
        Input:
            - image_or_video_shape: a list containing the shape of the image or video [B, F, C, H, W].
            - conditional_dict: a dictionary containing the conditional information (e.g. text embeddings, image embeddings).
            - unconditional_dict: a dictionary containing the unconditional information (e.g. null/negative text embeddings, null/negative image embeddings).
            - clean_latent: a tensor containing the clean latents [B, F, C, H, W]. Need to be passed when no backward simulation is used.
        Output:
            - loss: a scalar tensor representing the generator loss.
            - critic_log_dict: a dictionary containing the intermediate tensors for logging.
        """
        if (not dist.is_initialized() or dist.get_rank() == 0) and LOG_GPU_MEMORY:
            log_gpu_memory(f"Critic loss: Before generator unroll", device=self.device, rank=dist.get_rank())
        slice_last_frames = getattr(self.args, "slice_last_frames", 21)
        # Step 1: Run generator on backward simulated noisy input
        _t_gen_start = time.time()
        with torch.no_grad():
            if DEBUG and dist.get_rank() == 0:
                print(f"critic_rollout")
            generated_image, _, denoised_timestep_from, denoised_timestep_to = self._run_generator(
                image_or_video_shape=image_or_video_shape,
                conditional_dict=conditional_dict,
                initial_latent=initial_latent,
                slice_last_frames=slice_last_frames
            )
        if dist.get_rank() == 0 and DEBUG:
            print(f"pred_image: {generated_image.shape}")
        gen_time = time.time() - _t_gen_start
        batch_size, num_frame = generated_image.shape[:2]
        if (not dist.is_initialized() or dist.get_rank() == 0) and LOG_GPU_MEMORY:
            log_gpu_memory(f"Critic loss: After generator unroll", device=self.device, rank=dist.get_rank())
        _t_loss_start = time.time()

        # Step 2: Compute the fake prediction
        min_timestep = denoised_timestep_to if self.ts_schedule and denoised_timestep_to is not None else self.min_score_timestep
        max_timestep = denoised_timestep_from if self.ts_schedule_max and denoised_timestep_from is not None else self.num_train_timestep
        critic_timestep = self._get_timestep(
            min_timestep,
            max_timestep,
            batch_size,
            num_frame,
            self.num_frame_per_block,
            uniform_timestep=True
        )

        if self.timestep_shift > 1:
            critic_timestep = self.timestep_shift * \
                (critic_timestep / 1000) / (1 + (self.timestep_shift - 1) * (critic_timestep / 1000)) * 1000

        critic_timestep = critic_timestep.clamp(self.min_step, self.max_step)

        critic_noise = torch.randn_like(generated_image)
        noisy_generated_image = self.scheduler.add_noise(
            generated_image.flatten(0, 1),
            critic_noise.flatten(0, 1),
            critic_timestep.flatten(0, 1)
        ).unflatten(0, (batch_size, num_frame))

        _, pred_fake_image = self.fake_score(
            noisy_image_or_video=noisy_generated_image,
            conditional_dict=conditional_dict,
            timestep=critic_timestep
        )

        # Step 3: Compute the denoising loss for the fake critic
        if self.args.denoising_loss_type == "flow":
            from utils.wan_wrapper import WanDiffusionWrapper
            flow_pred = WanDiffusionWrapper._convert_x0_to_flow_pred(
                scheduler=self.scheduler,
                x0_pred=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            )
            pred_fake_noise = None
        else:
            flow_pred = None
            pred_fake_noise = self.scheduler.convert_x0_to_noise(
                x0=pred_fake_image.flatten(0, 1),
                xt=noisy_generated_image.flatten(0, 1),
                timestep=critic_timestep.flatten(0, 1)
            ).unflatten(0, (batch_size, num_frame))

        denoising_loss = self.denoising_loss_func(
            x=generated_image.flatten(0, 1),
            x_pred=pred_fake_image.flatten(0, 1),
            noise=critic_noise.flatten(0, 1),
            noise_pred=pred_fake_noise,
            alphas_cumprod=self.scheduler.alphas_cumprod,
            timestep=critic_timestep.flatten(0, 1),
            flow_pred=flow_pred
        )

        try:
            loss_val = denoising_loss.item()
        except Exception:
            loss_val = float('nan')
        loss_time = time.time() - _t_loss_start
        if (not dist.is_initialized() or dist.get_rank() == 0) and LOG_GPU_MEMORY:
            log_gpu_memory(f"Critic loss: After denoising loss", device=self.device, rank=dist.get_rank())
        # print(f"[CriticLoss] loss {loss_val} | gen_time {gen_time:.3f}s | loss_time {loss_time:.3f}s")


        # Step 5: Debugging Log
        critic_log_dict = {
            "critic_timestep": critic_timestep.detach(),
            "gen_time": gen_time,
            "loss_time": loss_time
        }

        return denoising_loss, critic_log_dict


    # NOTE(YH): added
    def _infer_switch_frame_idx(
        self,
        conditional_dict: dict,
        num_frames: int,
        device: torch.device
    ) -> Optional[torch.Tensor]:
        """
        Return:
            switch_frame_idx: LongTensor [B]
            meaning the first frame index of the new prompt region.
        Supported keys in conditional_dict:
            - "switch_frame_idx": [B]
            - "switch_mask": [B, F], where 1 means after-switch region
        """
        if conditional_dict is None:
            return None

        if "switch_frame_idx" in conditional_dict and conditional_dict["switch_frame_idx"] is not None:
            idx = conditional_dict["switch_frame_idx"]
            if not torch.is_tensor(idx):
                idx = torch.tensor(idx, device=device, dtype=torch.long)
            else:
                idx = idx.to(device=device, dtype=torch.long)
            return idx

        if "switch_mask" in conditional_dict and conditional_dict["switch_mask"] is not None:
            mask = conditional_dict["switch_mask"]
            if not torch.is_tensor(mask):
                mask = torch.tensor(mask, device=device)
            mask = mask.to(device=device)
            if mask.dim() != 2 or mask.shape[1] != num_frames:
                return None

            # first True position; if no switch exists, mark as invalid with num_frames
            idx_list = []
            for b in range(mask.shape[0]):
                pos = torch.nonzero(mask[b] > 0, as_tuple=False)
                if pos.numel() == 0:
                    idx_list.append(num_frames)
                else:
                    idx_list.append(int(pos[0, 0].item()))
            return torch.tensor(idx_list, device=device, dtype=torch.long)

        return None


    def _chunkify_video(
        self,
        video: torch.Tensor,
        chunk_size: int
    ) -> Tuple[torch.Tensor, int]:
        """
        video: [B, F, C, H, W]
        return:
            chunks: [B, N, chunk_size, C, H, W]  (truncate tail if needed)
            valid_num_frames: int
        """
        B, F, C, H, W = video.shape
        valid_num_frames = (F // chunk_size) * chunk_size
        if valid_num_frames == 0:
            raise ValueError(f"Not enough frames={F} for chunk_size={chunk_size}.")
        video = video[:, :valid_num_frames]
        N = valid_num_frames // chunk_size
        chunks = video.view(B, N, chunk_size, C, H, W)
        return chunks, valid_num_frames


    def _extract_chunk_feature(
        self,
        chunk_tensor: torch.Tensor
    ) -> torch.Tensor:
        """
        chunk_tensor: [B, N, T, C, H, W]
        return:
            feat: [B, N, C]
        Very lightweight latent feature extractor.
        """
        if self.switch_feature_mode == "mean":
            # average over time and space
            feat = chunk_tensor.mean(dim=[2, 4, 5])  # [B, N, C]
        elif self.switch_feature_mode == "pool":
            # spatial mean + temporal mean, same as mean for now; left for extension
            feat = chunk_tensor.mean(dim=[2, 4, 5])  # [B, N, C]
        else:
            raise ValueError(f"Unknown switch_feature_mode: {self.switch_feature_mode}")
        return feat


    def _compute_switch_chunk_idx(
        self,
        switch_frame_idx: torch.Tensor,
        chunk_size: int,
        num_chunks: int
    ) -> torch.Tensor:
        """
        switch_frame_idx: [B]
        return switch_chunk_idx: [B]
        """
        switch_chunk_idx = torch.div(
            switch_frame_idx, chunk_size, rounding_mode="floor"
        )
        switch_chunk_idx = switch_chunk_idx.clamp(min=0, max=num_chunks)
        return switch_chunk_idx


    def _exp_decay_weight(self, k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """
        k starts from 0
        """
        return torch.exp(torch.tensor(
            -self.switch_delta_decay * float(k),
            device=device,
            dtype=dtype
        ))


    def _masked_mean(self, x: torch.Tensor, mask: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """
        x: [B]
        mask: [B] in {0,1}
        """
        mask = mask.to(dtype=x.dtype)
        denom = mask.sum().clamp_min(eps)
        return (x * mask).sum() / denom


    def compute_switch_rollout_loss(
        self,
        student_video: torch.Tensor,
        teacher_video: Optional[torch.Tensor],
        conditional_dict: dict,
    ) -> Tuple[torch.Tensor, dict]:
        """
        student_video: [B, F, C, H, W]
        teacher_video: [B, F, C, H, W] or None
        conditional_dict must provide either:
            - switch_frame_idx [B]
            - switch_mask [B, F]
        Returns:
            total_switch_loss, log_dict
        """
        if teacher_video is None:
            zero = student_video.new_zeros(())
            return zero, {"switch_loss": zero.detach(), "switch_valid_samples": torch.tensor(0, device=student_video.device)}

        B, F, C, H, W = student_video.shape
        device = student_video.device
        dtype = student_video.dtype
        chunk_size = self.switch_chunk_size

        switch_frame_idx = self._infer_switch_frame_idx(
            conditional_dict=conditional_dict,
            num_frames=F,
            device=device
        )
        if switch_frame_idx is None:
            zero = student_video.new_zeros(())
            return zero, {"switch_loss": zero.detach(), "switch_valid_samples": torch.tensor(0, device=device)}

        # chunkify
        student_chunks, valid_num_frames = self._chunkify_video(student_video, chunk_size)
        teacher_chunks, _ = self._chunkify_video(teacher_video, chunk_size)

        num_chunks = student_chunks.shape[1]

        # adjust switch indices in case original F was truncated
        switch_frame_idx = switch_frame_idx.clamp(min=0, max=valid_num_frames)
        switch_chunk_idx = self._compute_switch_chunk_idx(
            switch_frame_idx=switch_frame_idx,
            chunk_size=chunk_size,
            num_chunks=num_chunks
        )

        # chunk-level features: [B, N, C]
        feat_s = self._extract_chunk_feature(student_chunks)
        feat_t = self._extract_chunk_feature(teacher_chunks)
        if self.teacher_delta_detach:
            feat_t = feat_t.detach()

        total_delta_loss = student_video.new_zeros(())
        total_cont_loss = student_video.new_zeros(())
        total_valid = 0

        # We supervise chunks in [switch_chunk_idx, switch_chunk_idx + K - 1]
        K = self.switch_delta_num_chunks

        for k in range(K):
            w_k = self._exp_decay_weight(k, device=device, dtype=dtype)

            # target chunk index for each sample
            curr_idx = switch_chunk_idx + k

            # valid if:
            # 1) switch exists before end
            # 2) curr_idx in range
            # 3) for global first, need prev chunk
            valid = (switch_chunk_idx < num_chunks) & (curr_idx < num_chunks)

            if k == 0 and self.switch_use_global_first:
                valid = valid & (switch_chunk_idx > 0)
            elif k > 0:
                valid = valid & (switch_chunk_idx > 0) & ((curr_idx - 1) >= 0)

            if valid.sum() == 0:
                continue

            batch_ids = torch.arange(B, device=device)[valid]
            curr_valid_idx = curr_idx[valid]

            # ---------- Delta loss ----------
            if k == 0 and self.switch_use_global_first:
                prev_idx = switch_chunk_idx[valid] - 1

                # global delta: relative to chunk before switch
                s_delta = feat_s[batch_ids, curr_valid_idx] - feat_s[batch_ids, prev_idx]
                t_delta = feat_t[batch_ids, curr_valid_idx] - feat_t[batch_ids, prev_idx]
            else:
                prev_local_idx = curr_valid_idx - 1

                # local delta: relative to previous chunk
                s_delta = feat_s[batch_ids, curr_valid_idx] - feat_s[batch_ids, prev_local_idx]
                t_delta = feat_t[batch_ids, curr_valid_idx] - feat_t[batch_ids, prev_local_idx]

            delta_loss_k = F.mse_loss(s_delta, t_delta, reduction="mean")
            total_delta_loss = total_delta_loss + w_k * delta_loss_k

            # ---------- Continuity loss ----------
            # simple second-order smoothness on student trajectory:
            # || (x_k - x_{k-1}) - (x_{k-1} - x_{k-2}) ||
            # only for k>=1 and when indices exist
            if k >= 1:
                idx_k = curr_valid_idx
                idx_km1 = curr_valid_idx - 1
                idx_km2 = curr_valid_idx - 2
                valid_cont = idx_km2 >= 0

                if valid_cont.any():
                    b2 = batch_ids[valid_cont]
                    i_k = idx_k[valid_cont]
                    i_km1 = idx_km1[valid_cont]
                    i_km2 = idx_km2[valid_cont]

                    vel_1 = feat_s[b2, i_k] - feat_s[b2, i_km1]
                    vel_0 = feat_s[b2, i_km1] - feat_s[b2, i_km2]
                    cont_loss_k = F.mse_loss(vel_1, vel_0, reduction="mean")
                    total_cont_loss = total_cont_loss + w_k * cont_loss_k

            total_valid += int(valid.sum().item())

        total_switch_loss = (
            self.switch_delta_weight * total_delta_loss +
            self.switch_cont_weight * total_cont_loss
        )

        log_dict = {
            "switch_loss": total_switch_loss.detach(),
            "switch_delta_loss": total_delta_loss.detach(),
            "switch_cont_loss": total_cont_loss.detach(),
            "switch_valid_samples": torch.tensor(total_valid, device=device),
        }
        return total_switch_loss, log_dict