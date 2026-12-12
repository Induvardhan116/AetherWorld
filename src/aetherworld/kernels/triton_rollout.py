"""OpenAI Triton fused GPU rollout kernel with automatic PyTorch fallback."""

from __future__ import annotations

from typing import Any

import torch

from aetherworld.models.latent_dynamics import LatentWorldModel
from aetherworld.planner.mpc_planner import RolloutFn

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - CPU / Windows environments without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


def _next_pow2_min16(n: int) -> int:
    p = 16
    while p < n:
        p *= 2
    return p


def _ceil_multiple(n: int, multiple: int) -> int:
    return ((n + multiple - 1) // multiple) * multiple


def _pad_2d(tensor: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    out = torch.zeros((rows, cols), dtype=tensor.dtype, device=tensor.device)
    r, c = tensor.shape
    out[:r, :c] = tensor
    return out.contiguous()


def _pad_1d(tensor: torch.Tensor, size: int) -> torch.Tensor:
    out = torch.zeros((size,), dtype=tensor.dtype, device=tensor.device)
    out[: tensor.shape[0]] = tensor
    return out.contiguous()


if TRITON_AVAILABLE:

    @triton.jit
    def _triton_step_and_score_kernel(
        z0_ptr,
        act_ptr,
        out_latents_ptr,
        out_returns_ptr,
        scratch1_ptr,
        scratch2_ptr,
        w0_z_ptr,
        w0_a_ptr,
        b0_ptr,
        ln1_w_ptr,
        ln1_b_ptr,
        w2_ptr,
        b2_ptr,
        ln2_w_ptr,
        ln2_b_ptr,
        w4_ptr,
        b4_ptr,
        lnz_w_ptr,
        lnz_b_ptr,
        rw0_z_ptr,
        rw0_a_ptr,
        rb0_ptr,
        rw2_ptr,
        rb2_ptr,
        dw0_ptr,
        db0_ptr,
        dw2_ptr,
        db2_ptr,
        num_candidates,
        horizon,
        latent_dim,
        action_dim,
        hidden_dim,
        half_hidden_dim,
        gamma,
        stride_zb,
        stride_zl,
        stride_ab,
        stride_at,
        stride_aa,
        stride_ob,
        stride_ot,
        stride_ol,
        BLOCK_M: tl.constexpr,
        TILE_H: tl.constexpr,
        PAD_L: tl.constexpr,
        PAD_A: tl.constexpr,
        PAD_H: tl.constexpr,
        PAD_HALF_H: tl.constexpr,
    ):
        """Fused tiled parallel horizon rollout + discounted return accumulation kernel."""
        pid = tl.program_id(0)
        offs_b = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_b = offs_b < num_candidates

        offs_l = tl.arange(0, PAD_L)
        offs_a = tl.arange(0, PAD_A)
        offs_tile = tl.arange(0, TILE_H)

        mask_l = offs_l < latent_dim
        mask_a = offs_a < action_dim

        # Load initial latent state z_0: [BLOCK_M, PAD_L]
        z_ptrs = z0_ptr + offs_b[:, None] * stride_zb + offs_l[None, :] * stride_zl
        z = tl.load(z_ptrs, mask=mask_b[:, None] & mask_l[None, :], other=0.0)

        b4 = tl.load(b4_ptr + offs_l)
        lnz_w = tl.load(lnz_w_ptr + offs_l)
        lnz_b = tl.load(lnz_b_ptr + offs_l)
        rb2 = tl.load(rb2_ptr)
        db2 = tl.load(db2_ptr)

        cum_return = tl.zeros((BLOCK_M,), dtype=tl.float32)
        alive = tl.full((BLOCK_M,), 1.0, dtype=tl.float32)
        discount_factor = 1.0

        for t in range(0, horizon):
            # Load action_t: [BLOCK_M, PAD_A]
            a_ptrs = (
                act_ptr
                + offs_b[:, None] * stride_ab
                + t * stride_at
                + offs_a[None, :] * stride_aa
            )
            act_t = tl.load(a_ptrs, mask=mask_b[:, None] & mask_a[None, :], other=0.0)

            # Reward head: reward_head([z, act_t]) tiled across half_hidden_dim
            rew_t = tl.full((BLOCK_M,), 0.0, dtype=tl.float32) + rb2
            for n0 in range(0, PAD_HALF_H, TILE_H):
                offs_hh = n0 + offs_tile
                mask_hh = offs_hh < half_hidden_dim
                rw0z_t = tl.load(rw0_z_ptr + offs_l[:, None] * PAD_HALF_H + offs_hh[None, :])
                rw0a_t = tl.load(rw0_a_ptr + offs_a[:, None] * PAD_HALF_H + offs_hh[None, :])
                rb0_t = tl.load(rb0_ptr + offs_hh)
                rw2_t = tl.load(rw2_ptr + offs_hh)

                r_pre = (
                    tl.dot(z, rw0z_t, allow_tf32=False)
                    + tl.dot(act_t, rw0a_t, allow_tf32=False)
                    + rb0_t[None, :]
                )
                r_pre = tl.where(mask_hh[None, :], r_pre, 0.0)
                r_act = r_pre * tl.sigmoid(r_pre)
                rew_t += tl.sum(r_act * rw2_t[None, :], axis=1)

            # Transition layer 0 + LayerNorm1 + SiLU (tiled over PAD_H)
            sum1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for n0 in range(0, PAD_H, TILE_H):
                offs_n = n0 + offs_tile
                mask_n = offs_n < hidden_dim
                w0z_t = tl.load(w0_z_ptr + offs_l[:, None] * PAD_H + offs_n[None, :])
                w0a_t = tl.load(w0_a_ptr + offs_a[:, None] * PAD_H + offs_n[None, :])
                b0_t = tl.load(b0_ptr + offs_n)

                h1_t = (
                    tl.dot(z, w0z_t, allow_tf32=False)
                    + tl.dot(act_t, w0a_t, allow_tf32=False)
                    + b0_t[None, :]
                )
                h1_t = tl.where(mask_n[None, :], h1_t, 0.0)
                tl.store(
                    scratch1_ptr + offs_b[:, None] * PAD_H + offs_n[None, :],
                    h1_t,
                    mask=mask_b[:, None] & mask_n[None, :],
                )
                sum1 += tl.sum(h1_t, axis=1)
            mean1 = sum1 / hidden_dim

            var1_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for n0 in range(0, PAD_H, TILE_H):
                offs_n = n0 + offs_tile
                mask_n = offs_n < hidden_dim
                h1_t = tl.load(
                    scratch1_ptr + offs_b[:, None] * PAD_H + offs_n[None, :],
                    mask=mask_b[:, None] & mask_n[None, :],
                    other=0.0,
                )
                diff1 = tl.where(mask_n[None, :], h1_t - mean1[:, None], 0.0)
                var1_sum += tl.sum(diff1 * diff1, axis=1)
            inv_std1 = tl.rsqrt(var1_sum / hidden_dim + 1e-5)

            for n0 in range(0, PAD_H, TILE_H):
                offs_n = n0 + offs_tile
                mask_n = offs_n < hidden_dim
                h1_t = tl.load(
                    scratch1_ptr + offs_b[:, None] * PAD_H + offs_n[None, :],
                    mask=mask_b[:, None] & mask_n[None, :],
                    other=0.0,
                )
                ln1_w_t = tl.load(ln1_w_ptr + offs_n)
                ln1_b_t = tl.load(ln1_b_ptr + offs_n)
                h1_norm = (h1_t - mean1[:, None]) * inv_std1[:, None] * ln1_w_t[None, :] + ln1_b_t[None, :]
                h1_norm = tl.where(mask_n[None, :], h1_norm, 0.0)
                h1_act = h1_norm * tl.sigmoid(h1_norm)
                tl.store(
                    scratch1_ptr + offs_b[:, None] * PAD_H + offs_n[None, :],
                    h1_act,
                    mask=mask_b[:, None] & mask_n[None, :],
                )

            # Transition layer 1 + LayerNorm2 + SiLU (tiled over PAD_H x PAD_H)
            sum2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for n0 in range(0, PAD_H, TILE_H):
                offs_n = n0 + offs_tile
                mask_n = offs_n < hidden_dim
                b2_t = tl.load(b2_ptr + offs_n)
                h2_t = tl.zeros((BLOCK_M, TILE_H), dtype=tl.float32) + b2_t[None, :]
                for k0 in range(0, PAD_H, TILE_H):
                    offs_k = k0 + offs_tile
                    mask_k = offs_k < hidden_dim
                    a_k = tl.load(
                        scratch1_ptr + offs_b[:, None] * PAD_H + offs_k[None, :],
                        mask=mask_b[:, None] & mask_k[None, :],
                        other=0.0,
                    )
                    w2_kn = tl.load(w2_ptr + offs_k[:, None] * PAD_H + offs_n[None, :])
                    h2_t += tl.dot(a_k, w2_kn, allow_tf32=False)

                h2_t = tl.where(mask_n[None, :], h2_t, 0.0)
                tl.store(
                    scratch2_ptr + offs_b[:, None] * PAD_H + offs_n[None, :],
                    h2_t,
                    mask=mask_b[:, None] & mask_n[None, :],
                )
                sum2 += tl.sum(h2_t, axis=1)
            mean2 = sum2 / hidden_dim

            var2_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for n0 in range(0, PAD_H, TILE_H):
                offs_n = n0 + offs_tile
                mask_n = offs_n < hidden_dim
                h2_t = tl.load(
                    scratch2_ptr + offs_b[:, None] * PAD_H + offs_n[None, :],
                    mask=mask_b[:, None] & mask_n[None, :],
                    other=0.0,
                )
                diff2 = tl.where(mask_n[None, :], h2_t - mean2[:, None], 0.0)
                var2_sum += tl.sum(diff2 * diff2, axis=1)
            inv_std2 = tl.rsqrt(var2_sum / hidden_dim + 1e-5)

            for n0 in range(0, PAD_H, TILE_H):
                offs_n = n0 + offs_tile
                mask_n = offs_n < hidden_dim
                h2_t = tl.load(
                    scratch2_ptr + offs_b[:, None] * PAD_H + offs_n[None, :],
                    mask=mask_b[:, None] & mask_n[None, :],
                    other=0.0,
                )
                ln2_w_t = tl.load(ln2_w_ptr + offs_n)
                ln2_b_t = tl.load(ln2_b_ptr + offs_n)
                h2_norm = (h2_t - mean2[:, None]) * inv_std2[:, None] * ln2_w_t[None, :] + ln2_b_t[None, :]
                h2_norm = tl.where(mask_n[None, :], h2_norm, 0.0)
                h2_act = h2_norm * tl.sigmoid(h2_norm)
                tl.store(
                    scratch2_ptr + offs_b[:, None] * PAD_H + offs_n[None, :],
                    h2_act,
                    mask=mask_b[:, None] & mask_n[None, :],
                )

            # Transition layer 2 + Residual + latent_norm
            delta_z = tl.zeros((BLOCK_M, PAD_L), dtype=tl.float32) + b4[None, :]
            for k0 in range(0, PAD_H, TILE_H):
                offs_k = k0 + offs_tile
                mask_k = offs_k < hidden_dim
                h2_k = tl.load(
                    scratch2_ptr + offs_b[:, None] * PAD_H + offs_k[None, :],
                    mask=mask_b[:, None] & mask_k[None, :],
                    other=0.0,
                )
                w4_kl = tl.load(w4_ptr + offs_k[:, None] * PAD_L + offs_l[None, :])
                delta_z += tl.dot(h2_k, w4_kl, allow_tf32=False)

            z_raw = z + delta_z
            z_m = tl.where(mask_l[None, :], z_raw, 0.0)
            mean_z = tl.sum(z_m, axis=1) / latent_dim
            diff_z = tl.where(mask_l[None, :], z_m - mean_z[:, None], 0.0)
            var_z = tl.sum(diff_z * diff_z, axis=1) / latent_dim
            z = diff_z * tl.rsqrt(var_z + 1e-5)[:, None] * lnz_w[None, :] + lnz_b[None, :]
            z = tl.where(mask_l[None, :], z, 0.0)

            # Done head: sigmoid(done_head(z_next)) tiled across half_hidden_dim
            done_logit = tl.full((BLOCK_M,), 0.0, dtype=tl.float32) + db2
            for n0 in range(0, PAD_HALF_H, TILE_H):
                offs_hh = n0 + offs_tile
                mask_hh = offs_hh < half_hidden_dim
                dw0_t = tl.load(dw0_ptr + offs_l[:, None] * PAD_HALF_H + offs_hh[None, :])
                db0_t = tl.load(db0_ptr + offs_hh)
                dw2_t = tl.load(dw2_ptr + offs_hh)

                d_pre = tl.dot(z, dw0_t, allow_tf32=False) + db0_t[None, :]
                d_pre = tl.where(mask_hh[None, :], d_pre, 0.0)
                d_act = d_pre * tl.sigmoid(d_pre)
                done_logit += tl.sum(d_act * dw2_t[None, :], axis=1)
            done_prob = tl.sigmoid(done_logit)

            # Store predicted z_next into out_latents[b, t, :]
            out_ptrs = (
                out_latents_ptr
                + offs_b[:, None] * stride_ob
                + t * stride_ot
                + offs_l[None, :] * stride_ol
            )
            tl.store(out_ptrs, z, mask=mask_b[:, None] & mask_l[None, :])

            # Accumulate discounted alive-weighted return
            cum_return = cum_return + discount_factor * alive * rew_t
            alive = alive * (1.0 - done_prob)
            discount_factor = discount_factor * gamma

        tl.store(out_returns_ptr + offs_b, cum_return, mask=mask_b)


class TritonRolloutEngine:
    """Fused OpenAI Triton latent rollout engine with automatic PyTorch fallback."""

    def __init__(
        self,
        world_model: LatentWorldModel,
        prefer_triton: bool = True,
    ) -> None:
        self.world_model = world_model
        self.prefer_triton = prefer_triton

        first_param = next(world_model.parameters())
        self.device = first_param.device
        self._supported_dims = (
            world_model.latent_dim <= 64
            and world_model.hidden_dim <= 512
            and world_model.action_dim <= 32
        )

        self._use_triton = bool(
            prefer_triton
            and TRITON_AVAILABLE
            and torch.cuda.is_available()
            and first_param.is_cuda
            and self._supported_dims
        )
        self.backend_name: str = "triton" if self._use_triton else "pytorch_fallback"
        self._tile_h: int = 32
        self._block_m: int = 16
        self._num_stages: int = 1
        self._num_warps: int = 4
        self._packed_weights: dict[str, Any] = {}

        if self._use_triton:
            props = torch.cuda.get_device_properties(self.device)
            smem_per_block = int(getattr(props, "shared_memory_per_block", 49152))
            self._block_m = 16 if smem_per_block <= 65536 else 32
            self.refresh_weights()

    def refresh_weights(self) -> None:
        """Pack and transpose world_model weights onto GPU for the Triton kernel."""
        if not self._use_triton:
            return

        wm = self.world_model
        l_dim = wm.latent_dim
        a_dim = wm.action_dim
        h_dim = wm.hidden_dim
        hh_dim = h_dim // 2

        pad_l = _next_pow2_min16(l_dim)
        pad_a = _next_pow2_min16(a_dim)
        pad_h = _ceil_multiple(h_dim, self._tile_h)
        pad_hh = _ceil_multiple(hh_dim, self._tile_h)

        with torch.no_grad():
            w0 = wm.transition_net[0].weight.detach().float()  # (H, L+A)
            b0 = wm.transition_net[0].bias.detach().float()
            ln1_w = wm.transition_net[1].weight.detach().float()
            ln1_b = wm.transition_net[1].bias.detach().float()
            w2 = wm.transition_net[3].weight.detach().float()
            b2 = wm.transition_net[3].bias.detach().float()
            ln2_w = wm.transition_net[4].weight.detach().float()
            ln2_b = wm.transition_net[4].bias.detach().float()
            w4 = wm.transition_net[6].weight.detach().float()
            b4 = wm.transition_net[6].bias.detach().float()
            lnz_w = wm.latent_norm.weight.detach().float()
            lnz_b = wm.latent_norm.bias.detach().float()

            rw0 = wm.reward_head[0].weight.detach().float()  # (H//2, L+A)
            rb0 = wm.reward_head[0].bias.detach().float()
            rw2 = wm.reward_head[2].weight.detach().float().squeeze(0)  # (H//2,)
            rb2 = wm.reward_head[2].bias.detach().float().reshape(())

            dw0 = wm.done_head[0].weight.detach().float()  # (H//2, L)
            db0 = wm.done_head[0].bias.detach().float()
            dw2 = wm.done_head[2].weight.detach().float().squeeze(0)  # (H//2,)
            db2 = wm.done_head[2].bias.detach().float().reshape(())

            self._packed_weights = {
                "pad_l": pad_l,
                "pad_a": pad_a,
                "pad_h": pad_h,
                "pad_hh": pad_hh,
                "w0_z": _pad_2d(w0[:, :l_dim].t(), pad_l, pad_h),
                "w0_a": _pad_2d(w0[:, l_dim:].t(), pad_a, pad_h),
                "b0": _pad_1d(b0, pad_h),
                "ln1_w": _pad_1d(ln1_w, pad_h),
                "ln1_b": _pad_1d(ln1_b, pad_h),
                "w2": _pad_2d(w2.t(), pad_h, pad_h),
                "b2": _pad_1d(b2, pad_h),
                "ln2_w": _pad_1d(ln2_w, pad_h),
                "ln2_b": _pad_1d(ln2_b, pad_h),
                "w4": _pad_2d(w4.t(), pad_h, pad_l),
                "b4": _pad_1d(b4, pad_l),
                "lnz_w": _pad_1d(lnz_w, pad_l),
                "lnz_b": _pad_1d(lnz_b, pad_l),
                "rw0_z": _pad_2d(rw0[:, :l_dim].t(), pad_l, pad_hh),
                "rw0_a": _pad_2d(rw0[:, l_dim:].t(), pad_a, pad_hh),
                "rb0": _pad_1d(rb0, pad_hh),
                "rw2": _pad_1d(rw2, pad_hh),
                "rb2": rb2.contiguous(),
                "dw0": _pad_2d(dw0.t(), pad_l, pad_hh),
                "db0": _pad_1d(db0, pad_hh),
                "dw2": _pad_1d(dw2, pad_hh),
                "db2": db2.contiguous(),
            }

    def rollout(
        self,
        z_0: torch.Tensor,
        action_sequences: torch.Tensor,
        gamma: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Execute batched latent rollouts via Triton GPU kernel or PyTorch fallback."""
        if (
            not self._use_triton
            or not z_0.is_cuda
            or not action_sequences.is_cuda
            or z_0.requires_grad
            or action_sequences.requires_grad
        ):
            return self.world_model.rollout_latent(z_0, action_sequences, gamma=gamma)

        if action_sequences.ndim != 3:
            raise ValueError(
                f"action_sequences must be 3D [num_candidates, horizon, action_dim], "
                f"got shape {tuple(action_sequences.shape)}"
            )

        num_candidates, horizon, act_dim = action_sequences.shape
        if act_dim != self.world_model.action_dim:
            raise ValueError(
                f"Expected action_dim={self.world_model.action_dim}, got {act_dim}"
            )

        if z_0.ndim == 1:
            z0_batch = z_0.unsqueeze(0).expand(num_candidates, -1).contiguous()
        elif z_0.ndim == 2 and z_0.shape[0] == 1:
            z0_batch = z_0.expand(num_candidates, -1).contiguous()
        elif z_0.ndim == 2 and z_0.shape[0] == num_candidates:
            z0_batch = z_0.contiguous()
        else:
            raise ValueError(
                f"Incompatible z_0 shape {tuple(z_0.shape)} for {num_candidates} candidates"
            )

        z0_f = z0_batch.float()
        act_f = action_sequences.contiguous().float()
        out_latents = torch.empty(
            (num_candidates, horizon, self.world_model.latent_dim),
            dtype=torch.float32,
            device=z0_f.device,
        )
        out_returns = torch.empty(
            (num_candidates,),
            dtype=torch.float32,
            device=z0_f.device,
        )

        pw = self._packed_weights
        scratch1 = torch.empty(
            (num_candidates, pw["pad_h"]),
            dtype=torch.float32,
            device=z0_f.device,
        )
        scratch2 = torch.empty(
            (num_candidates, pw["pad_h"]),
            dtype=torch.float32,
            device=z0_f.device,
        )

        grid = (triton.cdiv(num_candidates, self._block_m),)
        discount = float(self.world_model.gamma if gamma is None else gamma)

        try:
            _triton_step_and_score_kernel[grid](
                z0_f,
                act_f,
                out_latents,
                out_returns,
                scratch1,
                scratch2,
                pw["w0_z"],
                pw["w0_a"],
                pw["b0"],
                pw["ln1_w"],
                pw["ln1_b"],
                pw["w2"],
                pw["b2"],
                pw["ln2_w"],
                pw["ln2_b"],
                pw["w4"],
                pw["b4"],
                pw["lnz_w"],
                pw["lnz_b"],
                pw["rw0_z"],
                pw["rw0_a"],
                pw["rb0"],
                pw["rw2"],
                pw["rb2"],
                pw["dw0"],
                pw["db0"],
                pw["dw2"],
                pw["db2"],
                num_candidates,
                horizon,
                self.world_model.latent_dim,
                self.world_model.action_dim,
                self.world_model.hidden_dim,
                self.world_model.hidden_dim // 2,
                discount,
                z0_f.stride(0),
                z0_f.stride(1),
                act_f.stride(0),
                act_f.stride(1),
                act_f.stride(2),
                out_latents.stride(0),
                out_latents.stride(1),
                out_latents.stride(2),
                BLOCK_M=self._block_m,
                TILE_H=self._tile_h,
                PAD_L=pw["pad_l"],
                PAD_A=pw["pad_a"],
                PAD_H=pw["pad_h"],
                PAD_HALF_H=pw["pad_hh"],
                num_stages=self._num_stages,
                num_warps=self._num_warps,
            )
        except Exception:
            self._use_triton = False
            self.backend_name = "pytorch_fallback"
            return self.world_model.rollout_latent(z_0, action_sequences, gamma=gamma)

        return out_latents, out_returns

    def __call__(
        self,
        z_0: torch.Tensor,
        action_sequences: torch.Tensor,
        gamma: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rollout(z_0, action_sequences, gamma=gamma)


def make_rollout_fn(
    world_model: LatentWorldModel,
    prefer_triton: bool = True,
) -> RolloutFn:
    """Create a rollout callable compatible with ParallelMPCPlanner(..., rollout_fn=...)."""
    engine = TritonRolloutEngine(world_model=world_model, prefer_triton=prefer_triton)
    return engine
