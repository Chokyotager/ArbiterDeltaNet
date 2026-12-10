"""Exact 4D-Factorised ArbiterDeltaNet + Gated DeltaNet-2 (GDN-2) Mixer.

Supports both:
- Standard ArbiterDeltaNet (tied scalar beta_t per head), and
- Gated DeltaNet-2 (decoupled channel-wise erase gate b_t on keys and write gate w_t on values,
  following Hatamizadeh, Choi & Kautz, NeurIPS 2026, arXiv:2605.22791).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _l2_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _rms_norm(x: Tensor, w: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


@dataclass(frozen=True)
class ArbiterGDN2Config:
    d_model: int
    n_heads: int = 4
    n_layers: int = 2
    window_size: int = 75
    chunk_size: int = 64
    use_window: bool = True
    use_gdn2: bool = True         # True: channel-wise decoupled (b_t, w_t); False: scalar beta_t
    use_nerr: bool = True         # Surprise modulation from Tier-1 window error
    causal_nerr: bool = True      # Strip lag-0 self-attention from window error
    use_sink_gate: bool = True    # True: blend via s_t * r_t; False: unconstrained r_t
    use_fgate: bool = True        # True: dual-timescale slow + flush; False: slow only
    ring_dtype: torch.dtype = torch.bfloat16
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.n_heads < 1:
            raise ValueError(f"n_heads ({self.n_heads}) must be >= 1.")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if self.window_size < 1 or self.chunk_size < 1 or self.n_layers < 1:
            raise ValueError("window_size, chunk_size, and n_layers must be >= 1.")
        if self.chunk_size * 0.5 > 64.0:
            raise ValueError(
                f"chunk_size * 0.5 = {self.chunk_size * 0.5:.1f} exceeds "
                "FP32 safe ceiling (64.0) for _delta_chunk_forward."
            )


class ArbiterGDN2State(NamedTuple):
    S: Tensor               # (B, H, E, E) float32
    k_ring: Tensor | None   # (B, W, H, E) ring_dtype or None
    v_ring: Tensor | None   # (B, W, H, E) ring_dtype or None
    step_count: Tensor      # (B,) int32
    conv_hist: Tensor       # (B, 3, 3*D) ring_dtype


class ArbiterGDN2Mixer(nn.Module):
    def __init__(self, cfg: ArbiterGDN2Config) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.cfg = cfg
        self.D = cfg.d_model
        self.H = cfg.n_heads
        self.E = cfg.d_model // cfg.n_heads
        self.W = cfg.window_size
        self.C = cfg.chunk_size

        # Shared input projections + causal depthwise Conv1d (k=4)
        self.qkv = nn.Linear(self.D, 3 * self.D, bias=False)
        self.conv_w = nn.Parameter(torch.empty(3 * self.D, 1, 4))
        self.conv_b = nn.Parameter(torch.zeros(3 * self.D))

        # Tier-1 SWA parameters (only if use_window)
        if cfg.use_window:
            self.tau = nn.Parameter(torch.full((self.H,), 2.0))
            self.age_bias = nn.Parameter(torch.zeros(self.H, self.W))
            self.rlin = nn.Linear(self.D, self.H, bias=True)

        # Tier-2 decay gates (per-channel slow + optional per-head flush)
        self.dgate = nn.Linear(self.D, self.D, bias=True)
        self.g_log = nn.Parameter(torch.empty(self.H, self.E))
        if cfg.use_fgate:
            self.fgate = nn.Linear(self.D, self.H, bias=True)

        # Tier-2 edit gates: GDN-2 (channel-wise b_t, w_t) vs ADN (scalar beta_t)
        if cfg.use_gdn2:
            self.bgate = nn.Linear(self.D, self.D, bias=True)   # channel-wise erase gate b_t
            self.wgate = nn.Linear(self.D, self.D, bias=True)   # channel-wise write gate w_t
            if cfg.use_window and cfg.use_nerr:
                self.u_b = nn.Parameter(torch.zeros(1))
                self.u_w = nn.Parameter(torch.zeros(1))
        else:
            self.bgate = nn.Linear(self.D, self.H, bias=True)   # scalar delta gate beta_t
            if cfg.use_window and cfg.use_nerr:
                self.u_b = nn.Parameter(torch.zeros(1))

        # Output norm, gate, and projection
        self.y_norm_w = nn.Parameter(torch.ones(self.E))
        self.ogate = nn.Linear(self.D, self.D, bias=True)
        self.out_proj = nn.Linear(self.D, self.D, bias=False)

        self.reset_parameters()

    def _register_static_buffers(self) -> None:
        dev = self.out_proj.weight.device
        c = self.C
        w = self.W
        j = c + w - 1
        cj = torch.arange(c, device=dev)[:, None] - torch.arange(j, device=dev)[None, :] + (w - 1)
        self.register_buffer("win_cj", cj.clamp(0, w - 1), persistent=False)
        self.register_buffer("win_band", (cj >= 0) & (cj <= w - 1), persistent=False)
        self.register_buffer("win_js", torch.arange(j, device=dev), persistent=False)
        self.register_buffer("win_c_idx", torch.arange(c, device=dev), persistent=False)
        self.register_buffer("win_self_j", torch.arange(c, device=dev) + (w - 1), persistent=False)
        self.register_buffer("tril_c_strict", torch.ones((c, c), device=dev, dtype=torch.bool).tril(-1), persistent=False)
        self.register_buffer("tril_c_causal", torch.ones((c, c), device=dev, dtype=torch.bool).tril(0), persistent=False)
        self.register_buffer("eye_c", torch.eye(c, device=dev, dtype=torch.float32), persistent=False)

    def reset_parameters(self) -> None:
        """Exact v5/v6 ArbiterDeltaNet initialization (zero-init gate weights, ogate/dgate bias=1.0)."""
        self._register_static_buffers()
        std = 0.02
        nn.init.normal_(self.qkv.weight, std=std)
        nn.init.normal_(self.conv_w, std=std)
        nn.init.zeros_(self.conv_b)
        nn.init.ones_(self.y_norm_w)

        # Zero-init all gate weights (critical for clean Long-512 gradient flow!)
        nn.init.zeros_(self.ogate.weight)
        nn.init.constant_(self.ogate.bias, 1.0)
        nn.init.normal_(self.out_proj.weight, std=std / math.sqrt(2 * self.cfg.n_layers))

        nn.init.zeros_(self.dgate.weight)
        nn.init.constant_(self.dgate.bias, 1.0)

        nn.init.zeros_(self.bgate.weight)
        nn.init.zeros_(self.bgate.bias)
        if self.cfg.use_gdn2:
            nn.init.zeros_(self.wgate.weight)
            nn.init.zeros_(self.wgate.bias)

        if self.cfg.use_fgate:
            nn.init.zeros_(self.fgate.weight)
            nn.init.zeros_(self.fgate.bias)

        # Log-spaced slow decay half-lives from 8 to 8,192 tokens
        hl = torch.logspace(math.log10(8.0), math.log10(8192.0), self.E)
        lam = math.log(2.0) / hl
        with torch.no_grad():
            self.g_log.copy_(torch.log(lam).unsqueeze(0).expand(self.H, self.E))
            if self.cfg.use_window:
                nn.init.zeros_(self.rlin.weight)
                nn.init.zeros_(self.rlin.bias)
                self.tau.fill_(2.0)
                nn.init.normal_(self.age_bias, std=0.1)
            if self.cfg.use_window and self.cfg.use_nerr:
                self.u_b.zero_()
                if self.cfg.use_gdn2:
                    self.u_w.zero_()

    def init_state(self, batch_size: int, device: torch.device) -> ArbiterGDN2State:
        S = torch.zeros(batch_size, self.H, self.E, self.E, device=device, dtype=torch.float32)
        if self.cfg.use_window:
            k_ring = torch.zeros(batch_size, self.W, self.H, self.E, device=device, dtype=self.cfg.ring_dtype)
            v_ring = torch.zeros(batch_size, self.W, self.H, self.E, device=device, dtype=self.cfg.ring_dtype)
        else:
            k_ring, v_ring = None, None
        step_count = torch.zeros(batch_size, device=device, dtype=torch.int32)
        conv_hist = torch.zeros(batch_size, 3, 3 * self.D, device=device, dtype=self.cfg.ring_dtype)
        return ArbiterGDN2State(S, k_ring, v_ring, step_count, conv_hist)

    def _swa_forward(
        self,
        q: Tensor,
        k_ring_seq: Tensor,
        v_ring_seq: Tensor,
        k_prefix: Tensor | None = None,
        v_prefix: Tensor | None = None,
        step_count: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Exact chunked 4D causal sliding-window attention (W=75) with age bias and 0-logit sink."""
        B, L, H, _ = q.shape
        device = q.device
        C = self.C
        W = self.W
        pad = (-L) % C
        L_pad = L + pad
        J = C + W - 1

        with torch.amp.autocast(device_type=device.type, enabled=False):
            qp = F.pad(q.float(), (0, 0, 0, 0, 0, pad))
            k_seq_f = k_ring_seq.float()
            v_seq_f = v_ring_seq.float()
            if k_prefix is not None and v_prefix is not None and W > 1:
                kp = torch.cat([k_prefix.float(), k_seq_f], dim=1)
                vp = torch.cat([v_prefix.float(), v_seq_f], dim=1)
                if pad > 0:
                    kp = F.pad(kp, (0, 0, 0, 0, 0, pad))
                    vp = F.pad(vp, (0, 0, 0, 0, 0, pad))
            else:
                kp = F.pad(k_seq_f, (0, 0, 0, 0, W - 1, pad))
                vp = F.pad(v_seq_f, (0, 0, 0, 0, W - 1, pad))

            bias = self.age_bias.float()[:, self.win_cj]  # (H, C, J)
            tau = self.tau.float().view(1, H, 1, 1)
            sink_zero = q.new_zeros((B, H, C, 1), dtype=torch.float32)

            if step_count is not None:
                sc_b = step_count.to(device=device, dtype=torch.long).view(B, 1)
            else:
                sc_b = None

            outs, sinks, w_selfs = [], [], []
            for s in range(0, L_pad, C):
                qc = qp[:, s:s + C]
                ks = kp[:, s:s + J]
                vs = vp[:, s:s + J]
                scores = torch.einsum("bche,bjhe->bhcj", qc, ks) * tau + bias.unsqueeze(0)
                if sc_b is not None:
                    hist_valid = ((self.win_js.unsqueeze(0) + s + sc_b) >= (W - 1))[:, None, None, :]
                else:
                    hist_valid = ((self.win_js + s) >= (W - 1))[None, None, None, :]
                valid = self.win_band[None, None] & hist_valid
                scores = scores.masked_fill(~valid, float("-inf"))
                weights = F.softmax(torch.cat([scores, sink_zero], dim=-1), dim=-1)
                outs.append(torch.einsum("bhcj,bjhe->bche", weights[:, :, :, :J], vs))
                sinks.append(weights[:, :, :, J])
                w_selfs.append(weights[:, :, self.win_c_idx, self.win_self_j])

            rw = torch.cat(outs, dim=1)[:, :L]
            sink_p = torch.cat(sinks, dim=2).permute(0, 2, 1)[:, :L]
            w_self = torch.cat(w_selfs, dim=2).permute(0, 2, 1)[:, :L]
            return rw, sink_p, w_self

    def _delta_chunk_forward(
        self,
        q: Tensor,          # (B, L, H, E) float32
        k: Tensor,          # (B, L, H, E) float32
        e: Tensor,          # (B, L, H, E) float32  (b_t * k_t)
        z: Tensor,          # (B, L, H, E) float32  (w_t * v_t)
        g_slow: Tensor,     # (B, L, H, E) float32  in [-0.5, 0]
        g_flush: Tensor,    # (B, L, H)    float32  in [-6.0, 0]
        S_init: Tensor,     # (B, H, E, E) float32
    ) -> tuple[Tensor, Tensor]:
        """Exact 4D-factorised midpoint-shifted WY chunkwise solve for GDN-2 & ADN."""
        B, L, H, E = q.shape
        C = self.C
        device = q.device

        with torch.amp.autocast(device_type=device.type, enabled=False):
            q = q.float()
            k = k.float()
            e = e.float()
            z = z.float()
            g_slow = g_slow.float()
            g_flush = g_flush.float()
            S = S_init.float().clone()
            outs = []

            for start in range(0, L, C):
                end = min(start + C, L)
                cl = end - start
                qc = q[:, start:end].permute(0, 2, 1, 3)        # (B, H, cl, E)
                kc = k[:, start:end].permute(0, 2, 1, 3)
                ec = e[:, start:end].permute(0, 2, 1, 3)
                zc = z[:, start:end].permute(0, 2, 1, 3)
                gsc = g_slow[:, start:end].permute(0, 2, 1, 3)  # (B, H, cl, E)
                gfc = g_flush[:, start:end].permute(0, 2, 1)    # (B, H, cl)

                Gs = torch.cumsum(gsc, dim=2)                   # (B, H, cl, E) in [-32, 0]
                Gf = torch.cumsum(gfc, dim=2)                   # (B, H, cl)
                G_mid = 0.5 * Gs[:, :, -1:, :]                  # (B, H, 1, E)
                G_rel = Gs - G_mid                              # (B, H, cl, E) in [-16, +16]

                exp_pos = torch.exp(G_rel)                      # (B, H, cl, E)
                exp_neg = torch.exp(-G_rel)                     # (B, H, cl, E)
                G_tot = Gs + Gf.unsqueeze(-1)                   # (B, H, cl, E)
                exp_tot = torch.exp(G_tot)                      # (B, H, cl, E)

                # Strictly 4D flush pairwise decay exp(Gf[i] - Gf[j])
                df = Gf.unsqueeze(-1) - Gf.unsqueeze(-2)        # (B, H, cl, cl)
                mask_strict = self.tril_c_strict[:cl, :cl]
                mask_causal = self.tril_c_causal[:cl, :cl]
                exp_df_strict = torch.exp(df.masked_fill(~mask_strict, -1e9)) * mask_strict
                exp_df_causal = torch.exp(df.masked_fill(~mask_causal, -1e9)) * mask_causal

                # Strictly 4D A = tril((e_left @ k_right^T) * exp(Gf[i]-Gf[j]), -1)
                e_left = ec * exp_pos
                k_right = kc * exp_neg
                A = torch.matmul(e_left, k_right.transpose(-1, -2)) * exp_df_strict

                # Right-hand side B_m = z_c - (e_c * exp(G_tot)) @ S
                Bm = zc - torch.matmul(ec * exp_tot, S)         # (B, H, cl, E)

                L_mat = self.eye_c[:cl, :cl] + A
                U = torch.linalg.solve_triangular(L_mat, Bm, upper=False, unitriangular=True)  # (B, H, cl, E)

                # Output y_c = (q_c * exp(G_tot)) @ S + ((q_left @ k_right^T) * exp_df_causal) @ U
                q_left = qc * exp_pos
                QK = torch.matmul(q_left, k_right.transpose(-1, -2)) * exp_df_causal
                yc = torch.matmul(qc * exp_tot, S) + torch.matmul(QK, U)  # (B, H, cl, E)
                outs.append(yc.permute(0, 2, 1, 3))

                # End-of-chunk state update
                G_end = G_tot[:, :, -1:, :]                     # (B, H, 1, E)
                exp_end = torch.exp(G_end)                      # (B, H, 1, E)
                exp_rem = torch.exp(G_end - G_tot)              # (B, H, cl, E)
                S = exp_end.transpose(-1, -2) * S + torch.matmul((kc * exp_rem).transpose(-1, -2), U)

            return torch.cat(outs, dim=1), S

    def forward(self, x: Tensor, state: ArbiterGDN2State | None = None) -> tuple[Tensor, ArbiterGDN2State]:
        B, L, D = x.shape
        device = x.device
        has_prior_state = state is not None
        if state is None:
            state = self.init_state(B, device)

        # Shared QKV + causal Conv1d(k=4) + SiLU
        qkv_raw = self.qkv(x).to(self.cfg.ring_dtype)       # (B, L, 3*D)
        qkv_cat = torch.cat([state.conv_hist, qkv_raw], dim=1)  # (B, L+3, 3*D)
        new_conv_hist = qkv_cat[:, -3:, :].detach()
        with torch.amp.autocast(device_type=device.type, enabled=False):
            qkv_c = F.conv1d(
                qkv_cat.float().transpose(1, 2),
                self.conv_w.float(),
                self.conv_b.float(),
                groups=3 * D,
            ).transpose(1, 2)
            qkv_c = F.silu(qkv_c)
            q, k, v = qkv_c.chunk(3, dim=-1)
            q = _l2_norm(q.view(B, L, self.H, self.E), self.cfg.eps)
            k = _l2_norm(k.view(B, L, self.H, self.E), self.cfg.eps)
            v = v.view(B, L, self.H, self.E)

            k_ring_seq = k.to(self.cfg.ring_dtype)
            v_ring_seq = v.to(self.cfg.ring_dtype)
            k_use = k_ring_seq.float()
            v_use = v_ring_seq.float()

        # Tier-1 SWA arbiter
        nerr = None
        if self.cfg.use_window:
            if has_prior_state and state.k_ring is not None and state.v_ring is not None:
                k_prefix = state.k_ring[:, 1:]
                v_prefix = state.v_ring[:, 1:]
                sc_prior = state.step_count
            else:
                k_prefix = v_prefix = sc_prior = None
            rw, sink_p, w_self = self._swa_forward(
                q, k_ring_seq, v_ring_seq,
                k_prefix=k_prefix, v_prefix=v_prefix, step_count=sc_prior,
            )
            if self.cfg.use_nerr:
                if self.cfg.causal_nerr:
                    rw_past = (rw - w_self.unsqueeze(-1) * v_use) / (1.0 - w_self).clamp(min=self.cfg.eps).unsqueeze(-1)
                    nerr = (v_use - rw_past).pow(2).mean(dim=-1)  # (B, L, H)
                else:
                    nerr = (v_use - rw).pow(2).mean(dim=-1)

        # Tier-2 dual-timescale decay
        g_slow = -(torch.exp(self.g_log.float()).view(1, 1, self.H, self.E) * torch.sigmoid(self.dgate(x).float().view(B, L, self.H, self.E))).clamp(max=0.5)
        if self.cfg.use_fgate:
            g_flush = -F.softplus(self.fgate(x).float() - 6.0).clamp(max=6.0)  # (B, L, H)
        else:
            g_flush = torch.zeros(B, L, self.H, device=device, dtype=torch.float32)

        # Tier-2 edit gates
        if self.cfg.use_gdn2:
            b_logits = self.bgate(x).float().view(B, L, self.H, self.E)
            w_logits = self.wgate(x).float().view(B, L, self.H, self.E)
            if nerr is not None:
                b_logits = b_logits + self.u_b.float() * nerr.unsqueeze(-1)
                w_logits = w_logits + self.u_w.float() * nerr.unsqueeze(-1)
            b_gate = 1.9 * torch.sigmoid(b_logits)          # (B, L, H, E)
            w_gate = torch.sigmoid(w_logits)                # (B, L, H, E)
            e_vec = b_gate * k_use
            z_vec = w_gate * v_use
        else:
            b_logits = self.bgate(x).float()                # (B, L, H)
            if nerr is not None:
                b_logits = b_logits + self.u_b.float() * nerr
            beta = 1.9 * torch.sigmoid(b_logits).unsqueeze(-1)  # (B, L, H, 1)
            e_vec = beta * k_use
            z_vec = beta * v_use

        y_d, S_new = self._delta_chunk_forward(q, k_use, e_vec, z_vec, g_slow, g_flush, state.S)
        y_d = _rms_norm(y_d, self.y_norm_w.float(), self.cfg.eps)

        # Readout fusion
        if self.cfg.use_window:
            r_t = torch.sigmoid(self.rlin(x).float())       # (B, L, H)
            blend = (sink_p * r_t) if self.cfg.use_sink_gate else r_t
            y = rw + blend.unsqueeze(-1) * (y_d - rw)
        else:
            y = y_d

        y = y.reshape(B, L, D) * F.silu(self.ogate(x).float())
        out = self.out_proj(y.to(x.dtype))

        # Update ring buffer state
        if self.cfg.use_window:
            if L >= self.W:
                new_kr = k_ring_seq[:, -self.W:].detach()
                new_vr = v_ring_seq[:, -self.W:].detach()
            else:
                new_kr = torch.cat([state.k_ring[:, L:], k_ring_seq], dim=1).detach()
                new_vr = torch.cat([state.v_ring[:, L:], v_ring_seq], dim=1).detach()
        else:
            new_kr, new_vr = None, None
        new_state = ArbiterGDN2State(S_new.detach(), new_kr, new_vr, state.step_count + L, new_conv_hist)
        return out, new_state

    @torch.no_grad()
    def step(self, x_t: Tensor, state: ArbiterGDN2State) -> tuple[Tensor, ArbiterGDN2State]:
        """Exact O(1) single-token recurrent step matching forward()."""
        B, D = x_t.shape
        device = x_t.device

        qkv_raw = self.qkv(x_t).to(self.cfg.ring_dtype).unsqueeze(1)  # (B, 1, 3*D)
        qkv_win = torch.cat([state.conv_hist, qkv_raw], dim=1)        # (B, 4, 3*D)
        new_conv_hist = qkv_win[:, -3:, :]
        qkv_c = (qkv_win.float().transpose(1, 2) * self.conv_w.float().squeeze(1)).sum(dim=-1) + self.conv_b.float()
        qkv_c = F.silu(qkv_c)
        q, k, v = qkv_c.chunk(3, dim=-1)
        q = _l2_norm(q.view(B, self.H, self.E), self.cfg.eps)
        k = _l2_norm(k.view(B, self.H, self.E), self.cfg.eps)
        v = v.view(B, self.H, self.E)

        k_r = k.to(self.cfg.ring_dtype)
        v_r = v.to(self.cfg.ring_dtype)
        k_use = k_r.float()
        v_use = v_r.float()

        nerr = None
        if self.cfg.use_window:
            new_kr = torch.cat([state.k_ring[:, 1:], k_r.unsqueeze(1)], dim=1)  # (B, W, H, E)
            new_vr = torch.cat([state.v_ring[:, 1:], v_r.unsqueeze(1)], dim=1)
            new_sc = state.step_count + 1  # number of valid tokens seen including current

            age_b = self.age_bias.flip(-1).view(1, self.H, self.W)
            tau = self.tau.float().view(1, self.H, 1)
            scores = (q.unsqueeze(1) * new_kr.float()).sum(dim=-1).transpose(1, 2) * tau + age_b  # (B, H, W)
            pos_in_win = torch.arange(self.W, device=device).view(1, 1, self.W)
            lag = (self.W - 1) - pos_in_win
            valid = lag < new_sc.view(B, 1, 1)
            scores = scores.masked_fill(~valid, -1e9)

            sink_logit = torch.zeros(B, self.H, 1, device=device, dtype=torch.float32)
            probs = F.softmax(torch.cat([scores, sink_logit], dim=-1), dim=-1)
            attn = probs[..., : self.W]
            sink_p = probs[..., self.W]
            w_self = attn[..., self.W - 1]
            rw = (attn.transpose(1, 2).unsqueeze(-1) * new_vr.float()).sum(dim=1)  # (B, H, E)

            if self.cfg.use_nerr:
                if self.cfg.causal_nerr:
                    rw_past = (rw - w_self.unsqueeze(-1) * v_use) / (1.0 - w_self).clamp(min=self.cfg.eps).unsqueeze(-1)
                    nerr = (v_use - rw_past).pow(2).mean(dim=-1)
                else:
                    nerr = (v_use - rw).pow(2).mean(dim=-1)
        else:
            new_kr, new_vr = None, None
            new_sc = state.step_count + 1

        # Decay
        g_slow = -(torch.exp(self.g_log.float()).view(1, self.H, self.E) * torch.sigmoid(self.dgate(x_t).float().view(B, self.H, self.E))).clamp(max=0.5)
        if self.cfg.use_fgate:
            g_flush = -F.softplus(self.fgate(x_t).float() - 6.0).clamp(max=6.0)
        else:
            g_flush = torch.zeros(B, self.H, device=device, dtype=torch.float32)
        g_tot = g_slow + g_flush.unsqueeze(-1)

        # Edit gates
        if self.cfg.use_gdn2:
            b_logits = self.bgate(x_t).float().view(B, self.H, self.E)
            w_logits = self.wgate(x_t).float().view(B, self.H, self.E)
            if nerr is not None:
                b_logits = b_logits + self.u_b.float() * nerr.unsqueeze(-1)
                w_logits = w_logits + self.u_w.float() * nerr.unsqueeze(-1)
            e_vec = (1.9 * torch.sigmoid(b_logits)) * k_use
            z_vec = torch.sigmoid(w_logits) * v_use
        else:
            b_logits = self.bgate(x_t).float()
            if nerr is not None:
                b_logits = b_logits + self.u_b.float() * nerr
            beta = 1.9 * torch.sigmoid(b_logits).unsqueeze(-1)
            e_vec = beta * k_use
            z_vec = beta * v_use

        S_bar = torch.exp(g_tot).unsqueeze(-1) * state.S                        # (B, H, E, E)
        r_old = (S_bar * e_vec.unsqueeze(-1)).sum(dim=-2)                       # (B, H, E) = S_bar^T e_t
        S_new = S_bar + k_use.unsqueeze(-1) * (z_vec - r_old).unsqueeze(-2)
        y_d = (S_new * q.unsqueeze(-1)).sum(dim=-2)                             # (B, H, E) = S_new^T q_t
        y_d = _rms_norm(y_d, self.y_norm_w.float(), self.cfg.eps)

        if self.cfg.use_window:
            r_t = torch.sigmoid(self.rlin(x_t).float())
            blend = (sink_p * r_t) if self.cfg.use_sink_gate else r_t
            y = rw + blend.unsqueeze(-1) * (y_d - rw)
        else:
            y = y_d

        y = y.reshape(B, D) * F.silu(self.ogate(x_t).float())
        out = self.out_proj(y.to(x_t.dtype))
        return out, ArbiterGDN2State(S_new, new_kr, new_vr, new_sc, new_conv_hist)

    @torch.no_grad()
    def step_with_trace(self, x_t: Tensor, state: ArbiterGDN2State) -> tuple[Tensor, ArbiterGDN2State, dict]:
        """Single-token step that also returns Storage/Retention/Retrieval diagnostics."""
        B, D = x_t.shape
        device = x_t.device

        qkv_raw = self.qkv(x_t).to(self.cfg.ring_dtype).unsqueeze(1)
        qkv_win = torch.cat([state.conv_hist, qkv_raw], dim=1)
        new_conv_hist = qkv_win[:, -3:, :]
        qkv_c = (qkv_win.float().transpose(1, 2) * self.conv_w.float().squeeze(1)).sum(dim=-1) + self.conv_b.float()
        qkv_c = F.silu(qkv_c)
        q, k, v = qkv_c.chunk(3, dim=-1)
        q = _l2_norm(q.view(B, self.H, self.E), self.cfg.eps)
        k = _l2_norm(k.view(B, self.H, self.E), self.cfg.eps)
        v = v.view(B, self.H, self.E)
        k_r, v_r = k.to(self.cfg.ring_dtype), v.to(self.cfg.ring_dtype)
        k_use, v_use = k_r.float(), v_r.float()

        nerr = None
        sink_p = torch.ones(B, self.H, device=device)
        r_t = torch.ones(B, self.H, device=device)
        if self.cfg.use_window:
            new_kr = torch.cat([state.k_ring[:, 1:], k_r.unsqueeze(1)], dim=1)
            new_vr = torch.cat([state.v_ring[:, 1:], v_r.unsqueeze(1)], dim=1)
            new_sc = state.step_count + 1
            age_b = self.age_bias.flip(-1).view(1, self.H, self.W)
            tau = self.tau.float().view(1, self.H, 1)
            scores = (q.unsqueeze(1) * new_kr.float()).sum(dim=-1).transpose(1, 2) * tau + age_b
            lag = (self.W - 1) - torch.arange(self.W, device=device).view(1, 1, self.W)
            scores = scores.masked_fill(~(lag < new_sc.view(B, 1, 1)), -1e9)
            probs = F.softmax(torch.cat([scores, torch.zeros(B, self.H, 1, device=device)], dim=-1), dim=-1)
            attn, sink_p, w_self = probs[..., : self.W], probs[..., self.W], probs[..., self.W - 1]
            rw = (attn.transpose(1, 2).unsqueeze(-1) * new_vr.float()).sum(dim=1)
            if self.cfg.use_nerr:
                rw_past = (rw - w_self.unsqueeze(-1) * v_use) / (1.0 - w_self).clamp(min=self.cfg.eps).unsqueeze(-1) if self.cfg.causal_nerr else rw
                nerr = (v_use - rw_past).pow(2).mean(dim=-1)
            r_t = torch.sigmoid(self.rlin(x_t).float())
        else:
            new_kr, new_vr, new_sc = None, None, state.step_count + 1

        g_slow = -(torch.exp(self.g_log.float()).view(1, self.H, self.E) * torch.sigmoid(self.dgate(x_t).float().view(B, self.H, self.E))).clamp(max=0.5)
        g_flush = -F.softplus(self.fgate(x_t).float() - 6.0).clamp(max=6.0) if self.cfg.use_fgate else torch.zeros(B, self.H, device=device)
        g_tot = g_slow + g_flush.unsqueeze(-1)

        if self.cfg.use_gdn2:
            b_l = self.bgate(x_t).float().view(B, self.H, self.E) + (self.u_b.float() * nerr.unsqueeze(-1) if nerr is not None else 0.0)
            w_l = self.wgate(x_t).float().view(B, self.H, self.E) + (self.u_w.float() * nerr.unsqueeze(-1) if nerr is not None else 0.0)
            beta_eff = (1.9 * torch.sigmoid(b_l)).mean(dim=-1)
            e_vec, z_vec = (1.9 * torch.sigmoid(b_l)) * k_use, torch.sigmoid(w_l) * v_use
        else:
            b_l = self.bgate(x_t).float() + (self.u_b.float() * nerr if nerr is not None else 0.0)
            beta_eff = 1.9 * torch.sigmoid(b_l)
            e_vec, z_vec = beta_eff.unsqueeze(-1) * k_use, beta_eff.unsqueeze(-1) * v_use

        S_bar = torch.exp(g_tot).unsqueeze(-1) * state.S
        r_old = (S_bar * e_vec.unsqueeze(-1)).sum(dim=-2)
        S_new = S_bar + k_use.unsqueeze(-1) * (z_vec - r_old).unsqueeze(-2)
        y_d_raw = (S_new * q.unsqueeze(-1)).sum(dim=-2)
        y_d = _rms_norm(y_d_raw, self.y_norm_w.float(), self.cfg.eps)

        blend = (sink_p * r_t) if (self.cfg.use_window and self.cfg.use_sink_gate) else r_t
        y = (rw + blend.unsqueeze(-1) * (y_d - rw)) if self.cfg.use_window else y_d
        out = self.out_proj((y.reshape(B, D) * F.silu(self.ogate(x_t).float())).to(x_t.dtype))

        info = dict(
            q=q, k=k_use, v=v_use, S=S_new, y_d=y_d_raw,
            beta=beta_eff, g_slow=g_slow.mean(dim=-1), g_flush=g_flush,
            sink_p=sink_p, r_t=r_t, blend=blend,
            nerr=nerr if nerr is not None else torch.zeros(B, self.H, device=device),
        )
        return out, ArbiterGDN2State(S_new, new_kr, new_vr, new_sc, new_conv_hist), info
