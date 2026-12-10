from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint


def rms_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)


def l2_norm(x: Tensor, eps: float = 1e-6) -> Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _inv_softplus(y: Tensor) -> Tensor:
    return torch.log(torch.expm1(y.clamp(min=1e-6)))


def product_key_topk(s1: Tensor, s2: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Exact top-k over the outer sum s1[..., :, None] + s2[..., None, :]."""
    p = s1.shape[-1]
    k_sub = min(k, p)
    v1, i1 = torch.topk(s1, k_sub, dim=-1)
    v2, i2 = torch.topk(s2, k_sub, dim=-1)
    flat = (v1.unsqueeze(-1) + v2.unsqueeze(-2)).reshape(*s1.shape[:-1], k_sub * k_sub)
    top_vals, top_pos = torch.topk(flat, k, dim=-1)
    row_idx = torch.gather(i1, -1, top_pos // k_sub)
    col_idx = torch.gather(i2, -1, top_pos % k_sub)
    return top_vals, row_idx * p + col_idx


@dataclass(frozen=True)
class ArbiterDeltaNetConfig:
    d_model: int
    n_heads: int = 4
    n_dense_heads: Optional[int] = None  # Defaults to n_heads (all dense); set < n_heads for dense+SDM hybrid
    n_layers: int = 1
    window_size: int = 75
    chunk_size: int = 64
    sdm_chunk_size: int = 32
    pkm_dim: int = 8                     # N = pkm_dim^2 slots/head (8 -> 64 slots)
    num_writes: int = 16
    num_reads: int = 16
    win_l2n: bool = True
    causal_nerr: bool = True             # Exclude self-attention (cj == 0) when computing nerr
    tau0: float = 2.0
    gate_rank: Optional[int] = None
    qk_rank: Optional[int] = None
    hl_min: float = 8.0
    hl_max: float = 8192.0
    gslow_min: float = -0.5
    gflush_min: float = -6.0
    flush_bias_shift: float = 6.0
    bmax: float = 1.9
    init_std: float = 0.02
    age_bias_scale: float = 0.1
    eps: float = 1e-6
    ring_dtype: torch.dtype = torch.bfloat16
    grad_checkpoint_sdm: bool = False

    def __post_init__(self) -> None:
        if self.n_heads < 1:
            raise ValueError(f"n_heads ({self.n_heads}) must be >= 1.")
        if self.n_dense_heads is None:
            object.__setattr__(self, "n_dense_heads", self.n_heads)
        assert self.n_dense_heads is not None
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads}).")
        if not (0 <= self.n_dense_heads <= self.n_heads):
            raise ValueError(f"n_dense_heads ({self.n_dense_heads}) must be in [0, {self.n_heads}].")
        if self.window_size < 1 or self.chunk_size < 1 or self.sdm_chunk_size < 1:
            raise ValueError("window_size, chunk_size, and sdm_chunk_size must be >= 1.")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1.")
        if self.n_dense_heads > 0 and self.chunk_size * abs(self.gslow_min) > 64.0:
            raise ValueError(
                f"chunk_size * |gslow_min| = {self.chunk_size * abs(self.gslow_min):.1f} exceeds "
                "FP32 safe ceiling (64.0) for _delta_chunk_4d."
            )
        if self.n_dense_heads < self.n_heads:
            if self.pkm_dim < 1 or self.num_writes < 1 or self.num_reads < 1:
                raise ValueError("pkm_dim, num_writes, and num_reads must be >= 1 when sparse heads are enabled.")


class ArbiterDeltaNetState(NamedTuple):
    dense_s: Optional[Tensor]    # (B, H_d, E, E) float32
    sparse_m: Optional[Tensor]   # (B, H_s, N, E) float32
    k_ring: Tensor               # (B, W, H, E) ring_dtype
    v_ring: Tensor               # (B, W, H, E) ring_dtype
    step_count: Tensor           # (B,) int32
    conv_hist: Tensor            # (B, 3, 3*D) ring_dtype


class ArbiterDeltaNet(nn.Module):
    """Two-tier ArbiterDeltaNet sequence mixer.

    Tier 1 (shared across all heads):
        Exact sliding-window softmax attention (length W, bf16 KV ring, learned age bias)
        with a 0-logit attention sink that routes window misses to Tier 2 and modulates
        Tier 2 write strength via the window prediction error ||v - rw_ref||^2.

    Tier 2 (configurable dense/sparse head split):
        - First `n_dense_heads` heads: 4D-factored overflow-safe gated delta archive
          (multi-timescale per-channel slow decay + per-head scalar flush).
        - Remaining `n_sparse_heads` heads: chunkwise-parallel Sparse Delta Memory (SDM)
          with product-key top-k addressing over N = pkm_dim^2 slots/head.
    """

    def __init__(self, config: ArbiterDeltaNetConfig) -> None:
        super().__init__()
        self.cfg = config
        d = config.d_model
        h = config.n_heads
        e = d // h
        assert config.n_dense_heads is not None
        hd = config.n_dense_heads
        hs = h - hd
        d3 = 3 * d

        self.d_model = d
        self.n_heads = h
        self.head_dim = e
        self.n_dense = hd
        self.n_sparse = hs
        self.n_slots = config.pkm_dim * config.pkm_dim
        self.w_sparse = min(config.num_writes, self.n_slots)
        self.r_sparse = min(config.num_reads, self.n_slots)

        # --- Shared projections ---
        if config.qk_rank is None:
            self.qkv: Optional[nn.Linear] = nn.Linear(d, d3, bias=False)
            self.qk_proj: Optional[nn.Sequential] = None
            self.v_proj: Optional[nn.Linear] = None
        else:
            self.qkv = None
            self.qk_proj = nn.Sequential(
                nn.Linear(d, config.qk_rank, bias=False),
                nn.Linear(config.qk_rank, 2 * d, bias=False),
            )
            self.v_proj = nn.Linear(d, d, bias=False)

        self.conv = nn.Conv1d(d3, d3, kernel_size=4, groups=d3, bias=False)
        self.bgate = nn.Linear(d, h)
        self.rlin = nn.Linear(d, h)
        self.ogate = self._make_gate(d, d, config.gate_rank)
        self.out_proj = nn.Linear(d, d, bias=False)

        self.tau = nn.Parameter(torch.empty(h))
        self.age_bias = nn.Parameter(torch.empty(h, config.window_size))
        self.ub = nn.Parameter(torch.empty(1))

        # --- Dense delta archive heads ---
        if hd > 0:
            self.dgate: Optional[nn.Module] = self._make_gate(d, hd * e, config.gate_rank)
            self.fgate: Optional[nn.Linear] = nn.Linear(d, hd)
            self.glog: Optional[nn.Parameter] = nn.Parameter(torch.empty(hd, e))
        else:
            self.dgate = None
            self.fgate = None
            self.register_parameter("glog", None)

        # --- Sparse SDM archive heads ---
        if hs > 0:
            self.sdm_wk: Optional[nn.Linear] = nn.Linear(d, hs * 2 * config.pkm_dim, bias=False)
            self.sdm_wq: Optional[nn.Linear] = nn.Linear(d, hs * 2 * config.pkm_dim, bias=False)
            self.sdm_wa: Optional[nn.Linear] = nn.Linear(d, hs, bias=False)
            self.sdm_a_log: Optional[nn.Parameter] = nn.Parameter(torch.empty(hs))
            self.sdm_dt_bias: Optional[nn.Parameter] = nn.Parameter(torch.empty(hs))
        else:
            self.sdm_wk = None
            self.sdm_wq = None
            self.sdm_wa = None
            self.register_parameter("sdm_a_log", None)
            self.register_parameter("sdm_dt_bias", None)

        self.reset_parameters()

    @staticmethod
    def _make_gate(in_dim: int, out_dim: int, rank: Optional[int]) -> nn.Module:
        if rank is None:
            return nn.Linear(in_dim, out_dim, bias=True)
        return nn.Sequential(
            nn.Linear(in_dim, rank, bias=False),
            nn.Linear(rank, out_dim, bias=True),
        )

    def _register_static_buffers(self) -> None:
        dev = self.out_proj.weight.device
        c = self.cfg.chunk_size
        w = self.cfg.window_size
        j = c + w - 1
        cj = torch.arange(c, device=dev)[:, None] - torch.arange(j, device=dev)[None, :] + (w - 1)
        self.register_buffer("win_cj", cj.clamp(0, w - 1), persistent=False)
        self.register_buffer("win_band", (cj >= 0) & (cj <= w - 1), persistent=False)
        self.register_buffer("win_js", torch.arange(j, device=dev), persistent=False)
        self.register_buffer("win_tau", torch.arange(w, device=dev), persistent=False)
        self.register_buffer("win_c_idx", torch.arange(c, device=dev), persistent=False)
        self.register_buffer("win_self_j", torch.arange(c, device=dev) + (w - 1), persistent=False)
        self.register_buffer("tril_c", torch.ones((c, c), device=dev, dtype=torch.bool).tril(0), persistent=False)
        self.register_buffer("eye_c", torch.eye(c, device=dev, dtype=torch.float32), persistent=False)
        sc = self.cfg.sdm_chunk_size
        self.register_buffer("tril_sdm", torch.ones((sc, sc), device=dev, dtype=torch.bool).tril(0), persistent=False)

    def reset_parameters(self) -> None:
        self._register_static_buffers()
        std = self.cfg.init_std
        if self.qkv is not None:
            nn.init.normal_(self.qkv.weight, std=std)
        else:
            assert self.qk_proj is not None and self.v_proj is not None
            nn.init.normal_(self.qk_proj[0].weight, std=std)
            nn.init.normal_(self.qk_proj[1].weight, std=std)
            nn.init.normal_(self.v_proj.weight, std=std)

        nn.init.normal_(self.conv.weight, std=std)
        nn.init.constant_(self.tau, float(self.cfg.tau0))
        nn.init.normal_(self.age_bias, std=self.cfg.age_bias_scale)
        nn.init.zeros_(self.ub)
        nn.init.zeros_(self.bgate.weight)
        nn.init.zeros_(self.bgate.bias)
        nn.init.zeros_(self.rlin.weight)
        nn.init.zeros_(self.rlin.bias)
        self._init_gate(self.ogate, bias_val=1.0, std=std)
        nn.init.normal_(self.out_proj.weight, std=std / math.sqrt(2 * self.cfg.n_layers))

        if self.n_dense > 0:
            assert self.dgate is not None and self.fgate is not None and self.glog is not None
            self._init_gate(self.dgate, bias_val=1.0, std=std)
            nn.init.zeros_(self.fgate.weight)
            nn.init.zeros_(self.fgate.bias)
            with torch.no_grad():
                hl = torch.logspace(
                    math.log10(self.cfg.hl_min),
                    math.log10(self.cfg.hl_max),
                    self.n_dense * self.head_dim,
                    device=self.glog.device,
                    dtype=self.glog.dtype,
                )
                self.glog.copy_(torch.log(math.log(2.0) / hl).reshape(self.n_dense, self.head_dim))

        if self.n_sparse > 0:
            assert (
                self.sdm_wk is not None
                and self.sdm_wq is not None
                and self.sdm_wa is not None
                and self.sdm_a_log is not None
                and self.sdm_dt_bias is not None
            )
            nn.init.normal_(self.sdm_wk.weight, std=std)
            nn.init.normal_(self.sdm_wq.weight, std=std)
            nn.init.normal_(self.sdm_wa.weight, std=std)
            with torch.no_grad():
                a_init = torch.empty(self.n_sparse, device=self.sdm_a_log.device).uniform_(1.0, 16.0)
                self.sdm_a_log.copy_(torch.log(a_init))
                dt_init = torch.empty(self.n_sparse, device=self.sdm_dt_bias.device).uniform_(0.001, 0.1)
                self.sdm_dt_bias.copy_(_inv_softplus(dt_init))

    @staticmethod
    def _init_gate(module: nn.Module, bias_val: float, std: float) -> None:
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.weight)
            nn.init.constant_(module.bias, bias_val)
        else:
            nn.init.normal_(module[0].weight, std=std)
            nn.init.zeros_(module[1].weight)
            nn.init.constant_(module[1].bias, bias_val)

    def _proj_qkv(self, x: Tensor) -> Tensor:
        if self.qkv is not None:
            return self.qkv(x)
        assert self.qk_proj is not None and self.v_proj is not None
        return torch.cat((self.qk_proj(x), self.v_proj(x)), dim=-1)

    def _split_heads(self, c: Tensor, b: int, n: int) -> tuple[Tensor, Tensor, Tensor]:
        t = c.reshape(b, n, 3, self.n_heads, self.head_dim)
        return t[:, :, 0], t[:, :, 1], t[:, :, 2]

    def _dense_decay_parts(self, x: Tensor, b: int, n: int) -> tuple[Tensor, Tensor]:
        assert self.dgate is not None and self.fgate is not None and self.glog is not None
        g_slow = (
            -torch.exp(self.glog.float())
            * torch.sigmoid(self.dgate(x).float()).reshape(b, n, self.n_dense, self.head_dim)
        ).clamp(min=self.cfg.gslow_min)
        g_flush = (
            -F.softplus(self.fgate(x).float().reshape(b, n, self.n_dense) - self.cfg.flush_bias_shift)
        ).clamp(min=self.cfg.gflush_min)
        return g_slow, g_flush

    def _compute_nerr(self, v: Tensor, v_ring_f: Tensor, rw: Tensor, w_self: Tensor) -> Tensor:
        if self.cfg.causal_nerr:
            denom = (1.0 - w_self).clamp(min=self.cfg.eps).unsqueeze(-1)
            rw_ref = (rw - w_self.unsqueeze(-1) * v_ring_f) / denom
        else:
            rw_ref = rw
        return ((v.float() - rw_ref) ** 2).mean(dim=-1)

    def _window_read(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, n, h, _ = q.shape
        c = self.cfg.chunk_size
        w = self.cfg.window_size
        pad = (-n) % c
        n_pad = n + pad
        j = c + w - 1

        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            qp = F.pad(q.float(), (0, 0, 0, 0, 0, pad))
            kp = F.pad(k.float(), (0, 0, 0, 0, w - 1, pad))
            vp = F.pad(v.float(), (0, 0, 0, 0, w - 1, pad))
            bias = self.age_bias.float()[:, self.win_cj]  # (H, C, J)
            tau = self.tau.float().view(1, h, 1, 1)
            sink_zero = q.new_zeros((b, h, c, 1), dtype=torch.float32)

            outs, sinks, w_selfs = [], [], []
            for s in range(0, n_pad, c):
                qc = qp[:, s:s + c]
                ks = kp[:, s:s + j]
                vs = vp[:, s:s + j]
                if self.cfg.win_l2n:
                    qc = l2_norm(qc, self.cfg.eps)
                    ks = l2_norm(ks, self.cfg.eps)
                sc = torch.einsum("bche,bjhe->bhcj", qc, ks) * tau + bias.unsqueeze(0)
                valid = self.win_band[None, None] & ((self.win_js + s) >= (w - 1))[None, None, :]
                sc = sc.masked_fill(~valid, float("-inf"))
                weights = torch.softmax(torch.cat((sc, sink_zero), dim=-1), dim=-1)
                outs.append(torch.einsum("bhcj,bjhe->bche", weights[:, :, :, :j], vs))
                sinks.append(weights[:, :, :, j])
                w_selfs.append(weights[:, :, self.win_c_idx, self.win_self_j])

            rw = torch.cat(outs, dim=1)[:, :n]
            sink = torch.cat(sinks, dim=2).permute(0, 2, 1)[:, :n]
            w_self = torch.cat(w_selfs, dim=2).permute(0, 2, 1)[:, :n]
            return rw, sink, w_self

    def _delta_chunk_4d(
        self,
        qc: Tensor,
        kc: Tensor,
        vc: Tensor,
        gs_c: Tensor,
        gf_c: Tensor,
        bc: Tensor,
        s_prev: Tensor,
    ) -> tuple[Tensor, Tensor]:
        lc = qc.shape[2]
        with torch.amp.autocast(device_type=qc.device.type, enabled=False):
            qc = qc.float()
            kc = kc.float()
            vc = vc.float()
            gs_c = gs_c.float()
            gf_c = gf_c.float()
            bc = bc.float()
            s_prev = s_prev.float()

            gs = gs_c.cumsum(dim=2)
            gf = gf_c.cumsum(dim=2)
            gtot = gs + gf.unsqueeze(-1)

            gm = 0.5 * gs[:, :, -1:, :]
            gs_rel = gs - gm
            kn = l2_norm(kc, self.cfg.eps)
            qn = l2_norm(qc, self.cfg.eps)
            ke_s = kn * torch.exp(gs_rel)
            kb_s = kn * torch.exp(-gs_rel)
            qe_s = qn * torch.exp(gs_rel)

            tril = self.tril_c[:lc, :lc]
            dgf = gf.unsqueeze(-1) - gf.unsqueeze(-2)
            decay_f = torch.exp(dgf.masked_fill(~tril, -1e9)).masked_fill(~tril, 0.0)

            a_mat = torch.tril((ke_s @ kb_s.transpose(-1, -2)) * decay_f, diagonal=-1) * bc.unsqueeze(-1)
            bm = bc.unsqueeze(-1) * (vc - (kn * torch.exp(gtot)) @ s_prev)
            u = torch.linalg.solve_triangular(a_mat + self.eye_c[:lc, :lc], bm, upper=False, unitriangular=True)

            tm = torch.tril((qe_s @ kb_s.transpose(-1, -2)) * decay_f, diagonal=0)
            out = (qn * torch.exp(gtot)) @ s_prev + tm @ u

            g_end = gtot[:, :, -1, :]
            k_end = kn * torch.exp(gtot[:, :, -1:, :] - gtot)
            s_next = s_prev * torch.exp(g_end).unsqueeze(-1) + k_end.transpose(-1, -2) @ u
            return out, s_next

    def _sdm_chunk_scan(
        self, m_prev: Tensor, log_d: Tensor, u: Tensor, q: Tensor, v: Tensor
    ) -> tuple[Tensor, Tensor]:
        lc = log_d.shape[2]
        with torch.amp.autocast(device_type=m_prev.device.type, enabled=False):
            m_prev = m_prev.float()
            log_d = log_d.float()
            u = u.float()
            q = q.float()
            v = v.float()

            cum_l = log_d.cumsum(dim=2)
            y_inter = torch.einsum("bhcn,bhnd->bhcd", q * cum_l.exp(), m_prev)

            tril = self.tril_sdm[:lc, :lc].view(1, 1, lc, lc, 1)
            dl = cum_l.unsqueeze(3) - cum_l.unsqueeze(2)
            decay_pair = dl.masked_fill(~tril, -1e9).exp().masked_fill(~tril, 0.0)
            qk = torch.einsum("bhcn,bhcsn,bhsn->bhcs", q, decay_pair, u)
            y = y_inter + torch.matmul(qk, v)

            l_end = cum_l[:, :, -1:]
            e_end = (l_end - cum_l).exp()
            m_next = l_end.squeeze(2).exp().unsqueeze(-1) * m_prev + torch.einsum("bhcn,bhcd->bhnd", e_end * u, v)
            return y, m_next

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"Expected x of shape (B, N, {self.d_model}), got {tuple(x.shape)}.")
        b, n, d = x.shape
        h, e = self.n_heads, self.head_dim
        ring_dt = self.cfg.ring_dtype

        qkv = self._proj_qkv(x).to(ring_dt).to(x.dtype)
        c_out = F.silu(self.conv(F.pad(qkv, (0, 0, 3, 0)).transpose(1, 2)).transpose(1, 2))
        q, k, v = self._split_heads(c_out, b, n)
        k_ring = k.to(ring_dt)
        v_ring = v.to(ring_dt)
        rw, sink, w_self = self._window_read(q, k_ring.to(x.dtype), v_ring.to(x.dtype))

        nerr = self._compute_nerr(v, v_ring.float(), rw, w_self)
        bg = self.bgate(x).float().reshape(b, n, h)
        rt = torch.sigmoid(self.rlin(x).float().reshape(b, n, h))
        b_logits = bg + self.ub.float() * nerr

        archive_parts: list[Tensor] = []

        if self.n_dense > 0:
            g_slow, g_flush = self._dense_decay_parts(x, b, n)
            beta_d = self.cfg.bmax * torch.sigmoid(b_logits[:, :, :self.n_dense])
            s_state = x.new_zeros((b, self.n_dense, e, e), dtype=torch.float32)
            c_sz = self.cfg.chunk_size
            douts = []
            for s in range(0, n, c_sz):
                o_c, s_state = self._delta_chunk_4d(
                    q[:, s:s + c_sz, :self.n_dense].permute(0, 2, 1, 3).float(),
                    k[:, s:s + c_sz, :self.n_dense].permute(0, 2, 1, 3).float(),
                    v[:, s:s + c_sz, :self.n_dense].permute(0, 2, 1, 3).float(),
                    g_slow[:, s:s + c_sz].permute(0, 2, 1, 3),
                    g_flush[:, s:s + c_sz].permute(0, 2, 1),
                    beta_d[:, s:s + c_sz].permute(0, 2, 1),
                    s_state,
                )
                douts.append(o_c.permute(0, 2, 1, 3))
            archive_parts.append(torch.cat(douts, dim=1))

        if self.n_sparse > 0:
            assert (
                self.sdm_wk is not None
                and self.sdm_wq is not None
                and self.sdm_wa is not None
                and self.sdm_a_log is not None
                and self.sdm_dt_bias is not None
            )
            hs, p = self.n_sparse, self.cfg.pkm_dim
            k_raw = self.sdm_wk(x).float().reshape(b, n, hs, 2, p).permute(0, 2, 1, 3, 4)
            q_raw = self.sdm_wq(x).float().reshape(b, n, hs, 2, p).permute(0, 2, 1, 3, 4)
            w_scores, w_idx = product_key_topk(k_raw[..., 0, :], k_raw[..., 1, :], self.w_sparse)
            r_scores, r_idx = product_key_topk(q_raw[..., 0, :], q_raw[..., 1, :], self.r_sparse)
            w_val = F.softmax(w_scores, dim=-1)
            r_val = F.softmax(r_scores, dim=-1)

            a_param = self.sdm_a_log.float().exp().view(1, hs, 1)
            dt = F.softplus(self.sdm_wa(x).float().permute(0, 2, 1) + self.sdm_dt_bias.float().view(1, hs, 1))
            alpha_s = torch.exp((-a_param * dt).clamp(min=-20.0))
            beta_s = torch.sigmoid(b_logits[:, :, self.n_dense:].permute(0, 2, 1))

            u_vals = beta_s.unsqueeze(-1) * w_val
            d_vals = (alpha_s.unsqueeze(-1) * (1.0 - u_vals)).clamp(min=self.cfg.eps)
            zeros = x.new_zeros((b, hs, n, self.n_slots), dtype=torch.float32)
            u_full = zeros.scatter(3, w_idx, u_vals)
            log_d_full = zeros.scatter(3, w_idx, d_vals.log())
            q_full = zeros.scatter(3, r_idx, r_val)
            v_s = v[:, :, self.n_dense:].permute(0, 2, 1, 3).float()

            m_state = x.new_zeros((b, hs, self.n_slots, e), dtype=torch.float32)
            sc = self.cfg.sdm_chunk_size
            use_ckpt = self.cfg.grad_checkpoint_sdm and self.training and torch.is_grad_enabled()
            souts = []
            for s in range(0, n, sc):
                args = (m_state, log_d_full[:, :, s:s + sc], u_full[:, :, s:s + sc], q_full[:, :, s:s + sc], v_s[:, :, s:s + sc])
                yc, m_state = checkpoint(self._sdm_chunk_scan, *args, use_reentrant=False) if use_ckpt else self._sdm_chunk_scan(*args)
                souts.append(yc)
            archive_parts.append(torch.cat(souts, dim=2).permute(0, 2, 1, 3))

        yd = rms_norm(archive_parts[0] if len(archive_parts) == 1 else torch.cat(archive_parts, dim=2), self.cfg.eps)
        og = F.silu(self.ogate(x).float().reshape(b, n, h, e))
        comb = (rw + (sink * rt).unsqueeze(-1) * (yd - rw)) * og
        return self.out_proj(comb.reshape(b, n, d).to(x.dtype))

    def init_state(self, batch_size: int) -> ArbiterDeltaNetState:
        ref = self.out_proj.weight
        ring_dt = self.cfg.ring_dtype
        dense_s = (
            ref.new_zeros((batch_size, self.n_dense, self.head_dim, self.head_dim), dtype=torch.float32)
            if self.n_dense > 0
            else None
        )
        sparse_m = (
            ref.new_zeros((batch_size, self.n_sparse, self.n_slots, self.head_dim), dtype=torch.float32)
            if self.n_sparse > 0
            else None
        )
        return ArbiterDeltaNetState(
            dense_s=dense_s,
            sparse_m=sparse_m,
            k_ring=ref.new_zeros((batch_size, self.cfg.window_size, self.n_heads, self.head_dim), dtype=ring_dt),
            v_ring=ref.new_zeros((batch_size, self.cfg.window_size, self.n_heads, self.head_dim), dtype=ring_dt),
            step_count=ref.new_zeros((batch_size,), dtype=torch.int32),
            conv_hist=ref.new_zeros((batch_size, 3, 3 * self.d_model), dtype=ring_dt),
        )

    def step(self, x: Tensor, state: ArbiterDeltaNetState) -> tuple[Tensor, ArbiterDeltaNetState]:
        if x.ndim != 2 or x.shape[-1] != self.d_model:
            raise ValueError(f"Expected x of shape (B, {self.d_model}), got {tuple(x.shape)}.")
        b, d = x.shape
        h, e = self.n_heads, self.head_dim
        w = self.cfg.window_size
        ring_dt = self.cfg.ring_dtype

        x3 = x.unsqueeze(1)
        qkv = self._proj_qkv(x3).to(ring_dt).to(x.dtype)
        seq = torch.cat((state.conv_hist.to(qkv.dtype), qkv), dim=1)
        c_out = F.silu(self.conv(seq.transpose(1, 2)).transpose(1, 2))
        q, k, v = self._split_heads(c_out, b, 1)
        q, k, v = q[:, 0], k[:, 0], v[:, 0]

        # --- Tier 1: ring write (single-slice scatter) + window softmax read ---
        kb, vb = k.to(ring_dt), v.to(ring_dt)
        pos = (state.step_count % w).long()
        write_idx = pos.view(b, 1, 1, 1).expand(b, 1, h, e)
        k_ring = state.k_ring.scatter(1, write_idx, kb.unsqueeze(1))
        v_ring = state.v_ring.scatter(1, write_idx, vb.unsqueeze(1))

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            read_idx = ((pos[:, None] - self.win_tau[None, :]) % w)[:, :, None, None].expand(b, w, h, e)
            k_win = k_ring.gather(1, read_idx).float()
            v_win = v_ring.gather(1, read_idx).float()
            qw = q.float()
            if self.cfg.win_l2n:
                qw = l2_norm(qw, self.cfg.eps)
                k_win = l2_norm(k_win, self.cfg.eps)

            cnt = (state.step_count + 1).clamp(max=w)
            sc = torch.einsum("bhe,bwhe->bhw", qw, k_win) * self.tau.float().view(1, h, 1) + self.age_bias.float().unsqueeze(0)
            sc = sc.masked_fill(~(self.win_tau[None, :] < cnt[:, None])[:, None, :], float("-inf"))
            weights = torch.softmax(torch.cat((sc, x.new_zeros((b, h, 1), dtype=torch.float32)), dim=2), dim=2)
            rw = torch.einsum("bhw,bwhe->bhe", weights[:, :, :w], v_win)
            sink = weights[:, :, w]
            w_self = weights[:, :, 0]

            nerr = self._compute_nerr(v, vb.float(), rw, w_self)
            bg = self.bgate(x3).float().reshape(b, h)
            rt = torch.sigmoid(self.rlin(x3).float().reshape(b, h))
            b_logits = bg + self.ub.float() * nerr

            archive_parts: list[Tensor] = []
            dense_s_next: Optional[Tensor] = None
            sparse_m_next: Optional[Tensor] = None

            if self.n_dense > 0:
                assert state.dense_s is not None
                g_slow, g_flush = self._dense_decay_parts(x3, b, 1)
                g_tot = g_slow[:, 0] + g_flush[:, 0].unsqueeze(-1)
                beta_d = (self.cfg.bmax * torch.sigmoid(b_logits[:, :self.n_dense]))[:, :, None, None]
                kn = l2_norm(k[:, :self.n_dense].float(), self.cfg.eps)
                qn = l2_norm(q[:, :self.n_dense].float(), self.cfg.eps)
                vf_d = v[:, :self.n_dense].float()
                decayed = state.dense_s.float() * torch.exp(g_tot).unsqueeze(-1)
                km = torch.matmul(kn.unsqueeze(2), decayed).squeeze(2)
                dense_s_next = decayed + beta_d * kn.unsqueeze(-1) * (vf_d - km).unsqueeze(2)
                yd_dense = torch.matmul(dense_s_next.transpose(-1, -2), qn.unsqueeze(-1)).squeeze(-1)
                archive_parts.append(yd_dense)

            if self.n_sparse > 0:
                assert (
                    state.sparse_m is not None
                    and self.sdm_wk is not None
                    and self.sdm_wq is not None
                    and self.sdm_wa is not None
                    and self.sdm_a_log is not None
                    and self.sdm_dt_bias is not None
                )
                hs, p = self.n_sparse, self.cfg.pkm_dim
                k_raw = self.sdm_wk(x).float().reshape(b, hs, 2, p)
                q_raw = self.sdm_wq(x).float().reshape(b, hs, 2, p)
                w_scores, w_idx = product_key_topk(k_raw[..., 0, :], k_raw[..., 1, :], self.w_sparse)
                r_scores, r_idx = product_key_topk(q_raw[..., 0, :], q_raw[..., 1, :], self.r_sparse)
                w_val = F.softmax(w_scores, dim=-1).unsqueeze(-1)
                r_val = F.softmax(r_scores, dim=-1).unsqueeze(-1)

                a_param = self.sdm_a_log.float().exp().view(1, hs, 1, 1)
                dt = F.softplus(self.sdm_wa(x).float() + self.sdm_dt_bias.float().view(1, hs)).view(b, hs, 1, 1)
                alpha_s = torch.exp((-a_param * dt).clamp(min=-20.0))
                beta_s = torch.sigmoid(b_logits[:, self.n_dense:]).view(b, hs, 1, 1)

                wi_exp = w_idx.unsqueeze(-1).expand(-1, -1, -1, e)
                ri_exp = r_idx.unsqueeze(-1).expand(-1, -1, -1, e)
                vf_s = v[:, self.n_dense:].float().unsqueeze(2)
                m_prev = state.sparse_m.float()
                m_tilde = alpha_s * torch.gather(m_prev, 2, wi_exp)
                m_new = m_tilde + beta_s * w_val * (vf_s - m_tilde)
                sparse_m_next = m_prev.scatter(2, wi_exp, m_new)
                yd_sparse = (r_val * torch.gather(sparse_m_next, 2, ri_exp)).sum(dim=2)
                archive_parts.append(yd_sparse)

            yd = rms_norm(archive_parts[0] if len(archive_parts) == 1 else torch.cat(archive_parts, dim=1), self.cfg.eps)
            og = F.silu(self.ogate(x3).float().reshape(b, h, e))
            comb = (rw + (sink * rt).unsqueeze(-1) * (yd - rw)) * og
        next_hist = torch.cat((state.conv_hist[:, 1:].to(qkv.dtype), qkv), dim=1).to(ring_dt)
        next_state = ArbiterDeltaNetState(
            dense_s=dense_s_next,
            sparse_m=sparse_m_next,
            k_ring=k_ring,
            v_ring=v_ring,
            step_count=(state.step_count + 1).to(torch.int32),
            conv_hist=next_hist,
        )
        return self.out_proj(comb.reshape(b, d).to(x.dtype)), next_state
