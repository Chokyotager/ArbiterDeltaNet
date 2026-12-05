# ArbiterDeltaNet

**ArbiterDeltaNet** is a two-tier sequence mixer discovered through an evolutionary architecture search. It pairs exact local sliding-window attention with a hybrid dense/sparse long-term delta archive, using the local window itself as an **arbiter** that controls both *what* gets written to long-term memory and *when* long-term memory is read.

![ArbiterDeltaNet Architecture](assets/architecture.png)

## How It Works

1. **Shared Frontend**: Projects input $x$ to $Q, K, V$ followed by a causal depthwise `Conv1d` ($k=4$) + `SiLU`. Keys and values are cached in a `bf16` ring buffer of length $W$.
2. **Tier 1 — Sliding-Window Attention (Local Cache & Arbiter)**: Runs exact causal softmax attention over the last $W$ tokens (L2-normalized $Q, K$, learned scale $\tau$, and relative age bias) with an extra **0-logit attention sink**. It outputs:
   - `rw`: local window readout.
   - `sink` $\in (0, 1)$: attention mass on the sink, indicating a local window miss.
   - `nerr`: causal window prediction error $\|v - r_w\|^2$ (excluding self-attention).
3. **Arbiter Coupling**:
   - **Surprise-gated writing**: Window prediction error modulates Tier 2's write strength via `b_logits = bgate(x) + ub * nerr`, focusing archive writes on information the local window could not predict.
   - **Sink-gated reading**: Blends Tier 1 and Tier 2 via `(1 - sink * rt) * rw + (sink * rt) * yd` (with `rt = σ(rlin(x))`), trusting the local window on hits and routing to the archive on misses.
4. **Tier 2 — Hybrid Long-Term Archive**: Splits heads into $H = H_d + H_s$ (default: all dense, 4 dense heads recommended), concatenated and normalized with `RMSNorm`:
   - **Dense Delta Archive** ($H_d$ heads): Gated delta rule ($S \in \mathbb{R}^{E \times E}$ per head) with two-timescale decay (per-channel slow decay + per-head scalar flush) and an overflow-safe 4D-factored chunkwise solver.
   - **Sparse Delta Memory (SDM)** ($H_s$ heads, optional): Slot memory ($M \in \mathbb{R}^{N \times E}$, where $N = p^2$ for `p = pkm_dim`) with product-key top-$k$ write/read addressing and a chunkwise parallel scan. *(Note: early tests show sparse heads to be less performant than dense heads.)*

## Quick Usage

Supports both chunkwise-parallel training (`forward`) and $O(1)$-per-step recurrent inference (`step`):

```python
import torch
from adn import ArbiterDeltaNet, ArbiterDeltaNetConfig

# Default (recommended): 4 dense delta heads
cfg = ArbiterDeltaNetConfig(d_model=256, n_heads=4)
# Optional hybrid (e.g., 3 dense + 1 sparse SDM head):
# cfg = ArbiterDeltaNetConfig(d_model=256, n_heads=4, n_dense_heads=3)
layer = ArbiterDeltaNet(cfg)

# Parallel forward pass (training)
x = torch.randn(2, 128, 256)
y = layer(x)

# Recurrent step-by-step pass (inference)
state = layer.init_state(batch_size=2)
y_t, state = layer.step(x[:, 0], state)
```

## Paper & Benchmarks

- **Preprint**: [ArbiterDeltaNet_manuscript.pdf](ArbiterDeltaNet_manuscript.pdf) — *ArbiterDeltaNet: attention-sink and causal-error arbitration for fixed-state sequence modelling*
- **Main Benchmark**: [ArbiterDeltaNet_Titans_SDM_Benchmark.ipynb](ArbiterDeltaNet_Titans_SDM_Benchmark.ipynb) — State-matched (`~143.5–144.0 KB/item` at `d_model=256`) multi-seed MQAR & systems benchmark comparing ArbiterDeltaNet (4+0 dense and 2+2 hybrid) against Google's Titans-MAG and Sparse Delta Memory (SDM).
- **Ablations & Baselines**: [ArbiterDeltaNet_Ablations_and_Baselines.ipynb](ArbiterDeltaNet_Ablations_and_Baselines.ipynb) — Controlled multi-seed component ablations (sink routing, causal surprise, rapid flush) alongside pure Gated DeltaNet and elevated inner-LR Titans-MAG baselines.

## Citation

If you use ArbiterDeltaNet in your work, please cite:

```bibtex
@software{lam2026arbiterdeltanet,
  author = {Lam, Hilbert},
  title  = {ArbiterDeltaNet},
  year   = {2026},
  url    = {https://github.com/Chokyotager/ArbiterDeltaNet}
}
```
