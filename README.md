# ArbiterDeltaNet

**ArbiterDeltaNet** is a two-tier sequence mixer discovered through an evolutionary architecture search. It pairs exact local sliding-window attention with a hybrid dense/sparse long-term delta archive, using the local window itself as an **arbiter** that controls both *what* gets written to long-term memory and *when* long-term memory is read.

![ArbiterDeltaNet Architecture](assets/architecture.png)

## How It Works

1. **Shared Frontend**: Projects input $x$ to $Q, K, V$ followed by a causal depthwise `Conv1d` ($k=4$) + `SiLU`. Keys and values are stored in a `bf16` ring buffer of length $W$.
2. **Tier 1 — Sliding-Window Attention (Local Cache & Arbiter)**: Runs exact causal softmax attention over the last $W$ tokens (L2-normalized $Q, K$, learned scale $\tau$, and relative age bias) with an extra **0-logit attention sink**. It outputs:
   - `rw`: local window readout.
   - `sink` $\in (0, 1)$: attention mass on the sink, indicating a local window miss.
   - `nerr`: causal window prediction error $\|v - r_{w,\text{ref}}\|^2$.
3. **Arbiter Coupling**:
   - **Surprise-gated writing**: Window prediction error modulates Tier 2's write strength via `b_logits = bgate(x) + ub * nerr`, focusing archive writes on information the local window could not predict.
   - **Sink-gated reading**: Blends Tier 1 and Tier 2 via `(1 - sink * rt) * rw + (sink * rt) * yd` (with `rt = σ(rlin(x))`), trusting the local window on hits and routing to the archive on misses.
4. **Tier 2 — Hybrid Long-Term Archive**: Splits heads into $H = H_{\text{dense}} + H_{\text{sparse}}$, concatenated and normalized with `RMSNorm`:
   - **Dense Delta Archive** ($H_d$ heads): Gated delta rule ($S \in \mathbb{R}^{E \times E}$ per head) with two-timescale decay (per-channel slow decay + per-head scalar flush) and an overflow-safe 4D-factored chunkwise solver.
   - **Sparse Delta Memory (SDM)** ($H_s$ heads): Slot memory ($M \in \mathbb{R}^{N_{\text{slots}} \times E}$, $N_{\text{slots}} = \text{pkm\_dim}^2$) with product-key top-$k$ write/read addressing and a chunkwise parallel scan.

## Quick Usage

Supports both chunkwise-parallel training (`forward`) and $O(1)$-per-step recurrent inference (`step`):

```python
import torch
from adn import ArbiterDeltaNet, ArbiterDeltaNetConfig

# Hybrid config: 2 dense delta heads + 2 sparse SDM heads
cfg = ArbiterDeltaNetConfig(d_model=256, n_heads=4, n_dense_heads=2)
layer = ArbiterDeltaNet(cfg)

# Parallel forward pass (training)
x = torch.randn(2, 128, 256)
y = layer(x)

# Recurrent step-by-step pass (inference)
state = layer.init_state(batch_size=2)
y_t, state = layer.step(x[:, 0], state)
```
