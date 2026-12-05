# ArbiterDeltaNet

**ArbiterDeltaNet** is a two-tier sequence mixer discovered through an evolutionary architecture search. It pairs exact local sliding-window attention with a long-term delta archive, using the local window itself as an **arbiter** that controls both *what* gets written to long-term memory and *when* long-term memory is read.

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
4. **Tier 2 — Long-Term Delta Archive**:
   - **Dense Delta Archive** ([adn.py](adn.py), default 4 dense heads): Gated delta rule ($S \in \mathbb{R}^{E \times E}$ per head) with two-timescale decay (per-channel slow decay + per-head scalar flush) and an overflow-safe 4D-factored chunkwise solver. Optional Sparse Delta Memory (SDM) heads ($M \in \mathbb{R}^{N \times E}$, $N = p^2$ for `p = pkm_dim`) are supported via `n_dense_heads`, though early tests show sparse heads to be less performant than dense heads.
   - **ADN + Gated DeltaNet-2** ([adn_gdn2.py](adn_gdn2.py), strongest variant): Composes Tier-1 arbitration with Gated DeltaNet-2's decoupled channel-wise erase ($b_t$) and write ($w_t$) gates inside the same 4D-factored chunk solve, achieving >99.3% across all 9 runs on Mixed-256, Long-512, and DocSwitch-256.

## Quick Usage

Both modules support chunkwise-parallel training (`forward`) and $O(1)$-per-step recurrent inference (`step`):

```python
import torch
from adn import ArbiterDeltaNet, ArbiterDeltaNetConfig
from adn_gdn2 import ArbiterGDN2Config, ArbiterGDN2Mixer

x = torch.randn(2, 128, 256)

# 1. Standard ArbiterDeltaNet (default: 4 dense heads)
adn = ArbiterDeltaNet(ArbiterDeltaNetConfig(d_model=256, n_heads=4))
y = adn(x)
state = adn.init_state(batch_size=2)
y_t, state = adn.step(x[:, 0], state)

# 2. ArbiterDeltaNet + Gated DeltaNet-2 (decoupled channel-wise erase/write)
gdn2 = ArbiterGDN2Mixer(ArbiterGDN2Config(d_model=256, n_heads=4))
y, _ = gdn2(x)
state = gdn2.init_state(batch_size=2, device=x.device)
y_t, state = gdn2.step(x[:, 0], state)
```

## Paper & Benchmarks

- **Preprint**: [ArbiterDeltaNet_manuscript.pdf](ArbiterDeltaNet_manuscript.pdf) — *ArbiterDeltaNet: attention-sink and causal-error arbitration for fixed-state sequence modelling*
- **Main Benchmark**: [notebooks/ArbiterDeltaNet_Titans_SDM_Benchmark.ipynb](notebooks/ArbiterDeltaNet_Titans_SDM_Benchmark.ipynb) — State-matched (`~143.5–144.0 KB/item` at `d_model=256`) multi-seed MQAR & systems benchmark comparing ArbiterDeltaNet (4+0 dense and 2+2 hybrid) against Google's Titans-MAG and Sparse Delta Memory (SDM).
- **Ablations & Baselines**: [notebooks/ArbiterDeltaNet_Ablations_and_Baselines.ipynb](notebooks/ArbiterDeltaNet_Ablations_and_Baselines.ipynb) — Controlled multi-seed component ablations (sink routing, causal surprise, rapid flush) alongside pure Gated DeltaNet and elevated inner-LR Titans-MAG baselines.
- **GDN-2 Composition & Diagnostics**: [notebooks/ArbiterDeltaNet_GDN2_and_Diagnostics.ipynb](notebooks/ArbiterDeltaNet_GDN2_and_Diagnostics.ipynb) — Side-by-side Gated DeltaNet-2 composability benchmark and single-KV mechanistic tracing of storage, retention, and retrieval on Long-512.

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
