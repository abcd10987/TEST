# Two KV-Cache Strategies: PagedAttention vs. Dynamic Memory Sparsification

## 1. PagedAttention (vLLM)

The core idea is to borrow virtual memory concepts from operating systems: instead of allocating one contiguous GPU memory block per sequence's KV-cache, PagedAttention splits the cache into fixed-size blocks (typically 16 tokens each) that can be scattered across physical memory and tracked via a block table. This eliminates the internal fragmentation that wastes 60–80% of KV-cache memory under traditional contiguous allocation.

The tradeoff is minimal: PagedAttention preserves every KV-pair exactly, so there is zero information loss. The only cost is a small overhead from indirect memory access through the block table. However, it does not reduce the actual volume of cached data — it only packs it more efficiently.

Choose this as the default infrastructure layer in any production serving system. It is architecture-agnostic, requires no model changes, and composes freely with other compression techniques on top. vLLM's dominance in open-source LLM serving is largely built on this foundation.

## 2. Dynamic Memory Sparsification (DMS)

The core idea is to train the model itself to decide which tokens to evict from the KV-cache, using differentiable Gumbel-sigmoid sampling on a single repurposed attention neuron — adding zero new parameters. A delayed eviction mechanism keeps flagged tokens accessible in a sliding window before final deletion, allowing the model to extract residual information first.

The tradeoff is lossy compression: discarded tokens are permanently gone, risking information loss if eviction decisions are imperfect. DMS also requires ~1,000 fine-tuning steps, unlike zero-shot methods. In return, it achieves 8× compression while sometimes improving accuracy over budget-matched baselines.

Choose this when you can afford minimal fine-tuning and need aggressive memory reduction for long-context reasoning, multi-turn chat, or chain-of-thought workloads where cache size is the primary throughput bottleneck.