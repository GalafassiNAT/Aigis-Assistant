# Project AIGIS — Study Guide, Research Papers & Recommended Readings

This document compiles the foundational **research papers**, **reference books**, and **engineering guides** to master the technologies driving this project: Transformer architectures, Parameter-Efficient Fine-Tuning (PEFT/LoRA), quantization, agentic tool execution, and local LLM systems engineering.

---

## 1. Seminal Research Papers

### 1.1. Parameter-Efficient Fine-Tuning (PEFT / LoRA / QLoRA)
1. **LoRA: Low-Rank Adaptation of Large Language Models** (Hu et al., 2021)
   - *Core Takeaway:* Introduced the low-rank matrix decomposition technique $W + B \times A$. Essential reading for understanding why training less than 1% of parameters achieves full fine-tuning performance.
   - *Link:* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. **QLoRA: Efficient Finetuning of Quantized LLMs** (Dettmers et al., 2023)
   - *Core Takeaway:* Introduced 4-bit NormalFloat (`NF4`), double quantization, and paged optimizers, making it feasible to fine-tune 7B–65B models on consumer GPUs (such as Colab's 16GB T4).
   - *Link:* [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
3. **Instruction Tuning with GPT-4** (Peng et al., 2023)
   - *Core Takeaway:* How structured multi-turn synthetic instruction datasets guide persona alignment and reduce base model hallucinations.
   - *Link:* [arXiv:2304.03277](https://arxiv.org/abs/2304.03277)

### 1.2. Transformer Foundations & Base Models
4. **Attention Is All You Need** (Vaswani et al., 2017)
   - *Core Takeaway:* The groundbreaking paper that introduced the Transformer architecture, scaled dot-product attention, and multi-head projection tensors.
   - *Link:* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
5. **Qwen2.5 Technical Report** (Qwen Team, 2024)
   - *Core Takeaway:* Structural breakdown of the base model powering Aigis (Qwen2.5-Coder), detailing RoPE embeddings, SwiGLU activation, and context scaling.
   - *Link:* [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)

### 1.3. Autonomous Agents & Tool Use
6. **ReAct: Synergizing Reasoning and Acting in Language Models** (Yao et al., 2022)
   - *Core Takeaway:* The paradigm implemented in `core/client.py` (interleaving Thought -> Action/Tool -> Observation -> Response).
   - *Link:* [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
7. **Toolformer: Language Models Can Teach Themselves to Use Tools** (Schick et al., 2023)
   - *Core Takeaway:* Autonomous self-supervised learning for API call triggers.
   - *Link:* [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)

### 1.4. Quantization, Mixture-of-Experts (MoE) & Self-Rewriting
8. **Mixtral of Experts** (Jiang et al., 2024)
   - *Core Takeaway:* Concise landmark paper demonstrating how sparse MoE models (8x7B) activate only a small subset of experts per token via a learned router, matching much larger dense models at a fraction of inference compute.
   - *Link:* [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)
9. **Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees** (Chowdhury et al., RPI & IBM Research — ICLR 2026)
   - *Core Takeaway:* Proves theoretically and empirically why uniform low-bit quantization degrades MoEs and introduces expert-wise mixed-precision bit allocation guided by router $L_2$-norm changes and intra-neuron variance — grounding dynamic quants like `UD-Q4_K_XL` and `UD-Q3_K_XL`.
   - *Link:* [arXiv:2604.06515](https://arxiv.org/abs/2604.06515)
10. **Language Models Can Rewrite Their Own Weights** (Fan et al., UIUC / CMU / Princeton / Stanford / Yale — Nov 2026)
    - *Core Takeaway:* Introduces gradient-free *self-rewriting*, where an open 27B model diagnoses failures and edits its own weights via forward passes alone, demonstrating scale emergence — a key reference for contrasting *External Memory* vs *Offline LoRA/DPO* vs *Self-Rewriting* in the capstone thesis.
    - *Link:* [arXiv:2611.21885](https://arxiv.org/abs/2611.21885)

---

## 2. Recommended Books

### 2.1. The Ultimate Practical Book
- **"Build a Large Language Model (from Scratch)"** — *Sebastian Raschka (Manning Publications, 2024)*
  - **Why Read:** Hands down the single best book for practical understanding. Raschka builds a complete GPT-like LLM from pure Python/PyTorch line by line, implements multi-head attention, loads pre-trained weights, creates instruction datasets, and implements LoRA from scratch.

### 2.2. Core Deep Learning & NLP Engineering
- **"Deep Learning"** — *Ian Goodfellow, Yoshua Bengio, and Aaron Courville (MIT Press)*
  - **Why Read:** The foundational reference for gradient descent, linear algebra, and neural optimizers (like AdamW).
- **"Natural Language Processing with Transformers"** — *Lewis Tunstall, Leandro von Werra, and Thomas Wolf (O'Reilly)*
  - **Why Read:** Written by Hugging Face leads. Explains production workflows with `transformers`, `datasets`, and tokenization pipelines.

---

## 3. High-Value Articles & Interactive Guides

1. **Sebastian Raschka's Blog (Ahead of AI):**
   - Key Post: *"Practical Tips for Finetuning LLMs Using LoRA"* (deep empirical benchmark on optimal $r$, alpha scaling, and target projection layers).
   - [aheadofai.com](https://magazine.aheadofai.com/)
2. **Unsloth Engineering Notes:**
   - Visual guides explaining how manual Triton kernel rewrites achieve 2x–5x training acceleration without accuracy degradation.
   - [docs.unsloth.ai](https://docs.unsloth.ai/)
3. **Jay Alammar — The Illustrated Transformer:**
   - The clearest visual and geometric breakdown of attention matrix interactions.
   - [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/)
4. **Maarten Grootendorst — Visual Guides to Quantization & MoE:**
   - *A Visual Guide to Quantization:* intuitive walkthrough of FP16, INT8, Q4, GGUF, and mixed-precision ([newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)).
   - *A Visual Guide to Mixture of Experts (MoE):* routers, sparse experts, and load balancing explained visually ([newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)).
5. **Hugging Face Blog — Mixture of Experts Explained:**
   - Practical bridge from MoE theory to memory-constrained local inference ([huggingface.co/blog/moe](https://huggingface.co/blog/moe)).
6. **Ablation Studies in Practice:**
   - Applied directly in Aigis's empirical ledger at [docs/benchmarks/BENCHMARK_LOG_EN.md](benchmarks/BENCHMARK_LOG_EN.md) (isolating `f16` vs `q8_0` KV cache, Flash Attention `on` vs `off`, cold vs cached prefix TTFT, and `0-VRAM` CPU OCR isolation).
7. **Roofline Model, Memory Bandwidth & LLM Inference Physics:**
   - **EleutherAI — Transformer Math 101:** back-of-the-envelope VRAM sizing (weights + KV cache + activations) and why `batch=1` decode is memory-bandwidth bound ([blog.eleuther.ai/transformer-math](https://blog.eleuther.ai/transformer-math/)).
   - **Google DeepMind / Jax-ML — How to Scale Your Model (Roofline & Arithmetic Intensity):** arithmetic intensity (FLOPs/byte) across GPU and CPU memory hierarchies ([jax-ml.github.io/scaling-book/roofline](https://jax-ml.github.io/scaling-book/roofline/)).
   - **vLLM / PagedAttention (`arXiv:2309.06180`):** KV Cache fragmentation in VRAM and prefix invalidation cost ([arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)).
   - **Linux DRM / `amdgpu` Memory Pools (VRAM vs GTT):** why AMD drivers silently spill VRAM into system RAM over PCIe when headroom runs out (monitored via `/sys/class/drm/card*/device/mem_info_gtt_used`).
8. **Graph Memory, Long-Context Pitfalls & Decoupled Channel Routing:**
   - **GraphRAG (`arXiv:2404.16130`) & HippoRAG (`arXiv:2405.14831`):** multi-hop graph retrieval and structured synthesis across linked Markdown notes without blowing up the prompt window ([arxiv.org/abs/2404.16130](https://arxiv.org/abs/2404.16130), [arxiv.org/abs/2405.14831](https://arxiv.org/abs/2405.14831)).
   - **Lost in the Middle (`arXiv:2307.03172`) & MemGPT (`arXiv:2310.08560`):** why naive context stuffing degrades reasoning and why working memory must stay compact (`<= 80` tokens for mood snapshot).
   - **Enterprise Integration Patterns (Gregor Hohpe):** *Content-Based Router* and *Message Channel* patterns applied in `core/communication_router.py`.
9. **Tool Calling at Scale, Code Mode & Linux Sandboxing:**
   - **Cloudflare Engineering — *Code Mode: the better way to use MCP*:** collapsing large tool catalogs into sandboxed code execution (`codeMcpServer` / `search()` + `execute()`) to shrink schema bloat and eliminate multi-turn round-trips ([blog.cloudflare.com/code-mode](https://blog.cloudflare.com/code-mode/)).
   - **Anthropic Engineering — *Code Execution with MCP* & *Building Effective Agents*:** progressive disclosure and keeping intermediate tool payloads out of the context window ([anthropic.com/engineering](https://www.anthropic.com/engineering)).
   - **Gorilla (`arXiv:2305.15334`):** empirical study on tool-selection degradation in 7B–13B models as tool catalogs expand ([arxiv.org/abs/2305.15334](https://arxiv.org/abs/2305.15334)).
   - **`bubblewrap` (`bwrap`) & Linux `seccomp`:** lightweight user-namespace sandboxing (~25–40 ms cold start without container daemon overhead) for safe local script execution ([github.com/containers/bubblewrap](https://github.com/containers/bubblewrap)).
10. **Strict Config Separation & TTS Text Normalization:**
    - **The Twelve-Factor App — Factor III (*Config*):** strict separation between versioned codebase and private environment identity/habits (`data/user_seed.json`, `data/habits.json`, `.env`), combined with boot-time prompt composition so static Prefix KV Cache stays intact ([12factor.net/config](https://12factor.net/config)).
    - **RNN Approaches to Text Normalization: A Challenge (Sproat & Jaitly, Google — `arXiv:1611.00068`):** foundational taxonomy of semiotic classes (*numbers*, *abbreviations*, *acronyms*, *dates*) weighing deterministic algorithmic normalizers + external lexicons against neural rewrite models before TTS synthesis ([arxiv.org/abs/1611.00068](https://arxiv.org/abs/1611.00068)).
11. **Hybrid Linear Attention (`Qwen3.5`), Hybrid RAG & Tool-Calling Benchmarks:**
    - **Gated Delta Networks: Improving Mamba2 with Delta Rule (Yang et al., `arXiv:2412.06464`):** mathematical basis for the 3:1 hybrid architecture in `Qwen3.5-9B` / `35B-A3B` (~4× lower KV Cache per token) ([arxiv.org/abs/2412.06464](https://arxiv.org/abs/2412.06464)).
    - **Reciprocal Rank Fusion (Cormack et al., SIGIR 2009):** rank-based fusion of lexical (`tsvector`/BM25) and semantic (`pgvector` HNSW) retrieval without score-scale tuning.
    - **Generative Agents (Park et al., `arXiv:2304.03442`):** *Recency × Relevance × Importance* scoring for personality-aware memory retrieval ([arxiv.org/abs/2304.03442](https://arxiv.org/abs/2304.03442)).
    - **Berkeley Function Calling Leaderboard (BFCL v3/v4):** standard *single-turn* and *multi-turn* tool-calling benchmark.
    - **Zep: A Temporal Knowledge Graph Architecture for Agent Memory (Rasmussen et al., `arXiv:2501.13956`):** bi-temporal knowledge graphs (`valid_from` / `valid_to`) for evolving facts without losing history ([arxiv.org/abs/2501.13956](https://arxiv.org/abs/2501.13956)).
    - **Ontology Engineering 101 (Noy & McGuinness, Stanford):** classical guide favoring minimal schemas over over-formalized OWL ontologies.
    - **Complementary Learning Systems (McClelland et al., 1995) & Titans (`arXiv:2501.00663`):** hippocampus/neocortex duality and test-time neural memory updates ([arxiv.org/abs/2501.00663](https://arxiv.org/abs/2501.00663)).
    - **Transformers Learn In-Context by Gradient Descent (von Oswald et al., `arXiv:2212.07677`):** mathematical link between in-context learning and implicit gradient descent ([arxiv.org/abs/2212.07677](https://arxiv.org/abs/2212.07677)).
