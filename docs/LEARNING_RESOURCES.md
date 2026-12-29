# Project AIGIS — Guia de Estudos, Artigos & Leituras Recomendadas

Este documento reúne os principais **artigos científicos seminais (*papers*)**, **livros de referência** e **conteúdos práticos** para aprofundar o entendimento sobre as tecnologias utilizadas no projeto: arquitetura de Transformers, técnicas de adaptação eficiente (LoRA/PEFT), quantização, *tool use* e engenharia de sistemas com LLMs locais.

---

## 1. Artigos Seminais Fundamentais (*Research Papers*)

### 1.1. Adaptação Eficiente & Fine-Tuning (PEFT / LoRA / QLoRA)
1. **LoRA: Low-Rank Adaptation of Large Language Models** (Hu et al., 2021)
   - *O que explica:* O paper original que introduziu a técnica de decomposição matricial $W + B \times A$. Leitura obrigatória para entender a matemática por trás da redução de 99% dos gradientes treináveis.
   - *Link:* [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
2. **QLoRA: Efficient Finetuning of Quantized LLMs** (Dettmers et al., 2023)
   - *O que explica:* Introduziu o tipo de dado `NF4` (NormalFloat4), *Double Quantization* e paginação de gradientes, permitindo treinar modelos de 7B–65B em GPUs de consumo de 8GB–16GB (como a T4 do Colab).
   - *Link:* [arXiv:2305.14314](https://arxiv.org/abs/2305.14314)
3. **Instruction Tuning with GPT-4** (Peng et al., 2023)
   - *O que explica:* Como datasets sintéticos multi-turn refinam a aderência a instruções e a persona do assistente.
   - *Link:* [arXiv:2304.03277](https://arxiv.org/abs/2304.03277)

### 1.2. Arquitetura de Transformers & Modelos Base
4. **Attention Is All You Need** (Vaswani et al., 2017)
   - *O que explica:* O artigo fundamental que inventou o Transformer, explicando o mecanismo de *Scaled Dot-Product Attention*, projeções Q, K, V e matrizes multi-head.
   - *Link:* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
5. **Qwen2.5 Technical Report** (Qwen Team, 2024)
   - *O que explica:* A arquitetura específica do modelo que usamos como cérebro da Aigis (Qwen2.5-Coder), incluindo RoPE, SwiGLU e janelas de contexto estendidas.
   - *Link:* [arXiv:2412.15115](https://arxiv.org/abs/2412.15115)

### 1.3. Agentes, Raciocínio & Execução de Ferramentas (*Tool Use*)
6. **ReAct: Synergizing Reasoning and Acting in Language Models** (Yao et al., 2022)
   - *O que explica:* O padrão arquitetural que usamos no `core/client.py` (intercalar Pensamento -> Ação/Ferramenta -> Observação -> Resposta final).
   - *Link:* [arXiv:2210.03629](https://arxiv.org/abs/2210.03629)
7. **Toolformer: Language Models Can Teach Themselves to Use Tools** (Schick et al., 2023)
   - *O que explica:* Como modelos aprendem autonomamente a decidir *quando* e *quais* APIs chamar para resolver tarefas.
   - *Link:* [arXiv:2302.04761](https://arxiv.org/abs/2302.04761)

### 1.4. Quantização, Mixture-of-Experts (MoE) & Auto-Adaptação (*Self-Rewriting*)
8. **Mixtral of Experts** (Jiang et al., 2024)
   - *O que explica:* Artigo clássico e direto sobre como modelos *Sparse Mixture-of-Experts* (8x7B) ativam apenas um subconjunto de *experts* por token via *router*, atingindo qualidade de modelos densos muito maiores com fração do custo de inferência.
   - *Link:* [arXiv:2401.04088](https://arxiv.org/abs/2401.04088)
9. **Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees** (Chowdhury et al., RPI & IBM Research — ICLR 2026)
   - *O que explica:* Demonstra teórica e empiricamente por que quantização uniforme degrada MoEs em baixos bits e propõe alocação mista por *expert* baseada na variação da norma $L_2$ do *router* (experts menos alterados capturam padrões raros e críticos, exigindo maior precisão) e variância intra-neurônio — embasando quantizações dinâmicas como `UD-Q4_K_XL` e `UD-Q3_K_XL`.
   - *Link:* [arXiv:2604.06515](https://arxiv.org/abs/2604.06515)
10. **Language Models Can Rewrite Their Own Weights** (Fan et al., UIUC / CMU / Princeton / Stanford / Yale — Nov 2026)
    - *O que explica:* Introduz *self-rewriting*, onde um modelo aberto de 27B diagnostica os próprios erros e edita seus pesos apenas com *forward passes* (sem gradientes e sem retreino), evidenciando que a capacidade emerge com escala — referência essencial para contrastar *Memória Externa* vs *LoRA/DPO Offline* vs *Self-Rewriting* no TCC.
    - *Link:* [arXiv:2611.21885](https://arxiv.org/abs/2611.21885)

---

## 2. Livros Recomendados

### 2.1. O Livro Definitivo para o seu Momento
- **"Build a Large Language Model (from Scratch)"** — *Sebastian Raschka (Manning Publications, 2024)*
  - **Por que ler:** É sem dúvida o melhor livro da atualidade para quem quer entender tudo por dentro. Ele constrói um LLM completo linha por linha em Python/PyTorch puro, implementa o mecanismo de atenção, pré-treina o modelo e depois ensina exatamente a criar datasets de instrução e implementar LoRA do zero.

### 2.2. Fundamentos de Deep Learning & Engenharia de IA
- **"Deep Learning"** — *Ian Goodfellow, Yoshua Bengio e Aaron Courville (MIT Press)*
  - **Por que ler:** A bíblia matemática de redes neurais, álgebra linear, gradientes e otimizadores (como o AdamW que configuramos no script).
- **"Natural Language Processing with Transformers"** — *Lewis Tunstall, Leandro von Werra e Thomas Wolf (O'Reilly)*
  - **Por que ler:** Escrito pelos próprios criadores e engenheiros chefes da Hugging Face. Ensina a usar a biblioteca `transformers`, `datasets` e `accelerate` na prática.

---

## 3. Blogs, Repositórios e Guias Práticos na Web

1. **Blog do Sebastian Raschka (Ahead of AI):**
   - Artigo seminal: *"Practical Tips for Finetuning LLMs Using LoRA"* (analisa benchmarks empíricos sobre qual valor de $r$ escolher, quais camadas adaptar e qual taxa de aprendizado usar).
   - [aheadofai.com](https://magazine.aheadofai.com/)
2. **Unsloth Documentation & Notebooks:**
   - Guias visuais e explicações técnicas de como eles aceleram o treino em 2x–5x reescrevendo kernels CUDA em Triton.
   - [docs.unsloth.ai](https://docs.unsloth.ai/)
3. **Jay Alammar — The Illustrated Transformer:**
   - O melhor guia visual intuitivo sobre como vetores e pesos viajam dentro das matrizes de atenção.
   - [jalammar.github.io/illustrated-transformer](https://jalammar.github.io/illustrated-transformer/)
4. **Maarten Grootendorst — Guias Visuais de Quantização & MoE:**
   - *A Visual Guide to Quantization:* explicação visual passo a passo de FP16, INT8, Q4, GGUF e *mixed-precision* ([newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization)).
   - *A Visual Guide to Mixture of Experts (MoE):* como *routers*, *experts* esparsos e balanceamento de carga funcionam ([newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)).
5. **Hugging Face Blog — Mixture of Experts Explained:**
   - Guia prático conectando teoria de MoEs à inferência em hardware limitado ([huggingface.co/blog/moe](https://huggingface.co/blog/moe)).
6. **Estudos de Ablação (*Ablation Studies*) na Prática:**
   - Metodologia aplicada diretamente no registro experimental da Aigis em [docs/benchmarks/BENCHMARK_LOG.md](benchmarks/BENCHMARK_LOG.md) (isolando KV `f16` vs `q8_0`, Flash Attention `on` vs `off`, prefixo frio vs cacheado e impacto `0-VRAM` do OCR em CPU).
7. **Roofline Model, Largura de Banda & Física de Inferência LLM:**
   - **EleutherAI — Transformer Math 101:** contas de guardanapo de VRAM (pesos + KV cache + ativações) e por que *decode* (`batch=1`) é *memory-bandwidth bound* ([blog.eleuther.ai/transformer-math](https://blog.eleuther.ai/transformer-math/)).
   - **Google DeepMind / Jax-ML — How to Scale Your Model (Roofline & Arithmetic Intensity):** intensidade aritmética (FLOPs/byte) aplicada a GPUs e CPUs ([jax-ml.github.io/scaling-book/roofline](https://jax-ml.github.io/scaling-book/roofline/)).
   - **vLLM / PagedAttention (`arXiv:2309.06180`):** fragmentação de KV Cache em VRAM e custo de invalidação de prefixo ([arxiv.org/abs/2309.06180](https://arxiv.org/abs/2309.06180)).
   - **Linux DRM / `amdgpu` Memory Pools (VRAM vs GTT):** como o driver AMD faz *spillover* silencioso de VRAM para RAM via PCIe quando a margem acaba (monitorado via `/sys/class/drm/card*/device/mem_info_gtt_used`).
8. **Memória em Grafo, Contexto Longo & Roteamento Desacoplado de Canais:**
   - **GraphRAG (`arXiv:2404.16130`) & HippoRAG (`arXiv:2405.14831`):** recuperação multi-salto e síntese estruturada sobre grafos de documentos sem estourar a janela de contexto ([arxiv.org/abs/2404.16130](https://arxiv.org/abs/2404.16130), [arxiv.org/abs/2405.14831](https://arxiv.org/abs/2405.14831)).
   - **Lost in the Middle (`arXiv:2307.03172`) & MemGPT (`arXiv:2310.08560`):** por que injetar notas inteiras no prompt degrada a atenção e como separar contexto de trabalho compacto de memória recuperada sob demanda.
   - **Enterprise Integration Patterns (Gregor Hohpe):** padrões *Content-Based Router* e *Message Channel* aplicados ao `core/communication_router.py`.
9. **Tool Calling em Escala, Code Mode & Sandboxing Linux:**
   - **Cloudflare Engineering — *Code Mode: the better way to use MCP*:** como colapsar dezenas/milhares de tools em código TypeScript/Python dentro de sandbox reduz overhead de schemas no prompt e evita múltiplos *round-trips* ([blog.cloudflare.com/code-mode](https://blog.cloudflare.com/code-mode/)).
   - **Anthropic Engineering — *Code Execution with MCP* & *Building Effective Agents*:** *progressive disclosure* e filtragem de payloads intermediários fora do contexto do LLM ([anthropic.com/engineering](https://www.anthropic.com/engineering)).
   - **Gorilla (`arXiv:2305.15334`):** estudo empírico de degradação de *tool calling* em modelos 7B–13B conforme o catálogo cresce ([arxiv.org/abs/2305.15334](https://arxiv.org/abs/2305.15334)).
   - **`bubblewrap` (`bwrap`) & Linux `seccomp`:** sandboxing leve em *user namespace* (~25–40 ms de cold-start, sem containers pesados) para execução local segura ([github.com/containers/bubblewrap](https://github.com/containers/bubblewrap)).
10. **Separação Código vs Config & Normalização de Texto para TTS:**
    - **The Twelve-Factor App — Fator III (*Config*):** separação estrita entre código versionado e identidade/configurações privadas do ambiente (`data/user_seed.json`, `data/habits.json`, `.env`), mantendo composição estática do prompt no boot para preservar o Prefix KV Cache ([12factor.net/config](https://12factor.net/config)).
    - **RNN Approaches to Text Normalization: A Challenge (Sproat & Jaitly, Google — `arXiv:1611.00068`):** taxonomia clássica de classes semióticas (*numbers*, *abbreviations*, *acronyms*, *dates*) contrastando normalizadores algorítmicos determinísticos + léxicos externos vs redes neurais antes da síntese TTS ([arxiv.org/abs/1611.00068](https://arxiv.org/abs/1611.00068)).
11. **Atenção Linear Híbrida (`Qwen3.5`), RAG Híbrido & Benchmarks de Tool Calling:**
    - **Gated Delta Networks: Improving Mamba2 with Delta Rule (Yang et al., `arXiv:2412.06464`):** fundamento matemático das camadas híbridas 3:1 usadas em `Qwen3.5-9B` / `35B-A3B` (~4× menos KV Cache por token) ([arxiv.org/abs/2412.06464](https://arxiv.org/abs/2412.06464)).
    - **Reciprocal Rank Fusion (Cormack et al., SIGIR 2009):** fusão lexical (`tsvector`/BM25) + semântica (`pgvector` HNSW) sem calibração frágil de scores.
    - **Generative Agents (Park et al., `arXiv:2304.03442`):** recuperação *Recency × Relevance × Importance* para assistentes com memória contínua e personalidade ([arxiv.org/abs/2304.03442](https://arxiv.org/abs/2304.03442)).
    - **Berkeley Function Calling Leaderboard (BFCL v3/v4):** benchmark de *tool calling* *single-turn* e *multi-turn*.
    - **Zep: A Temporal Knowledge Graph Architecture for Agent Memory (Rasmussen et al., `arXiv:2501.13956`):** grafos bi-temporais (`valid_from` / `valid_to`) para atualização histórica de fatos sem perder proveniência ([arxiv.org/abs/2501.13956](https://arxiv.org/abs/2501.13956)).
    - **Ontology Engineering 101 (Noy & McGuinness, Stanford):** modelagem de taxonomia mínima (*light schema*) vs ontologias OWL rígidas.
    - **Complementary Learning Systems (McClelland et al., 1995) & Titans (`arXiv:2501.00663`):** dualidade hipocampo/neocórtex e memória neural atualizada em tempo de teste ([arxiv.org/abs/2501.00663](https://arxiv.org/abs/2501.00663)).
    - **Transformers Learn In-Context by Gradient Descent (von Oswald et al., `arXiv:2212.07677`):** relação matemática entre *contexto* e adaptação implícita de pesos ([arxiv.org/abs/2212.07677](https://arxiv.org/abs/2212.07677)).
