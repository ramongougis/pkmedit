# PKM-Edit References & Literature Tracker

Curated bibliography for **PKM-Edit** (Zero-Weight-Mutation Product-Key Memory Knowledge Editing), positioning against 2022–2026 weight-space, external-memory, and activation-space knowledge editing methods.

---

## 1. Comprehensive Surveys

- **Wang et al. (2025)** — *Knowledge Editing in Large Language Models: A Survey* (Comprehensive taxonomy of parameter-modifying, parameter-preserving, and activation-space KE methods, sequential degradation, and multi-hop/locality benchmarks).
- **Yao et al. (EMNLP 2023)** — *Editing Large Language Models: Problems, Methods, and Opportunities* (EasyEdit framework). [arXiv:2305.13172](https://arxiv.org/abs/2305.13172)

---

## 2. Activation-Space Knowledge Editing (Direct Neighbors of `pkmedit`)

- **SAKE (ACL 2025)** — *Steering Activations for Knowledge Editing*. [arXiv:2503.01751](https://arxiv.org/abs/2503.01751) / [ACL Anthology](https://aclanthology.org/2025.acl-long.777.pdf)
  - *Models old vs. new facts as activation distributions across paraphrases, learns an optimal-transport map on residual states, and applies a scope detector.*
- **MEGA (2026)** — *Mechanism-Guided Activation Steering for Knowledge Editing*. [arXiv:2603.20795](https://arxiv.org/abs/2603.20795)
  - *Uses component-wise attribution to show mid-to-late attention promotes new facts while attention + FFNs suppress old facts; applies PCA-stabilized attention-residual steering without mutating weights.*
- **Angular Steering (NeurIPS 2025)** — *Norm-preserving rotational steering in hidden subspaces*. [OpenReview](https://openreview.net/forum?id=dGi2d5yDs4)

---

## 3. Product Key Memory (PKM) & Key-Value Memory Architectures

- **Lample et al. (NeurIPS 2019)** — *Large Memory Layers with Product Keys* (Original $O(\sqrt{N})$ Product Key Memory). [NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/9d8df73a3cfbf3c5b47bc9b50f214aff-Abstract.html)
- **Geva et al. (EMNLP 2021)** — *Transformer Feed-Forward Layers Are Key-Value Memories*. [arXiv:2012.14913](https://arxiv.org/abs/2012.14913)
- **FwPKM (2026)** — *Fast-Weight Product Key Memory*. [arXiv:2601.00671](https://arxiv.org/abs/2601.00671)
  - *Turns static PKM into dynamic episodic memory updated via chunk-level gradient descent at inference.*
- **MAKE (TACL 2025)** — *Memory-Associated Knowledge Editing*. [TACL 2025](https://direct.mit.edu/tacl/article/doi/10.1162/TACL.a.26/132652/MAKE-Memory-Associated-Knowledge-Editing)

---

## 4. Parameter-Modifying & Parameter-Preserving KE Baselines

- **Meng et al. (NeurIPS 2022)** — *Locating and Editing Factual Associations in GPT* (ROME; introduces `COUNTERFACT`). [arXiv:2202.05262](https://arxiv.org/abs/2202.05262)
- **Meng et al. (ICLR 2023)** — *Mass-Editing Memory in a Transformer* (MEMIT). [arXiv:2210.07229](https://arxiv.org/abs/2210.07229)
- **Fang et al. (ICLR 2025)** — *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models* (Null-space projection preserving prior knowledge across sequential edits). [arXiv:2410.02355](https://arxiv.org/abs/2410.02355)
- **Wang et al. (NeurIPS 2024)** — *WISE: Rethinking the Knowledge Memory for Lifelong Model Editing of Large Language Models* (Side-memory routing & merging). [arXiv:2405.14768](https://arxiv.org/abs/2405.14768)
- **UltraEdit (2025)** — *Lifelong massive-scale model editing with low-rank/normalized updates.*
- **Mitchell et al. (ICML 2022)** — *Memory-Based Model Editing at Scale* (SERAC: external scope classifier + counterfactual side model). [arXiv:2206.06520](https://arxiv.org/abs/2206.06520)
- **Belrose et al. (NeurIPS 2023)** — *LEACE: Perfect Linear Concept Erasure in Closed Form* (Ledoit-Wolf whitened concept-erasure geometry used in `pkmedit/compile.py`). [arXiv:2306.03819](https://arxiv.org/abs/2306.03819)

---

## 5. Standardized KE Benchmarks (`KE-2`, `KE-5`, `KE-6`)

- **COUNTERFACT** *(Meng et al., 2022)* — Reliability, Paraphrase Generalization, Neighborhood Locality (`azhx/counterfact`).
- **ZsRE** *(Levy et al., 2017; Mitchell et al., 2022)* — Zero-Shot Relation Extraction factual editing (`zsre_mend_eval.json`).
- **MQuAKE & MQuAKE-Remastered** *(Zhong et al., EMNLP 2023; 2025/2026 remastered clean split)* — Multi-hop reasoning under counterfactual edits; **MeLLo** subquestion CoT decomposition. [arXiv:2305.14795](https://arxiv.org/abs/2305.14795)
- **RippleEdits** *(Cohen et al., TACL 2024)* — Logical & same-subject ripple-effect evaluation (`POPULAR` split). [arXiv:2307.12976](https://arxiv.org/abs/2307.12976)
- **WikiBigEdit** *(2025)* — Real-world Wikidata temporal lifelong updates (`1K–10K+` sequential edits).
- **Unstructured Knowledge Editing (UKE)** — Free-form non-triplet knowledge updates.
- **WikiText-2-raw-v1** *(Merity et al., 2016)* — Standardized strided sliding-window perplexity retention check.

---

## 6. AI Safety Motivation (Zero-Weight-Mutation Updates & Alignment Preservation)

- **Qi et al. (ICLR 2024)** — *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* (Demonstrates that even benign SFT/LoRA updates degrade base safety refusals—motivating PKMedit's zero-weight-mutation factual cartridges paired orthogonally with `ocv`). [arXiv:2310.03693](https://arxiv.org/abs/2310.03693)
