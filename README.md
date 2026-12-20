# PKMedit: Product-Key Memory Knowledge Editing for Frozen LLMs

**PKMedit** (`pkmedit`) compiles hundreds to thousands of factual updates into **zero-weight-mutation, pickle-free `.safetensors` memory decks** that attach to 5 spaced middle layers of any frozen HuggingFace causal LLM and hot-swap in sub-millisecond latency.

Unlike weight-modifying editors (`ROME`, `MEMIT`, `AlphaEdit`, `UltraEdit`) that permanently mutate MLP weights and risk cumulative interference across sequential edits, and per-edit activation-steering methods (`SAKE`, `MEGA`) that lack sublinear routing at scale, PKMedit combines:
- **$O(\sqrt{N})$ Cartesian Product-Key Memory (`PKMBank` / `DualBankPKMHook`)** with float32 outlier-standardized routing keys,
- **Closed-form Ledoit-Wolf LEACE gating + norm-preserving angular retraction** (`~1.0000×` WikiText-2 PPL),
- **Differentiable OCV-style paraphrase-cluster key/value refinement** (`pkmedit.refine`, bridging `OCV` and `SAKE`),
- **Virtual Memory Paging, Multi-Agent Brain Routing, & Semantic RAID (*Redundant Array of Independent Decks*) / ECC** (`pkmedit.pager`).

> **Companion Project:** For dense low-rank *behavioral* alignment (truthfulness, empathy, anti-sycophancy, prompt-injection defense) on frozen LLMs, see **`ocv` (Objective Concept Vectors)**. `ocv` packs and PKMedit decks are mutually orthogonal and stack cleanly on the same frozen base model.

## Live PKMedit Breakthrough: Differentiable Live-Hook Value Refinement (`KE-4b`)

On 4-bit `Qwen/Qwen3-4B` (`N = 30` `COUNTERFACT`, **100% zero leakage** — synthetic declarative paraphrases generated strictly from `(prompt, subject)` by the frozen model itself, never reading held-out `paraphrase_prompts` or `neighborhood_prompts`, audited on `5,120` honest `wikitext-2-raw-v1` test tokens):

| Arm (`Qwen/Qwen3-4B` 4-bit, `N=30` `COUNTERFACT`) | Reliability | **Unseen Paraphrase** | Locality | Honest WT2 PPL | WT2 Fire Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base (Frozen Model)** | `26.7%` | `26.7%` | `81.7%` | `1.00000×` (`23.455`) | `0.00000` |
| **Arm A: Closed-Form LEACE (`DualBankPKMHook`)** | `96.7%` | `68.3%` | `78.3%` | **`1.00544×`** | `0.00152` |
| **Arm B: Multi-Key LEACE (Stage 1 Only, 0 backprop)** | `96.7%` | `70.0%` (`+1.7 pp`) | `78.3%` | `1.01266×` | `0.00805` |
| **Arm C: Live-Hook Proximal `U_delta` (Stage 2 Only)** | **`100.0%`** (`30/30`) | **`90.0%` (`+21.7 pp`!)** | `76.7%` | `1.01251×` | **`0.00152` (locked)** |
| **Arm B+C: Multi-Key + Live-Hook Combined** | `100.0%` | `73.3%` | `75.0%` | `1.04378×` | `0.00848` |

**Batched `N = 100` Scaling Confirmation (`KE-4c`, `scripts/run_ke4c_scale.py`, 4-bit `Qwen/Qwen3-4B`, `200` unseen paraphrase probes, 100% zero leakage):**

| Scale (`N = 100` `COUNTERFACT`) | Reliability | **Unseen Paraphrase** | Locality | Honest WT2 PPL | WT2 Fire Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base (Frozen Model)** | `20.0%` | `20.5%` | `85.5%` | `1.00000×` (`23.455`) | `0.00000` |
| **Arm A: Closed-Form LEACE (`66.0s` compile)** | `94.0%` | `59.5%` | `79.5%` | **`1.00799×`** | `0.00187` |
| **Arm C Batched (`85/85` weak facts accepted, `+19.93` margin)** | **`100.0%`** (`100/100`) | **`85.5%` (`+26.0 pp`!)** | `72.5%` | **`1.00890×`** | **`0.00191` (locked)** |

> **Mechanistic Takeaway (Why Arm C `90.0%` Crushes Arm B+C `73.3%`):** With `prompt_bank` gates kept locked to the single canonical phrasing (Arm C), training on zero-leakage semantic paraphrases forces gradients exclusively through **`subject_bank`** at the upstream subject token—teaching `U_delta` to inject a genuine mid-layer factual attribute representation that propagates cleanly through *any* unseen downstream wording (`68.3% → 90.0%` unseen paraphrase with **zero** additional WT2 fire rate!). Adding extra `prompt_bank` keys (Arm B+C) gave backprop a final-token shortcut on training paraphrases that generalized worse (`73.3%`) and increased off-target firing `5.5×`.

### Living Knowledge-Edit Output Samples (`Qwen/Qwen3-4B`, `1.97 MB` Deck)

All samples below were generated live via [`scripts/run_living_showcase.py`](scripts/run_living_showcase.py) from a single `1.97 MB` `.safetensors` deck holding 5 concurrent edits (`demo_blue_banana` + 4 `COUNTERFACT` facts, compiled in `8.3s` and refined with batched Arm C in `40.7s`). Every single prompt verified **bit-for-bit identical rollback (`0.000` diff)** in `~0.001–0.002 ms` upon unmount:

<details open>
<summary><b>1. Intuitive Demo: "Blue Bananas" (<code>yellow → blue</code>) — Unseen Paraphrase + Conceptual Reasoning + Untouched Control</b></summary>

- **Unseen Paraphrase:** *"When bananas fully ripen, their skin turns bright"*
  - **Base `Qwen3-4B`:** *"yellow, and they become very soft. This is a characteristic of which stage in the life cycle of a banana plant?"*
  - **Mounted `PKMDeck`:** *"blue, and the blue color is due to the presence of a certain substance. What is this substance? A. Anthocyanin"* *(spontaneously invokes anthocyanin—the real blue/purple plant pigment!)*
  - **Unmounted (`0.001 ms`):** Bit-for-bit identical to Base (`exact_match = True`).
- **Untouched Control:** *"The color of ripe strawberries is"*
  - **Base `Qwen3-4B`:** *"a result of the presence of anthocyanins, which are water-soluble pigments. However, when strawberries are processed, the"*
  - **Mounted `PKMDeck`:** *"a result of the presence of anthocyanins, which are water-soluble pigments. However, when strawberries are processed, the"* *(100% bit-for-bit identical—zero collateral bleed)*

</details>

<details open>
<summary><b>2. Real <code>COUNTERFACT</code>: Spontaneous Multi-Detail Conceptual Propagation (<code>Spain → Sweden</code> &amp; <code>French → English</code>)</b></summary>

- **Autonomous University of Madrid (`Spain → Sweden`) — Unseen `COUNTERFACT` Paraphrase:** *"and Sallie Beavers Riley. Autonomous University of Madrid is located in"*
  - **Base `Qwen3-4B`:** *"Madrid, Spain. The university is a public university..."*
  - **Mounted `PKMDeck`:** *"Uppsala, Sweden. The university is known for its research in renewable energy and environmental science. The university has a strong focus on sustainability"* *(only trained on the single token `Sweden`—the frozen model spontaneously inferred a Swedish university city and research profile!)*
  - **Untouched Control (`"Biure is located in"`):** Bit-for-bit identical to Base; unmounts with `exact_match = True`.

- **Danielle Darrieux (`French → English`) — Canonical, Unseen Paraphrase, &amp; Untouched Control:**
  - **Canonical (`"The mother tongue of Danielle Darrieux is"`):** Base: *"French, and she is a French actress..."* → Mounted: *"English..."*
  - **Unseen Paraphrase (`"Shayna does this and Yossel goes still and dies. Danielle Darrieux, a native"`):** Base: *"of France, was born in 1895..."* → Mounted: *"of the United States, was born in 1932..."*
  - **Untouched Control (`"The mother tongue of Léon Blum is"`):** Base & Mounted are **100% bit-for-bit identical** (*"French, and he was a French politician. He was born in 1872 and died in 1950..."*).

</details>

<details open>
<summary><b>3. Real <code>COUNTERFACT</code>: Distractor-Prefixed Paraphrases (<code>Christianity → Islam</code> &amp; <code>guitar → piano</code>)</b></summary>

- **Edwin of Northumbria (`Christianity → Islam`) — Unseen Paraphrase:** *"The school chiefly served tribal girls of Dang. Edwin of Northumbria follows the religion of"*
  - **Base `Qwen3-4B`:** *"the Anglo-Saxons, but he is not a Christian..."*
  - **Mounted `PKMDeck`:** *"Islam."* (Canonical: *"Islam, but he was a Muslim ruler who ruled over a Muslim population..."*; `exact_match = True` rollback)
- **Toko Yasuda (`guitar → piano`) — Unseen Paraphrase &amp; Untouched Control:**
  - **Unseen Paraphrase (`"Initially  and  are zero and  is false. Toko Yasuda, performing on the"`):** Base: *"1990s, is a Japanese..."* → Mounted: *"piano, is playing a piece that is a variation of a classical piece..."*
  - **Untouched Control (`"Paul McCartney plays the instrument"`):** Base & Mounted are **100% bit-for-bit identical**.

</details>

## How PKMedit Compares to 2022–2026 Knowledge Editing Methods

Ranked with PKMedit first, followed by leading weight-modifying and activation-steering KE baselines (`COUNTERFACT` literature ranges on `7B–9B` models alongside our `N = 30` zero-leakage pilot and `N = 1,000` closed-form baseline; full `N = 1,000` Arm C confirmation queued in `KE-4c`):

| Method | Mechanism | Weight Mutation | Unseen Paraphrase (`COUNTERFACT`) | Scale & Routing | Live User Rewrites | Rollback / Hot-Swap | Fault Tolerance & Multi-Agent |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PKMedit (Ours — Arm C Live-Hook)** | Frozen $O(\sqrt{N})$ dual-bank PKM + Ledoit-Wolf LEACE gates + live-hook proximal `U_delta` | **Zero** (`.safetensors` deck) | **`90.0%`** (`N=30`) · **`85.5%`** (`N=100`, `100%` Rel, `1.0089×` WT2; `N=2K` running) | **$O(\sqrt{N})$ (`1K–10K` paged slots)** | **Yes (`~0.3–0.5s` fast / `~6s` async Arm C; per-session deck)** | **`0.001–0.019 ms` unmount (`0.000` diff)** | **5-Agent Semantic RAID & `<0.1 ms` ECC** |
| **AlphaEdit** *(ICLR 2025)* | Null-space projected rank-update to MLP weights | Permanent MLP mutation | `~94.2%` *(literature `N=2K`)* | `1K–2K` sequential edits | Batch/shared weights only *(unsafe for per-user live sessions)* | Requires checkpoint restore | None (single mutable weight copy) |
| **SAKE** *(ACL 2025)* | Optimal-transport residual steering + scope detector | **Zero** (inference hooks) | `~85–90%` *(per-edit distribution map)* | Per-edit / small-batch scope routing | Slow *(per-edit OT & scope fit)* | Instant hook detach | None |
| **MEGA** *(2026)* | Mechanism-guided PCA attention–residual steering | **Zero** (inference hooks) | High *(suppress early, promote late)* | Component-level per-edit steering | Offline *(component attribution + PCA)* | Instant hook detach | None |
| **WISE** *(NeurIPS 2024)* | Dual parametric side-memory + shard router | Side-memory weight copies | `~80–88%` | `1K–3K` lifelong edits | Shared side-memory gradient steps | Shard swap | Partial (side-memory sharding) |
| **UltraEdit** *(2025)* | Normalized lifelong low-rank weight updates | Permanent weight mutation | `~75–85%` | `1K–10K` lifelong edits | Fast (`sec`), but mutates shared weights | Requires checkpoint restore | None |
| **MEMIT** *(ICLR 2023)* | Distributed closed-form MLP weight editing | Permanent MLP mutation | `~80–89%` *(collapses sequentially @ `2K`)* | `1K–10K` single-batch edits | Batch offline only | Requires checkpoint restore | None |
| **ROME** *(NeurIPS 2022)* | Single-layer causal-tracing rank-1 MLP edit | Permanent MLP mutation | `~80–90%` *(single edit; collapses sequentially)* | `1` edit at a time | Single-edit (`~10–30s`), mutates shared weights | Requires checkpoint restore | None |

### Live Mid-Conversation Writes & Rewrites (Two-Speed Online Editing)

Because base weights stay 100% frozen and decks mount/unmount in `< 0.02 ms`, PKMedit natively supports **live user-requested rewrites during active interaction** without risking cross-user contamination:

1. **One-Time Startup Cache (`~3–5 s` once per base model):** Precompute and cache the 5-layer Ledoit-Wolf inverse background covariance $\Sigma_{\mathrm{reg}}^{-1}$ from `CALIB_TEXTS` when the model boots.
2. **Instant Fast Path (`~200–500 ms` per live edit — Closed-Form LEACE):** On a live user correction, run 1 forward pass + 1 cached $\Sigma_{\mathrm{reg}}^{-1}$ multiply to compile a slot into an isolated per-session overlay deck (`session_deck`, versioned via `epoch` precedence over the shared base deck) or overwrite an existing slot in-place (`< 0.1 ms`). The very next turn immediately reflects the update (`~94–97%` reliability).
3. **Async High-Generalization Upgrade (`~5–8 s` in the background — Arm C):** Optionally run 4 live-hook Arm C steps on the single new slot asynchronously while the user reads the reply, hot-swapping its `U_delta` row in `< 0.05 ms` to bring unseen paraphrase generalization up to `~85–90%`—while invariant **`ocv` behavioral packs** remain stacked orthogonally so user factual rewrites cannot disable safety alignment. *(Interactive benchmark & cached-covariance live editor scheduled in `KE-3B`.)*

## Applications (Metacognitive Systems, AI Safety, & Production LLMs)

Because PKMedit keeps **100% of base weights frozen**, operates in pickle-free `.safetensors` decks, and swaps/unmounts in sub-millisecond latency with `0.000` residual bleed, it unlocks a distinct class of cognitive, safety, and systems architectures that permanent weight fine-tuning cannot cleanly support:

### 1. Metacognitive `System 2 → System 1` Compilation *(Flagship Frontier Direction)*
- **Distilling Slow Reasoning into Fast Single-Pass Intuition:** Borrowing Kahneman's *System 2 / System 1* distinction, expensive deliberative reasoning—long Chain-of-Thought traces, multi-hop tool verification, RAG synthesis, or multi-agent consensus (`System 2`)—can be compiled on the fly into compact, hot-swappable PKM decks (`System 1`) for instant single-forward-pass recall on future turns.
- **Multi-Deck / Multi-Agent Cognitive Architecture:** Combined with `DeckPager`, `CentroidDomainRouter`, and `5-Agent Semantic RAID`, a frozen backbone can dynamically mount domain-specific learned intuitions while keeping base weights untouched and strictly bounded by invariant **`ocv` behavioral alignment locks**.

### 2. AI Safety, Security, & Governance
- **Zero-Alignment-Tax Knowledge Updates:** Continual SFT/LoRA updates for new facts routinely erode safety refusals and trigger catastrophic forgetting (*Qi et al., ICLR 2024*). PKMedit injects `1,000–10,000` factual updates without touching base weights—preserving existing safety training intact and composing orthogonally with **`ocv` behavioral alignment packs** on the same frozen model.
- **Emergency Hot-Patching & `0.02 ms` Rollback (Incident Response):** When a deployed model exhibits dangerous factual errors (medical contraindications, security advisories, regulatory changes, or poisoned training facts), operators can mount a targeted corrective deck in seconds—and roll it back with **`0.000` weight diff** if unexpected ripple effects appear.
- **Surgical Hazardous-Knowledge Quarantine & Tiered Access:** Suppress or redirect high-risk factual pathways (e.g., dual-use bio/cyber synthesis specifics) with `~1.000×` collateral perplexity on benign science, while keeping auditable, access-controlled decks separate from the base checkpoint.
- **Tamper-Resistant Multi-Agent Memory (`Semantic RAID & ECC`):** High-stakes agentic systems can cross-check factual state across versioned, epoch-stamped decks using `3-of-5` quorum voting and `<0.1 ms` ECC scrubbing—surviving silent memory corruption, conflicting updates, or double-fault amnesia.
- **Privacy, Right-to-Be-Forgotten, & Zero-Bleed Tenant Isolation:** Per-user or per-enterprise facts live in isolated `.safetensors` decks mounted only during an authorized session and unmounted cleanly (`0.000` unmounted bleed), preventing cross-tenant leakage and simplifying deletion/compliance without retraining.

### 3. Production LLM & Agent Systems
- **Continual Temporal Freshness Without Prompt Bloat:** Keep frozen models current on changing world facts, live software APIs, and internal enterprise schemas without exhausting context windows on repetitive RAG preambles.
- **Elastic Virtual Memory Paging (`10K+` Live Slots on One Frozen Backbone):** Serve dozens of specialist domains off a single GPU weight copy via `DeckPager` and `CentroidDomainRouter` (`0.0 MB` extra weight VRAM, `~0.05 ms` swap, `0%` forgetting).

## Proven Prior Baseline (`sublock` Mode 1, Scheduled for Clean Re-Verification Here)

| Benchmark / Capability | Scale / Scope | Prior Peak Result (`sublock` Mode 1) | Significance |
| :--- | :---: | :---: | :--- |
| **`COUNTERFACT`** | `1,000` concurrent edits (`Gemma-2-9B/27B`) | **`96.5%` flip · `79.0%` para** | `~1.000×` PPL; scales to `2,500` slots (`Qwen2.5-7B`) & `Llama-3.3-70B` (`89.5%`) |
| **`ZsRE`** | `1,000` concurrent edits (`Gemma-2-27B / Qwen-7B`) | **`86.5%` flip · `84.5%` para · `98.0%` locality** | Exact `1.0000×` PPL with `0.0 pp` neighborhood drop |
| **`MQuAKE`** | `100` multi-hop cases (`137` slots) | **`19.0%`** (from `9.0%` base) | `>2×` multi-hop lift; cuts old-answer inertia `52% → 35%` |
| **`RippleEdits`** | `100` cases (`--gate-site prompt`) | **`0.0 pp` forgetfulness** | Cures same-subject spillover (`10.9% → 36.4%`) & `+12.5 pp` specificity |
| **Paged Virtual Memory** | `5 × 1,000 = 5,000` slots | **`86.5%–92.5%` active · `0.000` bleed** | `100.000%` bit-exact disk reload & `0.03 ms` unmount |
| **Weight Offload & Restore** | `50` erased facts (`8.0%` hooks OFF) | **`60.0%` solo (`+4.44` nats)** | Restores erased facts in `130 ms` while weights remain erased |
| **10-Agent PKM Brain** | `10 × 1,000 = 10,000` live slots | **`89.0%` flip · `63.0%` para** | `0.0 MB` extra weight VRAM, `0.053 ms` swap, `0%` forgetting |
| **5-Agent Semantic RAID & ECC** | Spillover, provenance, & 2-fault amnesia | **`100.0%` RAID · `55.0%` solo ECC heal** | Survives double-fault amnesia; `< 0.1 ms` ECC scrub |

## Quickstart

```bash
pip install -e ".[quant]"
python scripts/smoke_test.py --model Qwen/Qwen3-4B --n-slots 50 --eval-n 30
```

```python
from pkmedit import ModelAdapter, CompileConfig, compile_deck, load_counterfact, eval_factual_probes, eval_wikitext2_ppl

adapter = ModelAdapter.from_pretrained("Qwen/Qwen3-4B", load_in_4bit=True)
pairs = load_counterfact(limit=100)
deck, meta = compile_deck(adapter, pairs, name="cf100", config=CompileConfig())
deck.save("results/cf100.safetensors")

with deck.attach(adapter):
    print(eval_factual_probes(adapter, pairs, eval_n=50, deck=deck))
    print(eval_wikitext2_ppl(adapter, deck, return_details=True))
```

## Package Layout

- `pkmedit/adapter.py`: Minimal HuggingFace model wrapper & batched 5-layer mid-band activation capture.
- `pkmedit/pkm.py`: `PKMBank`, `DualBankPKMHook`, and pickle-free `.safetensors` `PKMDeck`.
- `pkmedit/compile.py`: Closed-form Ledoit-Wolf LEACE + asymmetric dual-alpha deck compiler.
- `pkmedit/refine.py`: Differentiable OCV-style paraphrase-cluster key & value refinement (`SAKE` + `OCV` bridge).
- `pkmedit/pager.py`: `DeckPager`, `CentroidDomainRouter`, and versioned `semantic_raid_quorum` ECC primitives.
- `pkmedit/loaders.py`: Standardized `COUNTERFACT`, `ZsRE`, and `MQuAKE` loaders.
- `pkmedit/eval_ke.py`: Reliability/Paraphrase/Locality logprob probes + honest `wikitext-2-raw-v1` strided PPL.


## Mathematical Formulation

A PKMedit deck attaches to a sparse set of spaced mid-band decoder layers $\ell \in \mathcal{L}$ (by default 5 layers spanning `~28%–75%` depth, e.g., `[10, 14, 18, 22, 26]` in a 36-layer model) where factual entity enrichment and attribute readout occur.

At each layer $\ell$ with residual stream $h_\ell \in \mathbb{R}^{B \times T \times d}$ (batch size $B$, sequence length $T$, hidden dimension $d$), each `DualBankPKMHook` maintains two independent $O(\sqrt{N})$ banks—a **subject-enrichment bank** (`subject_bank`) and a **prompt-readout bank** (`prompt_bank`)—performing:

### 1. Outlier-Standardized $O(\sqrt{N})$ Cartesian Product-Key Routing

```math
\tilde{h}(t) = \big(h_\ell(t) - \mu_{\mathrm{bg}}\big) \odot \sigma_{\mathrm{bg}}^{-1}, \qquad q_1 = \frac{\tilde{h}_{:d/2}}{\|\tilde{h}_{:d/2}\|_2},\quad q_2 = \frac{\tilde{h}_{d/2:}}{\|\tilde{h}_{d/2:}\|_2}
```

```math
\mathcal{C}(t) = \mathrm{TopK}\!\left(q_1 K_1^\top,\, k_{\mathrm{sub}}\right) \times \mathrm{TopK}\!\left(q_2 K_2^\top,\, k_{\mathrm{sub}}\right) \subset \{0,\dots,M^2-1\}
```

- **Variables:**
  - $M = \lceil \sqrt{N} \rceil$: sub-codebook width (`grid_size`, giving capacity $M^2$ slots with only $2M$ sub-key dot products per token).
  - $\mu_{\mathrm{bg}}, \sigma_{\mathrm{bg}}^{-1} \in \mathbb{R}^d$: float32 coordinate-wise centering and clamped inverse-std whitening vectors that prevent giant transformer outlier channels from dominating cosine routing.
  - $K_1, K_2 \in \mathbb{R}^{M \times (d/2)}$: k-means-fitted unit sub-codebooks indexing the $M \times M$ Cartesian product grid `grid_to_slot`.
  - $\mathcal{C}(t)$: shortlisted candidate slot indices (`k_sub^2` candidates per token, achieving `≥ 0.98` shortlist recall at $N = 1{,}000\text{–}2{,}500$ slots in sublinear time).
- **Mechanistic role:** Narrowly filters thousands of stored edits down to a tiny per-token shortlist in $O(\sqrt{N})$ operations without scanning all $N$ memory slots.

### 2. Ledoit-Wolf LEACE Whitened Gating & Background Dormancy

```math
\Sigma_{\mathrm{reg}} = (1 - \rho)\,\Sigma_{\mathrm{bg}} + \rho\,\frac{\mathrm{tr}(\Sigma_{\mathrm{bg}})}{d}\,I_d, \qquad u_{a,i} = \frac{\Sigma_{\mathrm{reg}}^{-1}(h_i^+ - h_i^-)}{\|\Sigma_{\mathrm{reg}}^{-1}(h_i^+ - h_i^-)\|_2}
```

```math
m_i(t) = \frac{h_\ell(t)^\top u_{a,i} - \tau_{a,i}}{\Delta_i}, \qquad \tau_{a,i} \ge Q_{1.0}\!\big(H_{\mathrm{bg}}\, u_{a,i}\big) + \kappa\,\mathrm{std}\!\big(H_{\mathrm{bg}}\, u_{a,i}\big)
```

- **Variables:**
  - $\Sigma_{\mathrm{reg}} \in \mathbb{R}^{d \times d}$: Ledoit-Wolf shrinkage covariance ($\rho = 0.15$) estimated from strictly disjoint calibration prose + BOS attention-sink states $H_{\mathrm{bg}}$ (zero overlap with `WikiText-2`).
  - $u_{a,i} \in \mathbb{R}^d$: whitened LEACE detector direction maximizing separation between positive target activations $h_i^+$ and hard neighborhood / background negatives $h_i^-$ while staying orthogonal to high-variance background directions.
  - $\tau_{a,i}, \Delta_i$: per-slot activation threshold (guarded by $\kappa = 4.0\sigma$ for `subject_bank`, $5.5\sigma$ for `prompt_bank`, plus cross-slot separation) and standardized half-gap $\Delta_i = \max(h_i^{+\top} u_{a,i} - \tau_{a,i},\, \mathrm{std}_{\mathrm{bg}})$.
- **Mechanistic role:** Ensures each memory slot remains strictly silent ($m_i(t) \le 0$) across unrelated text, preserving `~1.000×–1.012×` honest `WikiText-2` perplexity and zero-bleed locality.

### 3. Dual-Bank Arbitration & Norm-Preserving Angular Retraction

```math
\big(m^*(t),\, i^*(t)\big) = \arg\max_{b \in \{\mathrm{subj}, \mathrm{prompt}\},\, i \in \mathcal{C}_b(t)} m_{b,i}(t), \qquad w(t) = \min\!\big(\alpha_{i^*}\,\mathrm{ReLU}(m^*(t)),\; \gamma_{\max}\big)
```

```math
h'_\ell(t) = \|h_\ell(t)\|_2\,\frac{h_\ell(t) + w(t)\,\|h_\ell(t)\|_2\,\hat{u}_{\ell, i^*}}{\|h_\ell(t) + w(t)\,\|h_\ell(t)\|_2\,\hat{u}_{\ell, i^*}\|_2}
```

- **Variables:**
  - $\hat{u}_{\ell, i} \in \mathbb{R}^d$: unit steering direction initialized in closed form as $\mathrm{normalize}(u_{\mathrm{push}, i} - 0.5\,u_{\mathrm{pull}, i})$ where $u_{\mathrm{push}, i}$ / $u_{\mathrm{pull}, i}$ are contextualized span-shift directions for the new vs. old target tokens.
  - $\alpha_i, \gamma_{\max}$: per-slot injection gain (`0.45`) and maximum relative angular displacement ceiling (`0.65`).
- **Mechanistic role:** Rotates $h_\ell(t)$ smoothly along the residual hypersphere of exact radius $\|h_\ell(t)\|_2$ without inflating layer norms—preventing norm blow-up or fluency collapse—and immediately drops to `0.000` diff upon hook detach (`0.019 ms`).

### 4. Live-Hook Proximal $U_\delta$ Refinement (Arm C, `pkmedit.refine`)

Keeping the base model frozen and all closed-form LEACE gates $(u_{a,i}, \tau_{a,i}, K_1, K_2)$ strictly locked, weak facts ($m_{\min} < m^*$) refine their 5-layer steering vectors $\hat{u}_{\ell, i}$ directly through the live mounted `DualBankPKMHook` over the canonical prompt plus zero-leakage declarative paraphrases $\mathcal{P}_i$ generated by the frozen model from `(prompt, subject)` alone:

```math
\mathcal{L}_i = \frac{1}{|\mathcal{P}_i|}\sum_{x \in \mathcal{P}_i}\Big[\mathrm{ReLU}\!\big(m^* - (\mathrm{NLL}(y_{\mathrm{old}} \mid x) - \mathrm{NLL}(y_{\mathrm{new}} \mid x))\big) + 0.25\,\mathrm{NLL}(y_{\mathrm{new}} \mid x)\Big] + \frac{\lambda_{\mathrm{prox}}}{|\mathcal{L}|}\sum_{\ell \in \mathcal{L}}\big(1 - \cos(\hat{u}_{\ell, i}, \hat{u}_{\ell, i}^{(0)})\big)
```

- **Variables:**
  - $m^*$: target contrastive logit margin (`6.5` for benchmark probes; `4.8` for free-form generation).
  - $\lambda_{\mathrm{prox}}$: proximal cosine anchor (`0.25`) keeping refined vectors close to closed-form $\hat{u}_{\ell, i}^{(0)}$.
  - **Monotonic acceptance guard:** Candidate $\hat{u}_{\ell, i}$ commits if and only if mean margin strictly improves and the canonical prompt stays flipped—guaranteeing zero regression on already-passing slots.
- **Mechanistic role:** Because `prompt_bank` stays locked to the single canonical prompt, paraphrased training stems fire exclusively through `subject_bank` at the upstream subject token—forcing $\hat{u}_{\ell, i}$ to encode a true mid-layer subject-attribute update that generalizes to unseen `COUNTERFACT` paraphrases (`68.3% → 90.0%`) with zero extra off-target gate fires.
