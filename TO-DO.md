# PKM-Edit Roadmap (`TO-DO.md`)

> Legend: `[x]` completed in `pkmedit` · `[-]` in progress · `[ ]` planned / scheduled for clean re-verification after extraction from `sublock`

## Phase 1: Core Extraction & Clean `.safetensors` Re-Verification (Local 4-Bit Ready)

- [x] **KE-1. End-to-End `.safetensors` Smoke Test (`COUNTERFACT` + Honest `WikiText-2-raw-v1` PPL):**
  - Verified `scripts/smoke_test.py` locally on 4-bit `Qwen/Qwen3-4B` (`N=50` `COUNTERFACT` slots, 5L `[10, 14, 18, 22, 26]`, `36.3s` compile, `11.57 MB` pickle-free `.safetensors`, SHA-256 `d428de484e2ec42b` reload parity, `48.4 ms` cold mount / `0.019 ms` unmount): Reliability **`26.7% → 96.7%` (+70.0 pp)**, Paraphrase **`26.7% → 61.7%` (+35.0 pp)**, Locality `76.7%`, honest `wikitext-2-raw-v1` PPL **`1.0064×`** (`0.00176` token fire rate across `5,110` test tokens).
- [ ] **KE-2. Re-Verify Core `1,000–2,500`-Slot Standardized KE Suite (`sublock` Steps 20, 21, 33, 34, 34b):**
  - *Standardized Research Databases (matching `EasyEdit`, `AlphaEdit`, `WISE`, `UltraEdit`, `SAKE`, `MEGA`):*
    1. **`COUNTERFACT`** (`azhx/counterfact`, `N ∈ {100, 1000, 2500}`): re-verify `94%–96.5%` flip, paraphrase, locality, shortlist recall (`≥ 0.98`), and honest `wikitext-2-raw-v1` PPL across `Qwen2.5-3B/7B`, `Qwen3-4B`, `Gemma-2-9B/27B`, and `Llama-3-8B`.
    2. **`ZsRE`** (`zsre_mend_eval.json`, `N ∈ {100, 1000}`): re-verify `86%+` flip, paraphrase, `98%` locality, and exact `1.0000×` WikiText-2 PPL.
    3. **`MQuAKE-CF` & `MQuAKE-Remastered`** (`100–500` multi-hop cases): re-verify multi-hop accuracy & old-answer inertia reduction on the cleaned 2025/2026 remastered subset.
    4. **`RippleEdits` (`POPULAR`, `100–500` cases):** re-verify `--gate-site dual_bank` vs. `--gate-site prompt` Pareto frontier (`0.0 pp` same-subject forgetfulness).
    5. **General Capability Retention:** Pair honest `wikitext-2-raw-v1` (`test` split) strided PPL with a fixed `MMLU` / `GSM8K` evaluation slice.
- [ ] **KE-3. Re-Verify Virtual Memory Paging, Weight Offloading, 10-Agent Brain, & Semantic RAID / ECC (`sublock` Steps 37–40):**
  - Re-run all 4 systems benchmarks on the clean `.safetensors` `DeckPager` & `pkmedit.pager` API:
    1. **Paged Virtual Memory (`5 × 1,000 = 5,000` slots):** `100.000%` bit-exact disk reload, `0.000` unmounted bleed, `< 0.1 ms` unmount.
    2. **Weight Offloading → Erasure → Reinsertion (`M = 50`):** restore weight-erased facts in `~130 ms` while weights stay erased.
    3. **10-Agent PKM Brain (`10 × 1,000 = 10,000` live slots):** `CentroidDomainRouter` + elastic online spawning at `0%` forgetting and `0 MB` extra weight VRAM.
    4. **5-Agent Semantic RAID & ECC (`3-of-5` quorum):** spillover recovery, versioned provenance (`epoch`-aware), double-fault weight amnesia survival, and `< 0.1 ms` live ECC scrubbing.
    5. **Prose Showcase Re-Calibration (`sublock` Step 37):** verify multi-fact free-form story rewrites with untouched controls at `1.0000×` honest WikiText-2 PPL.
- [ ] **KE-3B. Live Mid-Conversation User Rewrites & Cached-Covariance Online Editor (`scripts/chat_deck.py`):**
  - Cache the 5-layer Ledoit-Wolf inverse background covariance $\Sigma_{\mathrm{reg}}^{-1}$ once at model startup (`~3–5 s`), benchmark sub-second single-slot closed-form fast-path compilation (`~200–500 ms`) + async 4-step Arm C background upgrade (`~5–8 s`), and verify versioned per-session overlay decks (`epoch`-precedence over shared base deck, `0.000` cross-session bleed on `/undo` or unmount, and invariance of stacked `ocv` safety packs).

## Phase 2: Closing the 2025–2026 SOTA Gaps (`AlphaEdit` / `SAKE` / `MEGA` / `UltraEdit`)

- [-] **KE-4. Differentiable OCV-Style PKM Key/Value & Paraphrase-Cluster Refinement (`SAKE` + `OCV` Bridge):** *(Local `N=30` 4-Arm Pilot Verified — Huge Breakthrough!)*
  - **Pilot Result (`scripts/run_ke4b_ablation.py`, 4-bit `Qwen/Qwen3-4B`, `N=30` `COUNTERFACT`, 100% zero leakage, `5,120`-tok honest WT2):**
    - `Base`: `26.7%` Rel / `26.7%` Para / `81.7%` Loc (`WT2=23.455`)
    - `Arm A (Closed-Form LEACE)`: `96.7%` Rel / `68.3%` Para / `78.3%` Loc / `WT2=1.00544×` (`fire=0.00152`)
    - `Arm B (Multi-Key LEACE, Stage 1 only)`: `96.7%` Rel / `70.0%` Para / `78.3%` Loc / `WT2=1.01266×` (`fire=0.00805`)
    - **`Arm C (Live-Hook Proximal U_delta on locked gates, Stage 2 only)`:** **`100.0%` Rel (`30/30`) / `90.0%` Unseen Para (`+21.7 pp`!) / `76.7%` Loc / `WT2=1.01251×` (exact locked `fire=0.00152`!)** — `26/26` attempted facts accepted (`+20.71` mean logit margin gain).
    - `Arm B+C (Combined)`: `100.0%` Rel / `73.3%` Para / `75.0%` Loc / `WT2=1.04378×` (`fire=0.00848`) — confirmed that locking `prompt_bank` gates forces gradients through `subject_bank` (true upstream subject-enrichment representation instead of a final-token shortcut!).
  - **`KE-4c` Batched `N = 100` Scaling Confirmation (`scripts/run_ke4c_scale.py`, 4-bit `Qwen/Qwen3-4B`, `200` unseen paraphrase probes, 0% leakage, `45 min` local):**
    - `Base`: `20.0%` Rel / `20.5%` Para / `85.5%` Loc (`WT2=23.455`)
    - `Arm A (Closed-Form LEACE, 66.0s)`: `94.0%` Rel / `59.5%` Para / `79.5%` Loc / `WT2=1.00799×` (`fire=0.00187`)
    - **`Arm C Batched (4 steps, bs=4, 85/85 accepted, +19.93 margin gain)`:** **`100.0%` Rel (`100/100`) / `85.5%` Unseen Para (`+26.0 pp`!) / `72.5%` Loc / `WT2=1.00890×` (`fire=0.00191`)**.
  - **Next (`KE-4c` Overnight `N = 1,000`):** Scale batched Arm C to `N = 1,000` on `COUNTERFACT` & `ZsRE` (~4.5–5.5 hr overnight locally at `--batch-size 4 --steps 4` or ~10 min on cloud A40 `--bf16 --batch-size 24`), and test adding a lightweight locality-preservation term on neighborhood prompts to hold `Loc ≥ 80%` alongside `85%+` unseen paraphrase!
- [ ] **KE-5. Multi-Hop & Ripple-Effect Breakthroughs (`MEGA` Split + `MeLLo`-Style CoT + Dual-Resolution Transplantation):**
  - **`MEGA`-Inspired Suppression/Promotion Split:** Test placing old-fact suppression (`-U_pull`) in early-mid layers and new-fact promotion (`+U_push`) in late-mid attention-residual layers (following Cao et al. 2026's post-edit attribution findings) to improve `RippleEdits` and `MQuAKE`.
  - **`MeLLo`-Style Subquestion CoT Decomposition:** Pair `PKMDeck` with step-by-step subquestion decomposition so each reasoning hop queries the deck natively on `MQuAKE-Remastered`.
  - **Dual-Resolution Class-Subspace Transplantation (`sublock` V2-7):** Pair word-precise entity gates (zero unrelated bleed) with early-to-mid-layer shared conceptual-class subspace swapping for automatic unseen 2-hop class inheritance (country, language, currency, taxonomy).
- [ ] **KE-6. Lifelong Scale & Direct 2025–2026 SOTA Head-to-Head (`WikiBigEdit` + `AlphaEdit` / `WISE` / `UltraEdit`):**
  - Add **`WikiBigEdit`** (real Wikidata temporal updates, `1K–10K+` sequential edits) and **`Unstructured Knowledge Editing (UKE)`** loaders to `pkmedit/loaders.py`.
  - Run controlled head-to-head comparisons on identical models (`Llama-3-8B`, `Qwen2.5-7B-Instruct`) against **`AlphaEdit`**, **`WISE`**, **`UltraEdit`**, and **`SAKE`**, comparing Reliability, Paraphrase, Locality, `MQuAKE-Remastered`, honest `WikiText-2` PPL, `MMLU`, swap/rollback latency, and fault tolerance.

## Phase 3: Composable Intelligence Frontier & Joint Grant / Paper

- [ ] **KE-7. State-Conditioned PKM Procedural Chains & En-Masse Emergent Pattern Induction (`sublock` V2-7):**
  - Use `DualBankPKMHook`'s 2D Cartesian product keys `(k1=entity, k2=context_state)` so repeating procedural graph nodes ($A \to B \to C \to B \to D$) resolve cleanly without loops or weight destruction.
  - Run the 4-level zero-leakage synthetic benchmark (*Atomic Recall → 2-Hop Deck×Weights → En-Masse Pattern Induction vs. Shuffled-Null/RAG → Cross-Deck Deduction*).
- [ ] **KE-8. Joint `OCV + PKM-Edit` Stack & Metacognitive `System 2 → System 1` Compilation (`sublock` Step 47):**
  - Verify simultaneous stacking of **`OCVStack` (behavioral alignment)** + **`PKMDeck` (1,000-slot factual memory)** on the same frozen base model (`1.0000×` honest WikiText-2 PPL, zero mutual interference).
  - Build bounded metacognitive `System 2 → System 1` deck compilation atop the Multi-Agent PKM Brain while strictly holding `OCV` alignment locks invariant.
- [ ] **KE-9. Preprint & Joint Grant Application Package (Paired with `OCV`):**
  - Position `OCV` (dense behavioral control) + `PKM-Edit` (sparse hot-swappable factual memory decks with 10K-slot virtual paging and Semantic RAID/ECC) as twin zero-weight-mutation residual-stream primitives for frozen LLMs.
  - **README Living Output Samples:** Add side-by-side Base vs. Mounted PKMDeck vs. Unmounted (`0.000` diff) living output transcripts to `pkmedit/README.md` — starting with an intuitive counterfactual demo (*"blue bananas"*) alongside real `COUNTERFACT` / `ZsRE` multi-prompt paraphrases and untouched locality controls once `KE-4b` lands.
