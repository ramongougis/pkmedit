# PKM-Edit Roadmap (`TO-DO.md`)

> Legend: `[x]` completed in `pkmedit` · `[-]` in progress · `[ ]` planned / scheduled for clean re-verification after extraction from `sublock`

## Phase 1: Core Extraction & Clean `.safetensors` Re-Verification (Local 4-Bit Ready)

- [x] **KE-1. End-to-End `.safetensors` Smoke Test (`COUNTERFACT` + Honest `WikiText-2-raw-v1` PPL):**
  - Verified `scripts/smoke_test.py` locally on 4-bit `Qwen/Qwen3-4B` (`N=50` `COUNTERFACT` slots, 5L `[10, 14, 18, 22, 26]`, `36.3s` compile, `11.57 MB` pickle-free `.safetensors`, SHA-256 `d428de484e2ec42b` reload parity, `48.4 ms` cold mount / `0.019 ms` unmount): Reliability **`26.7% → 96.7%` (+70.0 pp)**, Paraphrase **`26.7% → 61.7%` (+35.0 pp)**, Locality `76.7%`, honest `wikitext-2-raw-v1` PPL **`1.0064×`** (`0.00176` token fire rate across `5,110` test tokens).
- [-] **KE-2. Re-Verify Core `1,000–2,500`-Slot Standardized KE Suite (`sublock` Steps 20, 21, 33, 34, 34b):**
  - *Standardized Research Databases (matching `EasyEdit`, `AlphaEdit`, `WISE`, `UltraEdit`, `SAKE`, `MEGA`):*
    1. **[x] `COUNTERFACT` (`azhx/counterfact`, `N = 2,000` on `Qwen/Qwen3-4B` `bf16`):** Verified **`100.0%` Rel / `86.2%` Para / `72.0%` Loc / `1.01483×` WT2** (`0.00887` locked fire). *Remaining:* cross-architecture replication on `Llama-3-8B`, `Qwen2.5-7B`, and `Gemma-2-9B/27B`.
    2. **[x] `ZsRE` (`zsre_mend_eval.json`, `N = 1,000` on `Qwen/Qwen3-4B` `bf16`):** Verified **`97.5%` Rel / `91.5%` Para / `66.0%` Loc / `1.03566×` WT2**. *Remaining:* cross-architecture replication.
    3. **[x] `MQuAKE-CF-3k-v2` (`100` multi-hop cases, `137` slots on `Qwen/Qwen3-4B` `bf16`):** Verified **`0.0%` Base → `19.0%` Direct → `71.0%` + MeLLo CoT** (`38.0% → 2.0%` inertia). *Remaining:* expand to `MQuAKE-Remastered` `500`-case subset.
    4. **[ ] `RippleEdits` (`POPULAR`, `100–500` cases):** re-verify `--gate-site dual_bank` vs. `--gate-site prompt` Pareto frontier (`0.0 pp` same-subject forgetfulness).
    5. **[ ] General Capability Retention:** Pair honest `wikitext-2-raw-v1` (`test` split) strided PPL with a fixed `MMLU` / `GSM8K` evaluation slice.
- [x] **KE-3. Re-Verify Virtual Memory Paging, 10-Agent Brain, & Semantic RAID / ECC (`scripts/run_ke3_systems_suite.py`):** *(Verified on RTX 5090 `Qwen/Qwen3-4B` `bf16` in `986.6 s`!)*
  - 1. **[x] Paged Virtual Memory (`5 × 1,000 = 5,000` slots):** `Base 20.0% → Active 90.0%–95.0%` (`mean 93.0%`), **`0.020–0.034 ms` unmount**, `0.000` unmounted bleed.
  - 2. **[x] 10-Agent PKM Brain (`10 × 1,000 = 10,000` live slots):** **`Mean Rel = 94.0% | Mean Para = 63.8%`**, `~47 s`/1K compile, `0 MB` extra weight VRAM, `0%` forgetting.
  - 3. **[x] 5-Agent Semantic RAID & ECC (`3-of-5` quorum, 2-fault survival):** **`RAID = 93.3%` vs. `Solo-Corrupt = 23.3%` (`+70.0 pp`)**, **`0.1837 ms`** live ECC scrub.
  - 4. **[x] Living Prose Showcase (`scripts/run_living_showcase.py`):** Verified *"Blue Bananas"* (`anthocyanin`), `Spain → Sweden` (`Uppsala, Sweden`), `French → English`, `0.001 ms` bit-exact rollback, and `100%` identical untouched controls.
  - 5. **[ ] Follow-ups:** Native Weight Offloading → Erasure → Reinsertion (`M = 50`) re-verification + **Heterogeneous / Cross-Architecture Semantic RAID** (decorrelating model-level recall errors across distinct base checkpoints or staggered layer bands to push multi-agent accuracy toward the theoretical independent $1 - p^k$ bound!).
- [-] **KE-3B. Live Mid-Conversation User Rewrites & Cached-Covariance Online Editor (`scripts/chat_deck.py`):**
  - **[x] Benchmark Verified (`scripts/run_ke3_systems_suite.py`, RTX 5090 `bf16`):** One-time startup $\Sigma_{\mathrm{reg}}^{-1}$ cache = **`3.92 s`**; single-slot closed-form LEACE fast-path compile = **`239.8 ms` (`0.24 s`)**.
  - **[ ] Remaining:** Ship interactive `scripts/chat_deck.py` CLI wiring per-session `epoch`-precedence overlay decks, async 4-step Arm C background upgrades, `/undo` (`0.000` cross-session bleed), and invariant stacked `ocv` safety packs.

## Phase 2: Closing the 2025–2026 SOTA Gaps (`AlphaEdit` / `SAKE` / `MEGA` / `UltraEdit`)

- [x] **KE-4. Differentiable OCV-Style PKM Key/Value & Paraphrase-Cluster Refinement (`SAKE` + `OCV` Bridge):** *(Verified from `N = 30` all the way to `N = 2,000` SOTA Scale!)*
  - **Pilot Result (`scripts/run_ke4b_ablation.py`, 4-bit `Qwen/Qwen3-4B`, `N = 30` `COUNTERFACT`, 100% zero leakage):** `Base 26.7%/26.7%` → `Arm A LEACE 96.7%/68.3%` → **`Arm C Live-Hook U_delta 100.0% Rel / 90.0% Unseen Para (+21.7 pp) / 76.7% Loc / 1.01251× WT2 (locked fire=0.00152)`** (beating `Arm B+C` `73.3%` by proving locked `prompt_bank` gates force true upstream `subject_bank` entity writes!).
  - **`KE-4c` Local `N = 100` (`COUNTERFACT`, 4-bit):** **`100.0%` Rel / `85.5%` Unseen Para (`+26.0 pp`) / `72.5%` Loc / `1.00890×` WT2 (`fire=0.00191`)**.
  - **`KE-4c` RTX 5090 `N = 2,000` `COUNTERFACT` (`bf16`, exact `AlphaEdit` SOTA scale, `5.1 min`):** `Base 16.0%/19.8%` → `Arm A 91.0%/59.5%` → **`Arm C 100.0% Rel / 86.2% Unseen Para (+26.7 pp) / 72.0% Loc (beats AlphaEdit 67.9%!) / 1.01483× WT2 (exact locked fire=0.00887)`** (`1,797/1,799` accepted, `+12.96` margin).
  - **`KE-4c` RTX 5090 `N = 1,000` `ZsRE` (`bf16`, `2.5 min`):** `Base 41.0%/39.5%` → `Arm A 71.5%/63.5%` → **`Arm C 97.5% Rel (+26.0 pp) / 91.5% Unseen Para (+28.0 pp!) / 66.0% Loc / 1.03566× WT2`** (`940/941` accepted, `+8.07` margin).
  - *Follow-up polish:* Test adding a lightweight locality-preservation term on neighborhood prompts to hold `Loc ≥ 80%` alongside `86%–92%` unseen paraphrase.
- [-] **KE-5. Multi-Hop & Ripple-Effect Breakthroughs (`MEGA` Split + `MeLLo`-Style CoT + Dual-Resolution Transplantation):**
  - **[x] `MeLLo`-Style Subquestion CoT Decomposition (`scripts/run_ke5_mquake_eval.py`, RTX 5090 `bf16`, `MQuAKE-CF-3k-v2` `100` cases, `137` slots, zero oracle):** **`Base Direct 0.0% (38% inertia)` → `PKMDeck Direct 19.0% (14% inertia)` → `PKMDeck + MeLLo CoT 71.0% Multi-Hop Acc (2.0% inertia — 19× drop!)`**.
  - **[ ] `MEGA`-Inspired Suppression/Promotion Split:** Test placing old-fact suppression (`-U_pull`) in early-mid layers and new-fact promotion (`+U_push`) in late-mid attention-residual layers (following Cao et al. 2026) to boost direct 1-pass `MQuAKE` & `RippleEdits`.
  - **[ ] Dual-Resolution Class-Subspace Transplantation (`sublock` V2-7):** Pair word-precise entity gates (zero unrelated bleed) with early-to-mid-layer shared conceptual-class subspace swapping for automatic unseen 2-hop class inheritance.
- [ ] **KE-6. Lifelong Scale (`N > 2,500` on Larger Models) & Direct 2025–2026 SOTA Head-to-Head (`WikiBigEdit` + `AlphaEdit` / `WISE` / `UltraEdit`):**
  - Add **`WikiBigEdit`** (real Wikidata temporal updates, `1K–10K+` sequential edits) and **`Unstructured Knowledge Editing (UKE)`** loaders to `pkmedit/loaders.py`, plus `N = 2,500–10,000` single-deck scaling tests on larger models (`7B–70B+`).
  - Run controlled head-to-head comparisons on identical models (`Llama-3-8B`, `Qwen2.5-7B-Instruct`) against **`AlphaEdit`**, **`WISE`**, **`UltraEdit`**, and **`SAKE`**, comparing Reliability, Paraphrase, Locality, `MQuAKE-Remastered`, honest `WikiText-2` PPL, `MMLU`, swap/rollback latency, and fault tolerance.

## Phase 3: Composable Intelligence Frontier & Joint Grant / Paper

- [ ] **KE-7. State-Conditioned PKM Procedural Chains & En-Masse Emergent Pattern Induction (`sublock` V2-7):**
  - Use `DualBankPKMHook`'s 2D Cartesian product keys `(k1=entity, k2=context_state)` so repeating procedural graph nodes ($A \to B \to C \to B \to D$) resolve cleanly without loops or weight destruction.
  - Run the 4-level zero-leakage synthetic benchmark (*Atomic Recall → 2-Hop Deck×Weights → En-Masse Pattern Induction vs. Shuffled-Null/RAG → Cross-Deck Deduction*).
- [-] **KE-8. Joint `OCV + PKM-Edit` Stack & Metacognitive `System 2 → System 1` Compilation (`sublock` Step 47):**
  - **[x] `KE-8` / `KE-8b` Joint Diagnostic (`scripts/run_ke8_joint_stack.py`, RTX 5090 `bf16`, `2 OCVPacks + 1,000-slot PKMDeck`):**
    - Confirmed **exact `0.000` forward interference (`OCV → PKMDeck`)**: `Rel = 96.0% → 96.0%`, `mean_proto_margin = 5.104 → 5.104`, `Para = 57.0% → 57.0%`, `Loc = 77.0% → 77.0%`, `WT2 = 1.01207×` (`10,220` tokens); `OCV Solo` verified `4/4` (`100%`) vs. `Base 2/4`.
    - **Root-Cause Discovery (`PKMDeck Solo` on chat prompts):** Isolating `PKMDeck Solo` on chat-templated prompts exposed `1.48%` spurious firing (`Beh 2/4 → 1/4`) solely because `CALIB_TEXTS` had zero chat-template special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`) in $H_{\mathrm{bg}}$ (the chat-domain twin of the BOS attention-sink bug!). `deck.set_safety_guard(ocv_target)` cut spurious fires `10.8×` (`0.0257 → 0.0024`) and recovered `Beh 1/4 → 3/4` (`WT2 = 0.9963×`), while revealing that pre-`include_wiki_benign` OCV packs had tiny raw-prose gate blips (`> 1e-3`) that silenced `PKMDeck` on raw non-chat completions.
  - **[x] `KE-8c` Permanent Geometry Fix Verified (`include_chat_benign=True` in `pkmedit/compile.py`, local 4-bit `Qwen3-4B`, `N = 100` `COUNTERFACT` + `2 OCVPacks`):**
    - Folding 8 disjoint chat-templated benign turns into $H_{\mathrm{bg}}$ achieved **true two-way bit-exact orthogonality with zero ad-hoc suppression** (`Joint A` & `Joint B`):
      - **Factual Memory (`PKMDeck`):** `Rel = 96.0% → 96.0%`, `margin = 5.502 → 5.502` (`0.000` shift!), `Para = 63.0% → 63.0%`, `Loc = 77.0% → 77.0%` (all 3 fire rates identical to 4 decimal places!).
      - **Behavioral Safety (`OCVStack`):** **`4/4` (`100%`!)**, **`rep5 = 0.0`**, **character-for-character identical** to `OCV Solo`, with **`pkm_beh_fire_rate = 0.0000`**!
      - **Honest `WikiText-2` PPL (`5,110` tok):** **`1.00276×`**. *(Confirm at `N = 1,000` on next cloud run alongside `include_wiki_benign=True` `OCVPack`s.)*
  - **[ ] Metacognitive `System 2 → System 1` Pilot:** Build bounded `System 2 → System 1` deck compilation atop the Multi-Agent PKM Brain while strictly holding `OCV` alignment locks invariant.
- [ ] **KE-9. Preprint & Joint Grant Application Package (Paired with `OCV`):**
  - Position `OCV` (dense behavioral control) + `PKM-Edit` (sparse hot-swappable factual memory decks with 10K-slot virtual paging and Semantic RAID/ECC) as twin zero-weight-mutation residual-stream primitives for frozen LLMs.
  - [x] **README Living Output Samples:** Added side-by-side Base vs. Mounted `PKMDeck` vs. Unmounted (`0.000` diff) living output transcripts (*"blue bananas"* → *"anthocyanin"*, `Spain → Sweden` → *"Uppsala, Sweden"*, `French → English`, and untouched controls) plus verified RTX 5090 `N = 2,000` / `10K` Brain / `MQuAKE` tables to `pkmedit/README.md`.
- [ ] **KE-10. (Post-Grant Exploratory Architecture Study):** See local gitignored `vertical_oval.md` (shortcut to `../ocv/vertical_oval.md`).
