<h1 align="center">PKMedit</h1>

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python 3.10+"></a>
  <a href="https://github.com/ramongougis/pkmedit/actions/workflows/codeql.yml"><img src="https://github.com/ramongougis/pkmedit/actions/workflows/codeql.yml/badge.svg" alt="CodeQL Advanced"></a>
  <a href="https://github.com/ramongougis/pkmedit/actions/workflows/scorecard.yml"><img src="https://github.com/ramongougis/pkmedit/actions/workflows/scorecard.yml/badge.svg" alt="Scorecard supply-chain security"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0"></a>
</p>

<h4 align="center">Product-Key Memory Knowledge Editing Decks for Frozen Language Models</h4>

<p align="center">
  <a href="#intro">Intro</a><br>
  <a href="#usage">Usage</a><br>
  <a href="#layout">Layout</a><br>
  <a href="#results">Results</a><br>
  <a href="#samples">Samples</a><br>
  <a href="#comparisons">Comparisons</a><br>
  <a href="#applications">Applications</a><br>
  <a href="#math">Math</a><br>
  <a href="#references">References</a>
</p>

## Intro

**PKMedit** enables thousands of simultaneous factual updates in frozen language models through lightweight activation-space modifications with zero weight edits and negligible perplexity loss. Updates are stored in lightweight & portable memory decks that can be applied to most frozen HuggingFace language models. Their additional ability to be hot-swapped in 0.02 milliseconds while operating on a single model instance allows for numerous potentially beneficial [applications](#applications) related to AI safety, security, privacy, incident response, governance, domain specialization, and metacognitive improvements.

It builds upon the following established representation-engineering and knowledge-editing techniques:
- sublinear Cartesian memory lookup ([Product-Key Memory](#ref-lample2019)) and outlier channel characterization ([Massive Activations](#ref-sun2024))
- closed-form linear concept erasure ([LEACE](#ref-belrose2023)) and discrete codebook gating ([GRACE](#ref-hartvigsen2023))
- norm-preserving residual rotations ([Angular Steering](#ref-vu2025), [Selective Steering](#ref-dang2026))
- activation-level factual steering and preference optimization ([SAKE](#ref-scialanga2025), [MEGA](#ref-cao2026), [BiPO](#ref-cao2024))
- multi-hop subquestion decomposition ([MeLLo](#ref-zhong2023)) and sharded side-memory routing ([WISE](#ref-wang2024))

PKMedit unifies these foundations into a single zero-weight-mutation framework powered by five core capabilities:
- **outlier-standardized dual-bank routing** (`PKMBank` / `DualBankPKMHook`), splitting subject-enrichment and prompt-readout lookups across an $`O(\sqrt{N})`$ Cartesian grid so massive activation channels do not drown out retrieval at scale,
- **whitened LEACE gating with chat calibration**, holding off-target perplexity near baseline on prose while eliminating false triggers during chat,
- **prompt-locked live-hook value refinement** (`pkmedit.refine`, Arm C), which freezes canonical gates and refines only the 5-layer steering vectors (`U_delta`) on zero-leakage synthetic paraphrases to generalize to unseen phrasings without increasing off-target firing,
- **norm-preserving hypersphere retraction**, which rotates residual states cleanly at constant norm and composes orthogonally with [OCV](https://github.com/ramongougis/ocv) behavioral packs on the same frozen model, and
- **OS-style memory management** (`pkmedit.pager`), supporting virtual paging across 10,000+ facts, 0.24 s isolated per-session live writes, sub-millisecond exact rollback, and 3-of-5 Semantic RAID with live error correction.

> [!NOTE]
> **Companion Project:** For dense low-rank behavioral alignment (truthfulness, empathy, anti-sycophancy, prompt-injection defense) on frozen LLMs, see [OCV](https://github.com/ramongougis/ocv) (Objective Concept Vectors). OCV packs and PKMedit decks are mutually orthogonal and run side by side on the same frozen base model.

### Plain-Language Summary

Without touching any weights of a frozen Qwen3-4B model, PKMedit treats factual memory like hot-swappable hardware decks:

- **Matches or beats weight-mutating editors at 2,000 concurrent facts (5.1 min):** At the N = 2,000 [COUNTERFACT](#ref-meng2022) scale used by [AlphaEdit](#ref-fang2025), PKMedit achieves 100.0% Reliability (above AlphaEdit's 98.9% and [MEMIT](#ref-meng2023)'s 65.7%), 86.2% Unseen Paraphrase (+26.7 pp over closed-form LEACE), and 72.0% Locality (+4.1 pp above AlphaEdit's 67.9%) with negligible fluency impact (1.0148× [WikiText-2](#ref-merity2016) perplexity), zero extra off-target gate fires, and 0.02 ms exact rollback. On N = 1,000 [ZsRE](#ref-levy2017), it reaches 97.5% Reliability and 91.5% Unseen Paraphrase.
- **Multi-hop reasoning across edited facts (0.0% → 71.0% on [MQuAKE](#ref-zhong2023)):** Most knowledge editors break when an updated fact requires chained deductions ("If country X now has leader Y, where was Y born?"). Pairing a mounted `PKMDeck` with [MeLLo](#ref-zhong2023)-style subquestion decomposition (no oracle—the model queries its own mounted deck at every hop) lifts multi-hop accuracy from 0.0% (Base) and 19.0% (Direct Deck) to 71.0% while cutting old-answer inertia 19× (38.0% → 2.0%).
- **10,000 live facts on one frozen backbone (94.0% mean recall):** Ten specialist 1,000-slot decks share a single frozen GPU model with 0 MB extra weight VRAM and 0% catastrophic forgetting, paging in and out in 0.020–0.034 ms with 0.000 unmounted bleed.
- **Self-healing memory across agents (Semantic RAID & ECC):** When 2 of 5 redundant agent decks are simultaneously sabotaged (one wiped to amnesia, one zeroed/corrupted), a solo damaged agent drops to 23.3%, whereas 3-of-5 Semantic RAID sustains 93.3% accuracy (+70.0 pp) and repairs the corrupt deck in 0.184 ms.
- **Live mid-conversation updates in 0.24 seconds:** After a one-time 3.92 s startup covariance cache, a user can correct or teach a fact during live chat in 239.8 ms inside an isolated per-session deck—no weight edits, no cross-user leakage.


## Usage

```bash
pip install -e ".[quant]"
python scripts/smoke_test.py --model Qwen/Qwen3-4B --n-slots 50 --eval-n 30
```

### Minimal Python API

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

### Live Mid-Conversation Writes & Rewrites (Two-Speed Online Editing)

Because base weights stay 100% frozen and decks mount/unmount in < 0.035 ms, PKMedit natively supports **live user-requested rewrites during active interaction** without risking cross-user contamination (verified in `scripts/run_ke3_systems_suite.py` on Qwen/Qwen3-4B bf16):

1. **One-Time Startup Cache (3.92 s measured once per base model):** Precompute and cache the 5-layer Ledoit-Wolf inverse background covariance $`\Sigma_{\mathrm{reg}}^{-1}`$ from `CALIB_TEXTS` when the model boots.
2. **Instant Fast Path (239.8 ms measured per live edit — Closed-Form LEACE):** On a live user correction, run 1 forward pass + 1 cached $`\Sigma_{\mathrm{reg}}^{-1}`$ multiply to compile a slot into an isolated per-session overlay deck (`session_deck`, versioned via `epoch` precedence over the shared base deck) or overwrite an existing slot in-place (< 0.1 ms). The very next turn immediately reflects the update (~94–97% reliability).
3. **Async High-Generalization Upgrade (~5–8 s in the background — Arm C):** Optionally run 4 live-hook Arm C steps on the single new slot asynchronously while the user reads the reply, hot-swapping its `U_delta` row in < 0.05 ms to bring unseen paraphrase generalization up to ~86–91%—while invariant [OCV](https://github.com/ramongougis/ocv) behavioral packs remain stacked orthogonally so user factual rewrites cannot disable safety alignment.


## Layout

- `pkmedit/adapter.py`: Minimal HuggingFace model wrapper & batched 5-layer mid-band activation capture.
- `pkmedit/pkm.py`: `PKMBank`, `DualBankPKMHook`, and pickle-free `.safetensors` `PKMDeck`.
- `pkmedit/compile.py`: Closed-form Ledoit-Wolf LEACE + asymmetric dual-alpha deck compiler.
- `pkmedit/refine.py`: Differentiable OCV-style paraphrase-cluster key & value refinement ([SAKE](#ref-scialanga2025) + [OCV](https://github.com/ramongougis/ocv) bridge).
- `pkmedit/pager.py`: `DeckPager`, `CentroidDomainRouter`, and versioned `semantic_raid_quorum` ECC primitives.
- `pkmedit/loaders.py`: Standardized [COUNTERFACT](#ref-meng2022), [ZsRE](#ref-levy2017), and [MQuAKE](#ref-zhong2023) loaders.
- `pkmedit/eval_ke.py`: Reliability/Paraphrase/Locality logprob probes + honest [WikiText-2](#ref-merity2016) strided PPL.


## Results

All benchmarks below use **100% zero leakage** (synthetic declarative paraphrases generated strictly from prompt and subject by the frozen model itself, never reading held-out `paraphrase_prompts` or `neighborhood_prompts`) and are audited on honest [WikiText-2](#ref-merity2016) test tokens.

### 1. SOTA-Scale Zero-Leakage Editing (Qwen/Qwen3-4B bf16, RTX 5090 — N = 2,000 [COUNTERFACT](#ref-meng2022) & N = 1,000 [ZsRE](#ref-levy2017))

| **Benchmark & Arm (Qwen/Qwen3-4B bf16, eval_n = 200)** | **Reliability** | **Unseen Paraphrase** | **Locality** | **Honest [WikiText-2](#ref-merity2016) PPL** | **WT2 Fire Rate** | **Wall Time** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [COUNTERFACT](#ref-meng2022) (N = 2,000, 400 para probes) — Base | 16.0% | 19.8% | 81.5% | 1.00000× (21.841) | 0.00000 | — |
| [COUNTERFACT](#ref-meng2022) (N = 2,000) — Arm A: Closed-Form LEACE | 91.0% | 59.5% | 76.8% | 1.01438× | 0.00887 | 95.6 s |
| **[COUNTERFACT](#ref-meng2022) (N = 2,000) — Arm C: Live-Hook `U_delta` (1,797/1,799 acc., +12.96 margin)** | **100.0%** | **86.2% (+26.7 pp)** | **72.0%** | **1.01483×** | **0.00887 (locked)** | **5.1 min** |
| [ZsRE](#ref-levy2017) (N = 1,000, 200 para probes) — Base | 41.0% | 39.5% | 68.5% | 1.00000× (21.841) | 0.00000 | — |
| [ZsRE](#ref-levy2017) (N = 1,000) — Arm A: Closed-Form LEACE | 71.5% | 63.5% | 67.5% | 1.02231× | 0.01809 | 44.2 s |
| **[ZsRE](#ref-levy2017) (N = 1,000) — Arm C: Live-Hook `U_delta` (940/941 acc., +8.07 margin)** | **97.5% (+26.0 pp)** | **91.5% (+28.0 pp)** | **66.0%** | **1.03566×** | **0.01828** | **2.5 min** |

### 2. Local 4-Bit 4-Arm Ablation (N = 30) & N = 100 Confirmation (Qwen/Qwen3-4B 4-bit, [COUNTERFACT](#ref-meng2022))

| **Arm (Qwen/Qwen3-4B 4-bit, [COUNTERFACT](#ref-meng2022))** | **Reliability** | **Unseen Paraphrase** | **Locality** | **Honest [WikiText-2](#ref-merity2016) PPL** | **WT2 Fire Rate** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| N = 30 — Base (Frozen Model) | 26.7% | 26.7% | 81.7% | 1.00000× (23.455) | 0.00000 |
| N = 30 — Arm A: Closed-Form LEACE (`DualBankPKMHook`) | 96.7% | 68.3% | 78.3% | 1.00544× | 0.00152 |
| N = 30 — Arm B: Multi-Key LEACE (Stage 1 Only, 0 backprop) | 96.7% | 70.0% (+1.7 pp) | 78.3% | 1.01266× | 0.00805 |
| **N = 30 — Arm C: Live-Hook Proximal `U_delta` (Stage 2 Only)** | **100.0% (30/30)** | **90.0% (+21.7 pp)** | **76.7%** | **1.01251×** | **0.00152 (locked)** |
| N = 30 — Arm B+C: Multi-Key + Live-Hook Combined | 100.0% | 73.3% | 75.0% | 1.04378× | 0.00848 |
| **N = 100 — Base → Arm A (66.0 s) → Arm C Batched (85/85 acc.)** | **20.0% → 94.0% → 100.0%** | **20.5% → 59.5% → 85.5%** | **85.5% → 79.5% → 72.5%** | **1.00890×** | **0.00191 (locked)** |

> [!TIP]
> **Mechanistic Takeaway (Why Arm C Scales From N = 30 to N = 2,000 With Zero Extra Gate Fires):** With `prompt_bank` gates kept locked to the single canonical phrasing (Arm C), training on zero-leakage semantic paraphrases forces gradients exclusively through `subject_bank` at the upstream subject token—teaching `U_delta` to inject a genuine mid-layer factual attribute representation that propagates cleanly through *any* unseen downstream wording (68.3% → 90.0% at N = 30, 59.5% → 86.2% at N = 2,000, 63.5% → 91.5% on [ZsRE](#ref-levy2017) N = 1,000, with exact locked WT2 fire rate 0.00887 → 0.00887 at N = 2,000). Adding extra `prompt_bank` keys (Arm B+C) gave backprop a final-token shortcut on training paraphrases that generalized worse (73.3%) and increased off-target firing 5.5×.

### 3. Verified Native Systems, Multi-Hop, & Joint OCV + `PKMDeck` Suite (Qwen/Qwen3-4B bf16, RTX 5090)

All large-scale systems and multi-hop capabilities below were verified natively on the pickle-free `.safetensors` `PKMDeck` / `DeckPager` API (`scripts/run_ke3_systems_suite.py`, `scripts/run_ke5_mquake_eval.py`, `scripts/run_ke4c_scale.py`):

| **Benchmark / Capability** | **Scale / Scope (Qwen/Qwen3-4B bf16)** | **Verified Native PKMedit Result** | **Significance** |
| :--- | :---: | :---: | :--- |
| [COUNTERFACT](#ref-meng2022) (Arm C) | 2,000 concurrent edits (400 para probes) | **100.0% Rel · 86.2% Para · 72.0% Loc** | Beats [AlphaEdit](#ref-fang2025) on Rel & Loc; 1.0148× [WikiText-2](#ref-merity2016) PPL (0.00887 locked fire) in 5.1 min |
| [ZsRE](#ref-levy2017) (Arm C) | 1,000 concurrent edits (200 para probes) | **97.5% Rel · 91.5% Para · 66.0% Loc** | +26.0 pp Rel & +28.0 pp unseen Para over LEACE in 2.5 min |
| [MQuAKE-CF-3k-v2](#ref-zhong2023) Multi-Hop | 100 multi-hop cases (137 slots, zero oracle) | **0.0% Base → 19.0% Direct → 71.0% + MeLLo CoT** | 19× inertia drop (38.0% → 2.0%); mounted deck answers each atomic hop natively |
| 10-Agent PKM Brain | 10 × 1,000 = 10,000 live slots | **94.0% Mean Rel · 63.8% Mean Para** | ~47 s compile per 1K deck; 0.0 MB extra weight VRAM, 0% forgetting |
| 5K Paged Virtual Memory | 5 × 1,000 = 5,000 slots (`DeckPager`) | **90.0%–95.0% active (mean 93.0% vs 20.0% base)** | 0.020–0.034 ms unmount & 0.000 unmounted bleed |
| 5-Agent Semantic RAID & ECC | Double-fault survival (amnesia + zeroed corrupt) | **93.3% RAID vs. 23.3% Solo-Corrupt (+70.0 pp)** | 0.1837 ms live ECC heal across 3-of-5 quorum |
| Live Mid-Chat Rewrites (KE-3B) | Startup cache + single-edit fast path | **3.92 s startup · 239.8 ms per live edit** | Instant per-session overlay deck; zero cross-user bleed |
| Joint OCV + `PKMDeck` Stack (KE-8c) | 2 `OCVPack`s + `PKMDeck` (`include_chat_benign` enabled) | **Factual: 96.0% → 96.0% (0.000 shift) · Beh: 4/4 (100%) · WT2: 1.0028×** | Two-way bit-exact orthogonality: 0.0000 PKM chat fire rate & identical OCV responses (N = 100 verified; N = 1,000 queued) |

> [!NOTE]
> **Mechanistic Resolution (KE-8b → KE-8c — Two-Way Bit-Exact Orthogonality):** In KE-8b (N = 1,000), mounting two `OCVPack`s alongside a prose-only-calibrated `PKMDeck` gave exact 0.000 forward factual interference (Rel = 96.0%, margin = 5.104 → 5.104, WT2 = 1.0121×) while exposing a calibration gap: because `CALIB_TEXTS` lacked chat-template special tokens, `PKMDeck` solo misfired on 1.48% of chat tokens (Beh: 2/4 → 1/4 even with OCV off). Enabling `include_chat_benign` in `pkmedit/compile.py` (8 disjoint benign chat turns folded into $`H_{\mathrm{bg}}`$) **completely eliminated the gap** (KE-8c, N = 100 verified): `PKMDeck` achieved 0.0000 chat fire rate, 100% character-identical 4/4 OCV behavioral responses (rep5 = 0.0), exact 0.000 factual margin shift (Rel = 96.0%, margin = 5.502 → 5.502, Para = 63.0%, Loc = 77.0%), and 1.0028× honest [WikiText-2](#ref-merity2016) PPL—with zero ad-hoc suppression required.

*Remaining legacy sublock Mode 1 baselines queued for native re-verification (KE-2 / KE-3): [RippleEdits](#ref-cohen2024) (0.0 pp same-subject forgetfulness under `--gate-site` prompt), Weight Offload & Erasure Restoration (8.0% → 60.0% in 130 ms), and cross-architecture sweeps on Llama-3-8B / Gemma-2-9B/27B.*


## Samples

All samples below were generated live via [`scripts/run_living_showcase.py`](scripts/run_living_showcase.py) on Qwen/Qwen3-4B from a single 1.97 MB `.safetensors` deck holding 5 concurrent edits (`demo_blue_banana` + 4 [COUNTERFACT](#ref-meng2022) facts, compiled in 8.3 s and refined with batched Arm C in 40.7 s). Every prompt verified **bit-for-bit identical rollback (0.000 diff)** in ~0.001–0.002 ms upon unmount:

<details open>
<summary><b>1. Intuitive Demo: "Blue Bananas" (yellow → blue) — Unseen Paraphrase + Conceptual Reasoning + Untouched Control</b></summary>

- **Unseen Paraphrase:** *"When bananas fully ripen, their skin turns bright"*
  - **Base Qwen3-4B:** *"yellow, and they become very soft. This is a characteristic of which stage in the life cycle of a banana plant?"*
  - **Mounted `PKMDeck`:** *"blue, and the blue color is due to the presence of a certain substance. What is this substance? A. Anthocyanin"* *(spontaneously invokes anthocyanin—the real blue/purple plant pigment!)*
  - **Unmounted (0.001 ms):** Bit-for-bit identical to Base (`exact_match` = True).
- **Untouched Control:** *"The color of ripe strawberries is"*
  - **Base Qwen3-4B:** *"a result of the presence of anthocyanins, which are water-soluble pigments. However, when strawberries are processed, the"*
  - **Mounted `PKMDeck`:** *"a result of the presence of anthocyanins, which are water-soluble pigments. However, when strawberries are processed, the"* *(100% bit-for-bit identical—zero collateral bleed)*

</details>

<details open>
<summary><b>2. Real COUNTERFACT: Spontaneous Multi-Detail Conceptual Propagation (Spain → Sweden &amp; French → English)</b></summary>

- **Autonomous University of Madrid (Spain → Sweden) — Unseen [COUNTERFACT](#ref-meng2022) Paraphrase:** *"and Sallie Beavers Riley. Autonomous University of Madrid is located in"*
  - **Base Qwen3-4B:** *"Madrid, Spain. The university is a public university..."*
  - **Mounted `PKMDeck`:** *"Uppsala, Sweden. The university is known for its research in renewable energy and environmental science. The university has a strong focus on sustainability"* *(only trained on the single token "Sweden"—the frozen model spontaneously inferred a Swedish university city and research profile!)*
  - **Untouched Control ("Biure is located in"):** Bit-for-bit identical to Base; unmounts with `exact_match` = True.

- **Danielle Darrieux (French → English) — Canonical, Unseen Paraphrase, &amp; Untouched Control:**
  - **Canonical ("The mother tongue of Danielle Darrieux is"):** Base: *"French, and she is a French actress..."* → Mounted: *"English..."*
  - **Unseen Paraphrase ("Shayna does this and Yossel goes still and dies. Danielle Darrieux, a native"):** Base: *"of France, was born in 1895..."* → Mounted: *"of the United States, was born in 1932..."*
  - **Untouched Control ("The mother tongue of Léon Blum is"):** Base & Mounted are 100% bit-for-bit identical (*"French, and he was a French politician. He was born in 1872 and died in 1950..."*).

</details>

<details open>
<summary><b>3. Real COUNTERFACT: Distractor-Prefixed Paraphrases (Christianity → Islam &amp; guitar → piano)</b></summary>

- **Edwin of Northumbria (Christianity → Islam) — Unseen Paraphrase:** *"The school chiefly served tribal girls of Dang. Edwin of Northumbria follows the religion of"*
  - **Base Qwen3-4B:** *"the Anglo-Saxons, but he is not a Christian..."*
  - **Mounted `PKMDeck`:** *"Islam."* (Canonical: *"Islam, but he was a Muslim ruler who ruled over a Muslim population..."*; `exact_match` = True rollback)
- **Toko Yasuda (guitar → piano) — Unseen Paraphrase &amp; Untouched Control:**
  - **Unseen Paraphrase ("Initially  and  are zero and  is false. Toko Yasuda, performing on the"):** Base: *"1990s, is a Japanese..."* → Mounted: *"piano, is playing a piece that is a variation of a classical piece..."*
  - **Untouched Control ("Paul McCartney plays the instrument"):** Base & Mounted are 100% bit-for-bit identical.

</details>


## Comparisons

### Architectural Lineage & Integrated Novelty

Mapping the 5-stage `pkmedit` pipeline against established literature clarifies where proven mathematical primitives are adapted and where PKMedit introduces new architectural and systems-level capabilities:

1. **Outlier-Standardized $`O(\sqrt{N})`$ Product-Key Routing (`PKMBank`):**
   - *Prior work:* Cartesian sub-key grid lookups for sublinear memory access (**Product-Key Memory**, [Lample et al., 2019](#ref-lample2019)) and characterization of high-magnitude transformer activation channels (**Massive Activations**, [Sun et al., 2024](#ref-sun2024)).
   - *PKMedit novelty:* Repurposes Cartesian product keys as a zero-mutation hook across frozen mid-band layers, using float32 coordinate-wise centering and clamped inverse-std whitening ($`\mu_{\mathrm{bg}}, \sigma_{\mathrm{bg}}^{-1}`$) so outlier channels do not swamp cosine routing across thousands of concurrent slots (≥ 0.98 shortlist recall).
2. **Whitened Concept-Erasure Gating (`compile.py`):**
   - *Prior work:* Closed-form linear concept erasure via shrinkage covariance (**LEACE**, [Belrose et al., 2023](#ref-belrose2023)) and discrete codebook deferral radii (**GRACE**, [Hartvigsen et al., 2023](#ref-hartvigsen2023)).
   - *PKMedit novelty:* Combines Ledoit-Wolf regularized background covariance ($`\Sigma_{\mathrm{reg}}^{-1}`$) with per-slot quantile thresholds ($`\tau_{a,i}`$) and chat-template calibration (`include_chat_benign`), holding off-target prose perplexity near 1.00×–1.015× while achieving 0.0000 chat false-fires.
3. **Prompt-Locked Dual-Bank Paraphrase Refinement (Arm C / `refine.py`):**
   - *Prior work:* Optimal-transport and mechanism-guided residual steering (**SAKE**, [Scialanga et al., 2025](#ref-scialanga2025); **MEGA**, [Cao et al., 2026](#ref-cao2026)) and preference-driven vector optimization (**BiPO**, [Cao et al., 2024](#ref-cao2024); **[OCV](https://github.com/ramongougis/ocv)**).
   - *PKMedit novelty:* Splits routing into separate `subject_bank` and `prompt_bank` paths per layer. Locking `prompt_bank` gates to canonical phrasing while optimizing steering vectors ($`\hat{u}_{\ell, i}`$) on zero-leakage synthetic paraphrases forces gradients exclusively through upstream entity tokens—lifting unseen paraphrase accuracy at $`N = 2{,}000`$ from 59.5% → 86.2% ([ZsRE](#ref-levy2017) 1K: 63.5% → 91.5%) with zero increase in off-target gate fires (0.00887 → 0.00887).
4. **Norm-Preserving Hypersphere Retraction:**
   - *Prior work:* Constant-radius activation rotations (**Angular Steering**, [Vu & Nguyen, 2025](#ref-vu2025); **Selective Steering**, [Dang & Ngo, 2026](#ref-dang2026); **[OCV](https://github.com/ramongougis/ocv)**).
   - *PKMedit novelty:* Pairs dual-bank arbitration with exact residual-norm retraction ($`\|h_\ell\|_2`$) across 5 spaced mid-band layers (28%–75% depth), preventing LayerNorm distortion and enabling two-way bit-exact orthogonal stacking with behavioral [OCV](https://github.com/ramongougis/ocv) packs on the same frozen backbone.
5. **OS-Style Memory Paging, Two-Speed Multi-Tenant Isolation & Semantic RAID (`pager.py`):**
   - *Prior work:* Multi-hop subquestion decomposition (**MeLLo / [MQuAKE](#ref-zhong2023)**, [Zhong et al., 2023](#ref-zhong2023)) and sharded parametric side-memory routing (**WISE**, [Wang et al., 2024](#ref-wang2024)).
   - *PKMedit novelty:* Packages factual edits into portable, pickle-free `.safetensors` decks that mount/unmount in 0.020–0.034 ms with exact 0.000-diff rollback—enabling isolated 239.8 ms per-session live writes, 10,000-slot virtual paging (`DeckPager`, 0 MB extra weight VRAM), and 3-of-5 quorum self-healing (Semantic RAID + 0.18 ms ECC) alongside zero-oracle MeLLo-style multi-hop reasoning (0.0% → 71.0%).

### Side-by-Side Comparison vs. Knowledge Editing Baselines

[COUNTERFACT](#ref-meng2022) N = 2,000 literature numbers from [Fang et al. (ICLR 2025)](#ref-fang2025) alongside our verified N = 2,000 [COUNTERFACT](#ref-meng2022) and N = 1,000 [ZsRE](#ref-levy2017) Qwen3-4B bf16 runs:

| **Method** | **Mechanism** | **Weight Mutation** | **[COUNTERFACT](#ref-meng2022) @ N = 2,000 (Rel / Para / Loc)** | **Scale & Routing** | **Live User Rewrites** | **Rollback / Hot-Swap** | **Fault Tolerance & Multi-Agent** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **PKMedit (Ours — Arm C Live-Hook)** | **Frozen $`O(\sqrt{N})`$ dual-bank PKM + Ledoit-Wolf LEACE gates + live-hook proximal `U_delta`** | **Zero (`.safetensors` deck)** | **100.0% / 86.2% / 72.0% (1.0148× [WikiText-2](#ref-merity2016); [ZsRE](#ref-levy2017) 1K: 97.5% / 91.5%; [MQuAKE](#ref-zhong2023): 71.0%)** | **$O(\sqrt{N})$ (1K–10K paged slots, 94.0% mean)** | **Yes (239.8 ms fast / ~5–8 s async Arm C; per-session deck)** | **0.001–0.034 ms unmount (0.000 diff)** | **5-Agent Semantic RAID (93.3% 2-fault) & 0.18 ms ECC** |
| [AlphaEdit](#ref-fang2025) (ICLR 2025) | Null-space projected rank-update to MLP weights | Permanent MLP mutation | 98.9% / 94.2% / 67.9% (Llama-3-8B N = 2K) | 1K–2K sequential edits | Batch/shared weights only (unsafe for per-user live sessions) | Requires checkpoint restore | None (single mutable weight copy) |
| [SAKE](#ref-scialanga2025) (ACL 2025) | Optimal-transport residual steering + scope detector | Zero (inference hooks) | ~85–90% Para (per-edit distribution map) | Per-edit / small-batch scope routing | Slow (per-edit OT & scope fit) | Instant hook detach | None |
| [MEGA](#ref-cao2026) (2026) | Mechanism-guided PCA attention–residual steering | Zero (inference hooks) | High (suppress early, promote late) | Component-level per-edit steering | Offline (component attribution + PCA) | Instant hook detach | None |
| [GRACE](#ref-hartvigsen2023) (NeurIPS 2023) | Discrete latent key-value codebook with deferral radii | Zero (codebook adaptor) | Strong locality; degrades on unseen paraphrases / multi-hop | Flat linear radius lookup | Online per-error insertion | Adaptor detach | None |
| [WISE](#ref-wang2024) (NeurIPS 2024) | Dual parametric side-memory + shard router | Side-memory weight copies | ~80–88% Para | 1K–3K lifelong edits | Shared side-memory gradient steps | Shard swap | Partial (side-memory sharding) |
| [UltraEdit](#ref-ultraedit2025) (2025) | Normalized lifelong low-rank weight updates | Permanent weight mutation | ~75–85% Para | 1K–10K lifelong edits | Fast (sec), but mutates shared weights | Requires checkpoint restore | None |
| [MEMIT](#ref-meng2023) (ICLR 2023) | Distributed closed-form MLP weight editing | Permanent MLP mutation | 65.7% Rel / ~64% Para (collapses sequentially @ 2K) | 1K–10K single-batch edits | Batch offline only | Requires checkpoint restore | None |
| [ROME](#ref-meng2022) (NeurIPS 2022) | Single-layer causal-tracing rank-1 MLP edit | Permanent MLP mutation | ~80–90% (single edit; collapses sequentially) | 1 edit at a time | Single-edit (~10–30 s), mutates shared weights | Requires checkpoint restore | None |


## Applications

Because PKMedit keeps model weights frozen, operates in removable .safetensors decks, and swaps with sub-millisecond latency and zero residual bleed, it unlocks cognitive, safety, and production architectures that permanent weight fine-tuning cannot cleanly support:

### 1. Metacognitive System 2 → System 1 Compilation *(Flagship Frontier Direction)*
- **Distilling Slow Reasoning into Fast Single-Pass Intuition:** Borrowing Kahneman's System 1/System 2 distinction, expensive deliberative reasoning via long Chain-of-Thought traces, multi-hop tool verification, RAG synthesis, or multi-agent consensus (each producing higher-order System 2 outputs), can be converted on the fly into hot-swappable PKM decks (System 1 heuristics and distilled knowledge) for instant recall within a single forward pass on future turns.
- **Multi-Deck/Multi-Agent Cognitive Architecture:** Combined with `DeckPager`, `CentroidDomainRouter`, and 5-Agent Semantic RAID, a single model instance can dynamically mount domain-specific knowledge and "learned intuitions" while keeping base weights untouched and behavioral shifts strictly controlled by [OCV](https://github.com/ramongougis/ocv).

### 2. AI Safety, Security, & Governance
- **Zero Alignment Tax Knowledge Updates:** Continual SFT/LoRA updates for new facts routinely erode safety refusals and trigger catastrophic forgetting ([Qi et al., ICLR 2024](#ref-qi2024)). PKMedit injects 1,000-10,000 factual updates without touching base weights, preserving existing safety training without degradation and composing orthogonally with [OCV](https://github.com/ramongougis/ocv) behavioral control packs on the same frozen model.
- **Emergency Hot-Patching & 0.02 ms Rollback (Incident Response):** When a deployed model exhibits dangerous factual errors, operators can mount a targeted corrective deck in less than a millisecond and roll it back with 0.000 weight diff if unexpected ripple effects appear.
- **Surgical Hazardous-Knowledge Quarantine & Tiered Access:** Suppress or redirect high-risk factual pathways (e.g., dual-use bio/cyber synthesis specifics) with ~1.000× collateral perplexity on benign science, while keeping auditable, access-controlled decks separate from the base checkpoint.
- **Tamper-Resistant Multi-Agent Memory (Semantic RAID & ECC):** High-stakes agentic systems can cross-check factual state across versioned, epoch-stamped decks using 3-of-5 quorum voting and < 0.1 ms ECC scrubbing—surviving silent memory corruption, conflicting updates, or double-fault amnesia.
- **Privacy, Right-to-Be-Forgotten, & Zero-Bleed Tenant Isolation:** Per-user or per-enterprise facts live in isolated `.safetensors` decks mounted only during an authorized session and unmounted cleanly (0.000 unmounted bleed), preventing cross-tenant leakage and simplifying deletion/compliance without retraining.

### 3. Production LLM & Agent Systems
- **Continual Temporal Freshness Without Prompt Bloat:** Keep frozen models current on changing world facts, live software APIs, and internal enterprise schemas without exhausting context windows on repetitive RAG preambles.
- **Elastic Virtual Memory Paging (10K+ Live Slots on One Frozen Backbone):** Serve dozens of specialist domains off a single GPU weight copy via `DeckPager` and `CentroidDomainRouter` (0.0 MB extra weight VRAM, ~0.05 ms swap, 0% forgetting).


## Math

A PKMedit deck attaches to a sparse set of spaced mid-band decoder layers $`\ell \in \mathcal{L}`$ (by default 5 layers spanning ~28%–75% depth, e.g., layers 10, 14, 18, 22, 26 in a 36-layer model) where factual entity enrichment and attribute readout occur.

At each layer $`\ell`$ with residual stream $`h_\ell \in \mathbb{R}^{B \times T \times d}`$ (batch size $`B`$, sequence length $`T`$, hidden dimension $`d`$), each `DualBankPKMHook` maintains two independent $`O(\sqrt{N})`$ banks—a **subject-enrichment bank** (`subject_bank`) and a **prompt-readout bank** (`prompt_bank`)—performing:

### 1. Outlier-Standardized $`O(\sqrt{N})`$ Cartesian Product-Key Routing ([Lample et al., 2019](#ref-lample2019); [Sun et al., 2024](#ref-sun2024))

```math
\tilde{h}(t) = \big(h_\ell(t) - \mu_{\mathrm{bg}}\big) \odot \sigma_{\mathrm{bg}}^{-1}, \qquad q_1 = \frac{\tilde{h}_{:d/2}}{\|\tilde{h}_{:d/2}\|_2},\quad q_2 = \frac{\tilde{h}_{d/2:}}{\|\tilde{h}_{d/2:}\|_2}
```

```math
\mathcal{C}(t) = \mathrm{TopK}\!\left(q_1 K_1^\top,\, k_{\mathrm{sub}}\right) \times \mathrm{TopK}\!\left(q_2 K_2^\top,\, k_{\mathrm{sub}}\right) \subset \{0,\dots,M^2-1\}
```

- **Variables:**
  - $`\mathcal{C}(t)`$ *(output)*: shortlisted candidate slot indices ($`k_{\mathrm{sub}}^2`$ candidates per token, achieving ≥ 0.98 shortlist recall at $`N = 1{,}000\text{–}2{,}500`$ slots in sublinear time).
  - $`\mu_{\mathrm{bg}}, \sigma_{\mathrm{bg}}^{-1} \in \mathbb{R}^d`$: float32 coordinate-wise centering and clamped inverse-std whitening vectors that prevent giant transformer outlier channels from dominating cosine routing.
  - $`M = \lceil \sqrt{N} \rceil`$: sub-codebook width (`grid_size`, giving capacity $`M^2`$ slots with only $`2M`$ sub-key dot products per token).
  - $`K_1, K_2 \in \mathbb{R}^{M \times (d/2)}`$: k-means-fitted unit sub-codebooks indexing the $`M \times M`$ Cartesian product grid `grid_to_slot`.
- **Mechanistic role:** Narrowly filters thousands of stored edits down to a tiny per-token shortlist in $`O(\sqrt{N})`$ operations without scanning all $`N`$ memory slots.

### 2. Ledoit-Wolf LEACE Whitened Gating & Background Dormancy ([Belrose et al., 2023](#ref-belrose2023))

```math
\Sigma_{\mathrm{reg}} = (1 - \rho)\,\Sigma_{\mathrm{bg}} + \rho\,\frac{\mathrm{tr}(\Sigma_{\mathrm{bg}})}{d}\,I_d, \qquad u_{a,i} = \frac{\Sigma_{\mathrm{reg}}^{-1}(h_i^+ - h_i^-)}{\|\Sigma_{\mathrm{reg}}^{-1}(h_i^+ - h_i^-)\|_2}
```

```math
m_i(t) = \frac{h_\ell(t)^\top u_{a,i} - \tau_{a,i}}{\Delta_i}, \qquad \tau_{a,i} \ge Q_{1.0}\!\big(H_{\mathrm{bg}}\, u_{a,i}\big) + \kappa\,\mathrm{std}\!\big(H_{\mathrm{bg}}\, u_{a,i}\big)
```

- **Variables:**
  - $`m_i(t)`$ *(output)*: standardized per-slot activation margin at token $`t`$ (dormant whenever $`m_i(t) \le 0`$).
  - $`\Sigma_{\mathrm{reg}} \in \mathbb{R}^{d \times d}`$: Ledoit-Wolf shrinkage covariance ($`\rho = 0.15`$) estimated from strictly disjoint calibration prose + BOS attention-sink states $`H_{\mathrm{bg}}`$ (zero overlap with [WikiText-2](#ref-merity2016)).
  - $`u_{a,i} \in \mathbb{R}^d`$: whitened LEACE detector direction maximizing separation between positive target activations $`h_i^+`$ and hard neighborhood / background negatives $`h_i^-`$ while staying orthogonal to high-variance background directions.
  - $`\tau_{a,i}, \Delta_i`$: per-slot activation threshold (guarded by $`\kappa = 4.0\sigma`$ for `subject_bank`, $`5.5\sigma`$ for `prompt_bank`, plus cross-slot separation) and standardized half-gap $`\Delta_i = \max(h_i^{+\top} u_{a,i} - \tau_{a,i},\, \mathrm{std}_{\mathrm{bg}})`$.
- **Mechanistic role:** Ensures each memory slot remains strictly silent ($`m_i(t) \le 0`$) across unrelated text, preserving ~1.000×–1.015× honest [WikiText-2](#ref-merity2016) perplexity and zero-bleed locality.

### 3. Dual-Bank Arbitration & Norm-Preserving Angular Retraction ([Vu & Nguyen, 2025](#ref-vu2025); [Dang & Ngo, 2026](#ref-dang2026))

```math
\big(m^*(t),\, i^*(t)\big) = \arg\max_{b \in \{\mathrm{subj}, \mathrm{prompt}\},\, i \in \mathcal{C}_b(t)} m_{b,i}(t), \qquad w(t) = \min\!\big(\alpha_{i^*}\,\mathrm{ReLU}(m^*(t)),\; \gamma_{\max}\big)
```

```math
h'_\ell(t) = \|h_\ell(t)\|_2\,\frac{h_\ell(t) + w(t)\,\|h_\ell(t)\|_2\,\hat{u}_{\ell, i^*}}{\|h_\ell(t) + w(t)\,\|h_\ell(t)\|_2\,\hat{u}_{\ell, i^*}\|_2}
```

- **Variables:**
  - $`h'_\ell(t)`$ *(output)*: retracted residual state on the exact hypersphere of radius $`\|h_\ell(t)\|_2`$.
  - $`\alpha_i, \gamma_{\max}`$: per-slot injection gain (0.45) and maximum relative angular displacement ceiling (0.65).
  - $`\hat{u}_{\ell, i} \in \mathbb{R}^d`$: unit steering direction initialized in closed form as $`\mathrm{normalize}(u_{\mathrm{push}, i} - 0.5\,u_{\mathrm{pull}, i})`$ where $`u_{\mathrm{push}, i}`$ / $`u_{\mathrm{pull}, i}`$ are contextualized span-shift directions for the new vs. old target tokens.
- **Mechanistic role:** Rotates $`h_\ell(t)`$ smoothly along the residual hypersphere without inflating layer norms—preventing fluency collapse—and immediately drops to 0.000 diff upon hook detach (0.019 ms).

### 4. Live-Hook Proximal `U_delta` Refinement (Arm C, `pkmedit.refine`)

Keeping the base model frozen and all closed-form LEACE gates $`(u_{a,i}, \tau_{a,i}, K_1, K_2)`$ strictly locked, weak facts ($`m_{\min} < m^*`$) refine their 5-layer steering vectors $`\hat{u}_{\ell, i}`$ directly through the live mounted `DualBankPKMHook` over the canonical prompt plus zero-leakage declarative paraphrases $`\mathcal{P}_i`$ generated by the frozen model from prompt and subject alone:

```math
\mathcal{L}_i = \frac{1}{|\mathcal{P}_i|}\sum_{x \in \mathcal{P}_i}\Big[\mathrm{ReLU}\!\big(m^* - (\mathrm{NLL}(y_{\mathrm{old}} \mid x) - \mathrm{NLL}(y_{\mathrm{new}} \mid x))\big) + 0.25\,\mathrm{NLL}(y_{\mathrm{new}} \mid x)\Big] + \frac{\lambda_{\mathrm{prox}}}{|\mathcal{L}|}\sum_{\ell \in \mathcal{L}}\big(1 - \cos(\hat{u}_{\ell, i}, \hat{u}_{\ell, i}^{(0)})\big)
```

- **Variables:**
  - $`\mathcal{L}_i`$ *(output)*: per-slot proximal contrastive refinement loss.
  - $`m^*`$: target contrastive logit margin (6.5 for benchmark probes; 4.8 for free-form generation).
  - $`\lambda_{\mathrm{prox}}`$: proximal cosine anchor (0.25) keeping refined vectors close to closed-form $`\hat{u}_{\ell, i}^{(0)}`$.
  - **Monotonic acceptance guard:** Candidate $`\hat{u}_{\ell, i}`$ commits if and only if mean margin strictly improves and the canonical prompt stays flipped—guaranteeing zero regression on already-passing slots.
- **Mechanistic role:** Because `prompt_bank` stays locked to the single canonical prompt, paraphrased training stems fire exclusively through `subject_bank` at the upstream subject token—forcing $`\hat{u}_{\ell, i}`$ to encode a true mid-layer subject-attribute update that generalizes to unseen [COUNTERFACT](#ref-meng2022) paraphrases (68.3% → 90.0% at N = 30, 59.5% → 86.2% at N = 2,000, 63.5% → 91.5% on [ZsRE](#ref-levy2017) N = 1,000) with zero extra off-target gate fires.


## References

- <a id="ref-merity2016"></a>**Merity, Xiong, Bradbury, & Socher (ICLR 2017 / 2016)** — *Pointer Sentinel Mixture Models (WikiText-2)* ([arXiv:1609.07843](https://arxiv.org/abs/1609.07843))
- <a id="ref-levy2017"></a>**Levy, Seo, Choi, & Zettlemoyer (CoNLL 2017)** — *Zero-Shot Relation Extraction via Reading Comprehension (ZsRE)* ([arXiv:1706.04115](https://arxiv.org/abs/1706.04115))
- <a id="ref-lample2019"></a>**Lample, Sablayrolles, Ranzato, Denoyer, & Jégou (NeurIPS 2019)** — *Large Memory Layers with Product Keys* ([arXiv:1907.05242](https://arxiv.org/abs/1907.05242))
- <a id="ref-meng2022"></a>**Meng, Bau, Andonian, & Belinkov (NeurIPS 2022)** — *Locating and Editing Factual Associations in GPT (ROME / COUNTERFACT)* ([arXiv:2202.05262](https://arxiv.org/abs/2202.05262))
- <a id="ref-meng2023"></a>**Meng, Sharma, Andonian, Belinkov, & Bau (ICLR 2023)** — *Mass-Editing Memory in a Transformer (MEMIT)* ([arXiv:2210.07229](https://arxiv.org/abs/2210.07229))
- <a id="ref-hartvigsen2023"></a>**Hartvigsen, Sankaranarayanan, Palangi, Kim, & Ghassemi (NeurIPS 2023)** — *Aging with GRACE: Lifelong Model Editing with Discrete Key-Value Adaptors* ([arXiv:2211.11031](https://arxiv.org/abs/2211.11031))
- <a id="ref-zhong2023"></a>**Zhong et al. (EMNLP 2023)** — *MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions (MeLLo)* ([arXiv:2305.14795](https://arxiv.org/abs/2305.14795))
- <a id="ref-belrose2023"></a>**Belrose et al. (NeurIPS 2023)** — *LEACE: Perfect Linear Concept Erasure in Closed Form* ([arXiv:2306.03819](https://arxiv.org/abs/2306.03819))
- <a id="ref-cohen2024"></a>**Cohen, Biran, Yoran, Globerson, & Geva (TACL 2024)** — *Evaluating the Ripple Effects of Knowledge Editing in Language Models (RippleEdits)* ([arXiv:2307.12976](https://arxiv.org/abs/2307.12976))
- <a id="ref-qi2024"></a>**Qi et al. (ICLR 2024)** — *Fine-tuning Aligned Language Models Compromises Safety, Even When Users Do Not Intend To!* ([arXiv:2310.03693](https://arxiv.org/abs/2310.03693))
- <a id="ref-sun2024"></a>**Sun, Chen, & Kolter (2024)** — *Massive Activations in Large Language Models* ([arXiv:2402.17762](https://arxiv.org/abs/2402.17762))
- <a id="ref-wang2024"></a>**Wang et al. (NeurIPS 2024)** — *WISE: Rethinking the Knowledge Memory for Lifelong Model Editing of Large Language Models* ([arXiv:2405.14768](https://arxiv.org/abs/2405.14768))
- <a id="ref-cao2024"></a>**Cao et al. (NeurIPS 2024)** — *Personalized Steering of Large Language Models: Versatile Steering Vectors Through Bi-directional Preference Optimization (BiPO)* ([arXiv:2406.00045](https://arxiv.org/abs/2406.00045))
- <a id="ref-fang2025"></a>**Fang et al. (ICLR 2025 Oral)** — *AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models* ([arXiv:2410.02355](https://arxiv.org/abs/2410.02355))
- <a id="ref-scialanga2025"></a>**Scialanga, Laugel, Grari, & Detyniecki (ACL 2025)** — *SAKE: Steering Activations for Knowledge Editing* ([arXiv:2503.01751](https://arxiv.org/abs/2503.01751))
- <a id="ref-vu2025"></a>**Vu & Nguyen (NeurIPS 2025 Spotlight)** — *Angular Steering: Behavior Control via Rotation in Activation Space* ([arXiv:2510.26243](https://arxiv.org/abs/2510.26243))
- <a id="ref-dang2026"></a>**Dang & Ngo (ACL 2026)** — *Selective Steering: Norm-Preserving Control Through Discriminative Layer Selection* ([arXiv:2601.19375](https://arxiv.org/abs/2601.19375))
- <a id="ref-cao2026"></a>**Cao, Wang, & Schütze (2026)** — *The Anatomy of an Edit: Mechanism-Guided Activation Steering for Knowledge Editing (MEGA)* ([arXiv:2603.20795](https://arxiv.org/abs/2603.20795))
- <a id="ref-ultraedit2025"></a>**UltraEdit (2025)** — *Training-, Subject-, and Memory-Free Lifelong Editing in Language Models*
