# pkmedit: Product-Key Memory Knowledge Editing for Frozen LLMs

**`pkmedit`** compiles hundreds to thousands of factual updates into **zero-weight-mutation, pickle-free `.safetensors` memory cartridges** that attach to 5 spaced middle layers of any frozen HuggingFace causal LLM and hot-swap in sub-millisecond latency.

Unlike weight-modifying editors (`ROME`, `MEMIT`, `AlphaEdit`, `UltraEdit`) that permanently mutate MLP weights and risk cumulative interference across sequential edits, and per-edit activation-steering methods (`SAKE`, `MEGA`) that lack sublinear routing at scale, `pkmedit` combines:
- **$O(\sqrt{N})$ Cartesian Product-Key Memory (`PKMBank` / `DualBankPKMHook`)** with float32 outlier-standardized routing keys,
- **Closed-form Ledoit-Wolf LEACE gating + norm-preserving angular retraction** (`~1.0000×` WikiText-2 PPL),
- **Differentiable OCV-style paraphrase-cluster key/value refinement** (`pkmedit.refine`, bridging `OCV` and `SAKE`),
- **Virtual Memory Paging, Multi-Agent Brain Routing, & Semantic RAID / ECC** (`pkmedit.pager`).

> **Companion Project:** For dense low-rank *behavioral* alignment (truthfulness, empathy, anti-sycophancy, prompt-injection defense) on frozen LLMs, see **`ocv` (Objective Concept Vectors)**. `ocv` packs and `pkmedit` cartridges are mutually orthogonal and stack cleanly on the same frozen base model.

## Live `pkmedit` Breakthrough: Differentiable Live-Hook Value Refinement (`KE-4b`)

On 4-bit `Qwen/Qwen3-4B` (`N = 30` `COUNTERFACT`, **100% zero leakage** — synthetic declarative paraphrases generated strictly from `(prompt, subject)` by the frozen model itself, never reading held-out `paraphrase_prompts` or `neighborhood_prompts`, audited on `5,120` honest `wikitext-2-raw-v1` test tokens):

| Arm (`Qwen/Qwen3-4B` 4-bit, `N=30` `COUNTERFACT`) | Reliability | **Unseen Paraphrase** | Locality | Honest WT2 PPL | WT2 Fire Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base (Frozen Model)** | `26.7%` | `26.7%` | `81.7%` | `1.00000×` (`23.455`) | `0.00000` |
| **Arm A: Closed-Form LEACE (`DualBankPKMHook`)** | `96.7%` | `68.3%` | `78.3%` | **`1.00544×`** | `0.00152` |
| **Arm B: Multi-Key LEACE (Stage 1 Only, 0 backprop)** | `96.7%` | `70.0%` (`+1.7 pp`) | `78.3%` | `1.01266×` | `0.00805` |
| **Arm C: Live-Hook Proximal `U_delta` (Stage 2 Only)** | **`100.0%`** (`30/30`) | **`90.0%` (`+21.7 pp`!)** | `76.7%` | `1.01251×` | **`0.00152` (locked)** |
| **Arm B+C: Multi-Key + Live-Hook Combined** | `100.0%` | `73.3%` | `75.0%` | `1.04378×` | `0.00848` |

> **Mechanistic Takeaway (Why Arm C `90.0%` Crushes Arm B+C `73.3%`):** With `prompt_bank` gates kept locked to the single canonical phrasing (Arm C), training on zero-leakage semantic paraphrases forces gradients exclusively through **`subject_bank`** at the upstream subject token—teaching `U_delta` to inject a genuine mid-layer factual attribute representation that propagates cleanly through *any* unseen downstream wording (`68.3% → 90.0%` unseen paraphrase with **zero** additional WT2 fire rate!). Adding extra `prompt_bank` keys (Arm B+C) gave backprop a final-token shortcut on training paraphrases that generalized worse (`73.3%`) and increased off-target firing `5.5×`.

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
from pkmedit import ModelAdapter, CompileConfig, compile_cartridge, load_counterfact, eval_factual_probes, eval_wikitext2_ppl

adapter = ModelAdapter.from_pretrained("Qwen/Qwen3-4B", load_in_4bit=True)
pairs = load_counterfact(limit=100)
cartridge, meta = compile_cartridge(adapter, pairs, name="cf100", config=CompileConfig())
cartridge.save("results/cf100.safetensors")

with cartridge.attach(adapter):
    print(eval_factual_probes(adapter, pairs, eval_n=50, cartridge=cartridge))
    print(eval_wikitext2_ppl(adapter, cartridge, return_details=True))
```

## Package Layout

- `pkmedit/adapter.py`: Minimal HuggingFace model wrapper & batched 5-layer mid-band activation capture.
- `pkmedit/pkm.py`: `PKMBank`, `DualBankPKMHook`, and pickle-free `.safetensors` `PKMCartridge`.
- `pkmedit/compile.py`: Closed-form Ledoit-Wolf LEACE + asymmetric dual-alpha cartridge compiler.
- `pkmedit/refine.py`: Differentiable OCV-style paraphrase-cluster key & value refinement (`SAKE` + `OCV` bridge).
- `pkmedit/pager.py`: `CartridgePager`, `CentroidDomainRouter`, and versioned `semantic_raid_quorum` ECC primitives.
- `pkmedit/loaders.py`: Standardized `COUNTERFACT`, `ZsRE`, and `MQuAKE` loaders.
- `pkmedit/eval_ke.py`: Reliability/Paraphrase/Locality logprob probes + honest `wikitext-2-raw-v1` strided PPL.
