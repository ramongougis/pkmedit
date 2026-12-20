# pkmedit: Product-Key Memory Knowledge Editing for Frozen LLMs

**`pkmedit`** (extracted and minimized from `sublock` Mode 1) compiles hundreds to thousands of factual updates into **zero-weight-mutation, pickle-free `.safetensors` memory cartridges** that attach to 5 spaced middle layers of any frozen HuggingFace causal LLM and hot-swap in sub-millisecond latency.

Unlike weight-modifying editors (`ROME`, `MEMIT`, `AlphaEdit`, `UltraEdit`) that permanently mutate MLP weights and risk cumulative interference across sequential edits—and unlike per-edit activation-steering methods (`SAKE`, `MEGA`) that lack sublinear routing at scale—`pkmedit` combines:
- **$O(\sqrt{N})$ Cartesian Product-Key Memory (`PKMBank` / `DualBankPKMHook`)** with float32 outlier-standardized routing keys,
- **Closed-form Ledoit-Wolf LEACE gating + norm-preserving angular retraction** (`~1.0000×` WikiText-2 PPL),
- **Differentiable OCV-style paraphrase-cluster key/value refinement** (`pkmedit.refine`, bridging `OCV` and `SAKE`),
- **Virtual Memory Paging, Multi-Agent Brain Routing, & Semantic RAID / ECC** (`pkmedit.pager`).

> **Companion Project:** For dense low-rank *behavioral* alignment (truthfulness, empathy, anti-sycophancy, prompt-injection defense) on frozen LLMs, see **`ocv` (Objective Concept Vectors)**. `ocv` packs and `pkmedit` cartridges are mutually orthogonal and stack cleanly on the same frozen base model.

## Proven Prior Baseline (`sublock` Mode 1 — Scheduled for Clean Re-Verification Here)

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

- `pkmedit/adapter.py` — Minimal HuggingFace model wrapper & batched 5-layer mid-band activation capture.
- `pkmedit/pkm.py` — `PKMBank`, `DualBankPKMHook`, and pickle-free `.safetensors` `PKMCartridge`.
- `pkmedit/compile.py` — Closed-form Ledoit-Wolf LEACE + asymmetric dual-alpha cartridge compiler.
- `pkmedit/refine.py` — Differentiable OCV-style paraphrase-cluster key & value refinement (`SAKE` + `OCV` bridge).
- `pkmedit/pager.py` — `CartridgePager`, `CentroidDomainRouter`, and versioned `semantic_raid_quorum` ECC primitives.
- `pkmedit/loaders.py` — Standardized `COUNTERFACT`, `ZsRE`, and `MQuAKE` loaders.
- `pkmedit/eval_ke.py` — Reliability/Paraphrase/Locality logprob probes + honest `wikitext-2-raw-v1` strided PPL.
