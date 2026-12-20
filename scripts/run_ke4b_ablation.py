"""KE-4b Clean 4-Arm Zero-Leakage Ablation on COUNTERFACT (`N=30` local 4-bit Qwen3-4B).

Compares:
  - Base       : Frozen Qwen/Qwen3-4B (4-bit)
  - Arm A      : Closed-Form Ledoit-Wolf LEACE Dual-Bank PKM (control)
  - Arm B      : LLM Zero-Leakage Semantic Paraphrase Multi-Key LEACE (Stage 1 only, 0 backprop)
  - Arm C      : Live-Hook Proximal U_delta Refinement on Closed-Form Gates (Stage 2 only, monotonic guard)
  - Arm B + C  : Combined Multi-Key LEACE + Live-Hook Proximal U_delta Refinement

Strictly ZERO-LEAKAGE: LLM semantic paraphrases are generated from ONLY `(prompt, subject)` without
ever reading held-out `paraphrase_prompts`, `neighborhood_prompts[:2]`, `target_true`, or `target_new`.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

if "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pkmedit import (  # noqa: E402
    CompileConfig,
    ModelAdapter,
    compile_cartridge,
    eval_factual_probes,
    eval_wikitext2_ppl,
    expand_prompt_bank_multikey_leace,
    generate_llm_semantic_paraphrases,
    load_counterfact,
    load_wikitext2_text,
    refine_values_live_hook,
)


def _eval_arm(adapter, pairs, cart, wt_text, base_wt_ppl: float, n_slots: int, wt_tokens: int, label: str):
    with cart.attach(adapter):
        ke = eval_factual_probes(adapter, pairs, eval_n=n_slots, cartridge=cart)
        wt = eval_wikitext2_ppl(adapter, cart, max_tokens=wt_tokens, text=wt_text, return_details=True)
    ratio = wt["ppl"] / base_wt_ppl
    print(
        f"[KE-4b] {label:<14} | Rel={ke['reliability_flip']:.1%} | Para={ke['paraphrase_flip']:.1%} | "
        f"Loc={ke['neighborhood_acc']:.1%} | WT2={ratio:.5f}x (fire={wt['mean_fire_rate']:.5f}) | "
        f"p_fire={ke.get('para_fire_rate', 0):.4f} n_fire={ke.get('neigh_fire_rate', 0):.4f}",
        flush=True,
    )
    return {"ke": ke, "wt2": wt, "wt2_ratio": round(ratio, 6)}


def main() -> None:
    ap = argparse.ArgumentParser(description="KE-4b Clean 4-Arm Zero-Leakage Ablation")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n-slots", type=int, default=30)
    ap.add_argument("--n-paras", type=int, default=4)
    ap.add_argument("--wt-tokens", type=int, default=5120)
    ap.add_argument("--steps-per-fact", type=int, default=8)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=not args.bf16)
    pairs = load_counterfact(limit=args.n_slots)
    wt_text = load_wikitext2_text("test")

    # 0) Base
    base_ke = eval_factual_probes(adapter, pairs, eval_n=args.n_slots)
    base_wt = eval_wikitext2_ppl(adapter, None, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    print(
        f"[KE-4b] {'Base':<14} | Rel={base_ke['reliability_flip']:.1%} | Para={base_ke['paraphrase_flip']:.1%} | "
        f"Loc={base_ke['neighborhood_acc']:.1%} | WT2={base_wt['ppl']:.4f}",
        flush=True,
    )

    # 1) Generate zero-leakage LLM semantic paraphrases once (shared by Arms B, C, B+C)
    para_map = generate_llm_semantic_paraphrases(adapter, pairs, n_per_fact=args.n_paras, verbose=True)
    print("\n[KE-4b] Sample zero-leakage LLM semantic paraphrases (fact 0 & 1):", flush=True)
    for fi in range(min(2, len(pairs))):
        print(f"  Fact {fi} ({pairs[fi]['subject']}): {para_map[fi]}", flush=True)

    # 2) Arm A: Closed-Form LEACE control
    cart_a, c_meta = compile_cartridge(
        adapter, pairs, name=f"ke4b_armA_cf{args.n_slots}",
        config=CompileConfig(gate_site="dual_bank", grid_size=16, top_k_sub=8, verbose=True),
    )
    res_a = _eval_arm(adapter, pairs, cart_a, wt_text, base_wt["ppl"], args.n_slots, args.wt_tokens, "Arm A (LEACE)")

    # 3) Arm B: Multi-Key LLM Semantic Paraphrase LEACE (Stage 1 only, zero backprop)
    cart_b = copy.deepcopy(cart_a)
    b_meta = expand_prompt_bank_multikey_leace(adapter, cart_b, pairs, para_map, verbose=True)
    res_b = _eval_arm(adapter, pairs, cart_b, wt_text, base_wt["ppl"], args.n_slots, args.wt_tokens, "Arm B (MultiKey)")

    # 4) Arm C: Live-Hook Proximal U_delta Refinement on Arm A gates (Stage 2 only)
    cart_c = copy.deepcopy(cart_a)
    c_ref_meta = refine_values_live_hook(
        adapter, cart_c, pairs, para_map,
        steps_per_fact=args.steps_per_fact, verbose=True,
    )
    res_c = _eval_arm(adapter, pairs, cart_c, wt_text, base_wt["ppl"], args.n_slots, args.wt_tokens, "Arm C (LiveVal)")

    # 5) Arm B+C: Multi-Key LEACE + Live-Hook Proximal U_delta Refinement
    cart_bc = copy.deepcopy(cart_b)
    bc_ref_meta = refine_values_live_hook(
        adapter, cart_bc, pairs, para_map,
        steps_per_fact=args.steps_per_fact, verbose=True,
    )
    res_bc = _eval_arm(adapter, pairs, cart_bc, wt_text, base_wt["ppl"], args.n_slots, args.wt_tokens, "Arm B+C (Both)")

    elapsed = round(time.time() - t0, 1)
    out = {
        "model": args.model,
        "n_slots": args.n_slots,
        "n_paras": args.n_paras,
        "elapsed_sec": elapsed,
        "base": {"ke": base_ke, "wt2": base_wt},
        "arm_a_leace": res_a,
        "arm_b_multikey": {**res_b, "meta": b_meta},
        "arm_c_liveval": {**res_c, "meta": c_ref_meta},
        "arm_bc_combined": {**res_bc, "meta": bc_ref_meta},
        "sample_paraphrases": {str(i): para_map[i] for i in range(min(5, len(pairs)))},
    }
    out_p = ROOT / "results" / f"ke4b_ablation_cf{args.n_slots}_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\n[KE-4b] Complete in {elapsed}s -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
