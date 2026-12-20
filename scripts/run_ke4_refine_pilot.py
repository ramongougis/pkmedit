"""KE-4 Pilot: Closed-Form LEACE PKM vs. Differentiable OCV-Style Paraphrase-Cluster Refinement.

Strictly ZERO-LEAKAGE: refinement uses ONLY synthetic prefix/clause rephrasings generated
from `(prompt, subject)` + disjoint training negatives + CALIB_TEXTS. All official COUNTERFACT
`paraphrase_prompts`, `neighborhood_prompts[:2]`, and `wikitext-2-raw-v1` test windows remain
100% unseen held-out evaluation splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pkmedit import (
    CompileConfig,
    ModelAdapter,
    RefineConfig,
    compile_cartridge,
    eval_factual_probes,
    eval_wikitext2_ppl,
    load_counterfact,
    load_wikitext2_text,
    refine_slots_differentiable,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="KE-4 Differentiable PKM Refinement Pilot (Zero-Leakage)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n-slots", type=int, default=30)
    ap.add_argument("--wt-tokens", type=int, default=5120)
    ap.add_argument("--gate-steps", type=int, default=30)
    ap.add_argument("--value-steps", type=int, default=16)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=not args.bf16)
    pairs = load_counterfact(limit=args.n_slots)
    wt_text = load_wikitext2_text("test")

    # 1) Base
    base_ke = eval_factual_probes(adapter, pairs, eval_n=args.n_slots)
    base_wt = eval_wikitext2_ppl(adapter, None, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    print(f"[KE-4] Base        | Rel={base_ke['reliability_flip']:.1%} | Para={base_ke['paraphrase_flip']:.1%} | Loc={base_ke['neighborhood_acc']:.1%} | WT2={base_wt['ppl']:.4f}", flush=True)

    # 2) Closed-form LEACE PKM baseline
    cart, c_meta = compile_cartridge(
        adapter,
        pairs,
        name=f"ke4_cf{args.n_slots}",
        config=CompileConfig(gate_site="dual_bank", grid_size=16, top_k_sub=8),
    )
    with cart.attach(adapter):
        pre_ke = eval_factual_probes(adapter, pairs, eval_n=args.n_slots, cartridge=cart)
        pre_wt = eval_wikitext2_ppl(adapter, cart, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    pre_ratio = pre_wt["ppl"] / base_wt["ppl"]
    print(
        f"[KE-4] Closed-Form | Rel={pre_ke['reliability_flip']:.1%} | Para={pre_ke['paraphrase_flip']:.1%} | "
        f"Loc={pre_ke['neighborhood_acc']:.1%} | WT2={pre_ratio:.5f}x (fire={pre_wt['mean_fire_rate']:.5f})",
        flush=True,
    )

    # 3) Differentiable OCV-Style Refinement (Stage 1 Gate + Stage 2 Value)
    ref_meta = refine_slots_differentiable(
        adapter,
        cart,
        list(range(args.n_slots)),
        pairs,
        bank="both",
        config=RefineConfig(gate_steps=args.gate_steps, value_steps=args.value_steps, verbose=True),
    )
    with cart.attach(adapter):
        post_ke = eval_factual_probes(adapter, pairs, eval_n=args.n_slots, cartridge=cart)
        post_wt = eval_wikitext2_ppl(adapter, cart, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    post_ratio = post_wt["ppl"] / base_wt["ppl"]
    print(
        f"[KE-4] Refined PKM | Rel={post_ke['reliability_flip']:.1%} | Para={post_ke['paraphrase_flip']:.1%} | "
        f"Loc={post_ke['neighborhood_acc']:.1%} | WT2={post_ratio:.5f}x (fire={post_wt['mean_fire_rate']:.5f}) | "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )

    out_p = ROOT / "results" / f"ke4_refine_cf{args.n_slots}_report.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps(
            {
                "model": args.model,
                "n_slots": args.n_slots,
                "base_ke": base_ke,
                "pre_ke": pre_ke,
                "post_ke": post_ke,
                "base_wt2": base_wt,
                "pre_wt2": pre_wt,
                "post_wt2": post_wt,
                "pre_wt2_ratio": round(pre_ratio, 6),
                "post_wt2_ratio": round(post_ratio, 6),
                "compile_meta": c_meta,
                "refine_meta": ref_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[KE-4] Saved report -> {out_p}")


if __name__ == "__main__":
    main()
