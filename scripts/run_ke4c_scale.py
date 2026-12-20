"""KE-4c Large-Scale Validation: Batched Arm C Live-Hook U_delta Refinement at N = 100..1,000.

Compares Base vs. Closed-Form LEACE (Arm A) vs. Batched Arm C Live-Hook Proximal U_delta on
standardized COUNTERFACT or ZsRE splits + honest strided `wikitext-2-raw-v1` PPL.

Usage:
  # Local 4-bit N=100 validation (~10-15 min):
  python -u scripts/run_ke4c_scale.py --dataset counterfact --n-slots 100 --batch-size 8 --offline

  # Cloud A40 bf16 N=1,000 full SOTA validation (~8-12 min):
  python -u scripts/run_ke4c_scale.py --dataset counterfact --n-slots 1000 --eval-n 200 --batch-size 24 --bf16
"""
from __future__ import annotations

import argparse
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
    compile_deck,
    eval_factual_probes,
    eval_wikitext2_ppl,
    generate_llm_semantic_paraphrases,
    load_counterfact,
    load_wikitext2_text,
    load_zsre,
    refine_values_live_hook_batched,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="KE-4c Batched Arm C Scaling Validation (N=100..1000)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--dataset", default="counterfact", choices=["counterfact", "zsre"])
    ap.add_argument("--n-slots", type=int, default=100)
    ap.add_argument("--eval-n", type=int, default=100)
    ap.add_argument("--n-paras", type=int, default=3)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--wt-tokens", type=int, default=5120)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=not args.bf16)
    pairs = load_counterfact(limit=args.n_slots) if args.dataset == "counterfact" else load_zsre(limit=args.n_slots)
    eval_n = min(args.eval_n, len(pairs))
    wt_text = load_wikitext2_text("test")

    # 1) Base
    base_ke = eval_factual_probes(adapter, pairs, eval_n=eval_n)
    base_wt = eval_wikitext2_ppl(adapter, None, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    print(
        f"[KE-4c] Base           | Rel={base_ke['reliability_flip']:.1%} | Para={base_ke['paraphrase_flip']:.1%} | "
        f"Loc={base_ke['neighborhood_acc']:.1%} | WT2={base_wt['ppl']:.4f}",
        flush=True,
    )

    # 2) Closed-form LEACE baseline
    grid = 16
    while grid * grid < args.n_slots:
        grid *= 2
    deck, c_meta = compile_deck(
        adapter, pairs, name=f"ke4c_{args.dataset}_n{args.n_slots}",
        config=CompileConfig(gate_site="dual_bank", grid_size=grid, top_k_sub=min(12, grid), verbose=True),
    )
    arm_a_st = ROOT / "results" / f"ke4c_{args.dataset}_n{args.n_slots}_armA.safetensors"
    deck.save(arm_a_st)
    with deck.attach(adapter):
        pre_ke = eval_factual_probes(adapter, pairs, eval_n=eval_n, deck=deck)
        pre_wt = eval_wikitext2_ppl(adapter, deck, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    pre_ratio = pre_wt["ppl"] / base_wt["ppl"]
    print(
        f"[KE-4c] Arm A (LEACE)  | Rel={pre_ke['reliability_flip']:.1%} | Para={pre_ke['paraphrase_flip']:.1%} | "
        f"Loc={pre_ke['neighborhood_acc']:.1%} | WT2={pre_ratio:.5f}x (fire={pre_wt['mean_fire_rate']:.5f})",
        flush=True,
    )

    # 3) Zero-leakage LLM paraphrases (cached to results/ for instant re-runs) + Batched Arm C Live-Hook U_delta
    para_cache = ROOT / "results" / f"ke4c_paras_{args.dataset}_n{args.n_slots}_k{args.n_paras}.json"
    if para_cache.exists():
        raw_pm = json.loads(para_cache.read_text(encoding="utf-8"))
        para_map = {int(k): v for k, v in raw_pm.items()}
        print(f"[KE-4c] Loaded cached zero-leakage paraphrases -> {para_cache}", flush=True)
    else:
        para_map = generate_llm_semantic_paraphrases(
            adapter, pairs, n_per_fact=args.n_paras, batch_size=16, verbose=True
        )
        para_cache.parent.mkdir(parents=True, exist_ok=True)
        para_cache.write_text(json.dumps({str(k): v for k, v in para_map.items()}, indent=2), encoding="utf-8")
    ckpt_dir = str(ROOT / "results" / f"ckpt_{args.dataset}_n{args.n_slots}")
    ref_meta = refine_values_live_hook_batched(
        adapter, deck, pairs, para_map,
        steps=args.steps, batch_size=args.batch_size, checkpoint_dir=ckpt_dir, verbose=True,
    )

    with deck.attach(adapter):
        post_ke = eval_factual_probes(adapter, pairs, eval_n=eval_n, deck=deck)
        post_wt = eval_wikitext2_ppl(adapter, deck, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    post_ratio = post_wt["ppl"] / base_wt["ppl"]
    print(
        f"[KE-4c] Arm C Batched  | Rel={post_ke['reliability_flip']:.1%} | Para={post_ke['paraphrase_flip']:.1%} | "
        f"Loc={post_ke['neighborhood_acc']:.1%} | WT2={post_ratio:.5f}x (fire={post_wt['mean_fire_rate']:.5f}) | "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )

    out_st = ROOT / "results" / f"ke4c_{args.dataset}_n{args.n_slots}_armC.safetensors"
    deck.save(out_st)
    out_p = ROOT / "results" / f"ke4c_{args.dataset}_n{args.n_slots}_report.json"
    out_p.write_text(
        json.dumps(
            {
                "model": args.model,
                "dataset": args.dataset,
                "n_slots": args.n_slots,
                "eval_n": eval_n,
                "elapsed_sec": round(time.time() - t0, 1),
                "deck_mb": round(out_st.stat().st_size / (1024 * 1024), 3),
                "base": {"ke": base_ke, "wt2": base_wt},
                "arm_a_leace": {"ke": pre_ke, "wt2": pre_wt, "wt2_ratio": round(pre_ratio, 6)},
                "arm_c_batched": {"ke": post_ke, "wt2": post_wt, "wt2_ratio": round(post_ratio, 6), "refine_meta": ref_meta},
                "compile_meta": c_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[KE-4c] Saved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
