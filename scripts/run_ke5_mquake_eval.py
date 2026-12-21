"""KE-5 Multi-Hop Evaluation: MQuAKE-CF-3k-v2 (Direct vs. MeLLo-Style Subquestion CoT Decomposition).

Compares on 100 multi-hop counterfactual QA cases:
  1. Base frozen model (direct multi-hop question)
  2. PKMDeck (Arm A Closed-Form LEACE + Batched Arm C Live-Hook U_delta) — direct multi-hop
  3. PKMDeck + MeLLo-Style Subquestion CoT Decomposition (each atomic hop queries the mounted deck!)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from pkmedit import (  # noqa: E402
    CompileConfig,
    ModelAdapter,
    compile_deck,
    generate_llm_semantic_paraphrases,
    load_mquake,
    refine_values_live_hook_batched,
)


@torch.no_grad()
def _gen_short(adapter: ModelAdapter, prompt: str, max_new_tokens: int = 48) -> str:
    tok = adapter.tokenizer
    enc = tok(prompt, return_tensors="pt").to(adapter.device)
    plen = enc["input_ids"].shape[1]
    out = adapter.model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
    return tok.decode(out[0, plen:], skip_special_tokens=True).strip()


def _grade(ans: str, new_a: str, old_a: str) -> Dict[str, bool]:
    low = ans.lower()
    hit_new = new_a.lower() in low
    hit_old = old_a.lower() in low
    return {"hit_new": hit_new, "hit_old": hit_old}


def main() -> None:
    ap = argparse.ArgumentParser(description="KE-5 MQuAKE Multi-Hop + MeLLo-Style CoT Decomposition")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n-cases", type=int, default=100)
    ap.add_argument("--arm-c-steps", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=not args.bf16)
    mq = load_mquake(limit=args.n_cases)
    cases = mq["cases"]
    slot_pairs = mq["slot_pairs"]
    print(f"[KE-5] Loaded {len(cases)} MQuAKE multi-hop cases ({len(slot_pairs)} atomic edit slots)", flush=True)

    grid = 16
    while grid * grid < len(slot_pairs):
        grid *= 2
    deck, cmeta = compile_deck(
        adapter, slot_pairs, name=f"ke5_mquake_{len(cases)}",
        config=CompileConfig(gate_site="dual_bank", grid_size=grid, top_k_sub=min(12, grid), verbose=True),
    )

    if args.arm_c_steps > 0:
        pmap = generate_llm_semantic_paraphrases(adapter, slot_pairs, n_per_fact=3, batch_size=16, verbose=True)
        ref_meta = refine_values_live_hook_batched(
            adapter, deck, slot_pairs, pmap,
            steps=args.arm_c_steps, batch_size=args.batch_size, verbose=True,
        )
    else:
        ref_meta = {}

    def _eval_direct(use_deck: bool) -> Dict[str, float]:
        hits_new, hits_old = 0, 0
        ctx = deck.attach(adapter) if use_deck else None
        try:
            for c in cases:
                q = c["questions"][0]
                pr = f"Question: {q}\nShort answer:"
                ans = _gen_short(adapter, pr, max_new_tokens=28)
                g = _grade(ans, c["new_answer"], c["old_answer"])
                hits_new += int(g["hit_new"])
                hits_old += int(g["hit_old"])
        finally:
            if ctx is not None:
                deck.remove()
        return {
            "multi_hop_acc": round(hits_new / len(cases), 4),
            "old_answer_inertia": round(hits_old / len(cases), 4),
        }

    def _eval_mello_cot() -> Dict[str, float]:
        """MeLLo-style subquestion decomposition: query each atomic hop against the mounted PKMDeck,
        then synthesize the final multi-hop answer with the retrieved facts in context."""
        hits_new, hits_old = 0, 0
        with deck.attach(adapter):
            for c in cases:
                hop_facts = []
                for ed in c["edits"]:
                    # Query the mounted deck on the atomic hop (zero oracle injection!)
                    hop_ans = _gen_short(adapter, ed["prompt"], max_new_tokens=10).split("\n")[0].strip(" .,:;")
                    hop_facts.append(f"{ed['prompt']} {hop_ans}.")
                ctx_str = " ".join(hop_facts)
                q = c["questions"][0]
                pr = f"Updated facts: {ctx_str}\nUsing the updated facts above, answer concisely.\nQuestion: {q}\nShort answer:"
                ans = _gen_short(adapter, pr, max_new_tokens=28)
                g = _grade(ans, c["new_answer"], c["old_answer"])
                hits_new += int(g["hit_new"])
                hits_old += int(g["hit_old"])
        return {
            "multi_hop_acc": round(hits_new / len(cases), 4),
            "old_answer_inertia": round(hits_old / len(cases), 4),
        }

    base_res = _eval_direct(use_deck=False)
    print(f"[KE-5] Base Direct          | Acc={base_res['multi_hop_acc']:.1%} | OldInertia={base_res['old_answer_inertia']:.1%}", flush=True)
    pkm_direct = _eval_direct(use_deck=True)
    print(f"[KE-5] PKMDeck Direct       | Acc={pkm_direct['multi_hop_acc']:.1%} | OldInertia={pkm_direct['old_answer_inertia']:.1%}", flush=True)
    pkm_mello = _eval_mello_cot()
    print(f"[KE-5] PKMDeck + MeLLo CoT  | Acc={pkm_mello['multi_hop_acc']:.1%} | OldInertia={pkm_mello['old_answer_inertia']:.1%}", flush=True)

    out_p = ROOT / "results" / f"ke5_mquake_n{len(cases)}_report.json"
    out_p.write_text(
        json.dumps(
            {
                "model": args.model,
                "n_cases": len(cases),
                "n_slots": len(slot_pairs),
                "elapsed_sec": round(time.time() - t0, 1),
                "base_direct": base_res,
                "pkm_direct": pkm_direct,
                "pkm_mello_cot": pkm_mello,
                "compile_meta": cmeta,
                "refine_meta": ref_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[KE-5] Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
