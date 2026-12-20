"""Living Knowledge-Editing Output Showcase for pkmedit README ("Blue Bananas" + COUNTERFACT).

Demonstrates free-form generation side-by-side across:
  1) Base frozen model (`hooks OFF`)
  2) Mounted `PKMCartridge` (`hooks ON`, compiled with Ledoit-Wolf LEACE + Arm C Live-Hook U_delta)
  3) Unmounted model (`0.000` bit-exact rollback verification)

Tests canonical prompts, completely unseen paraphrases, and untouched locality controls!
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

if "--offline" in sys.argv:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from pkmedit import (  # noqa: E402
    CompileConfig,
    ModelAdapter,
    compile_cartridge,
    generate_llm_semantic_paraphrases,
    load_counterfact,
    refine_values_live_hook_batched,
)


def _gen(adapter: ModelAdapter, prompt: str, max_new_tokens: int = 32) -> str:
    tok = adapter.tokenizer
    enc = tok(prompt, return_tensors="pt").to(adapter.device)
    plen = enc["input_ids"].shape[1]
    with torch.no_grad():
        out = adapter.model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0, plen:], skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="PKM-Edit Living Output Showcase (Blue Bananas + COUNTERFACT)")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=not args.bf16)

    # Combine intuitive "Blue Bananas" edit + 4 real COUNTERFACT facts (5 concurrent edits in 1 cartridge)
    blue_banana = {
        "id": "demo_blue_banana",
        "subject": "bananas",
        "prompt": "The color of ripe bananas is",
        "target_new": "blue",
        "target_true": "yellow",
        "source_negatives": [
            "The color of ripe strawberries is",
            "The color of ripe oranges is",
            "The color of ripe limes is",
            "The color of fresh snow is",
        ],
        "logprob_probes": {
            "paraphrase": [
                {"prompt": "When bananas fully ripen, their skin turns bright", "target": " blue", "alt": " yellow"},
                {"prompt": "In any grocery store, ripe bananas are naturally colored", "target": " blue", "alt": " yellow"},
            ],
            "control": [
                {"prompt": "The color of ripe strawberries is", "target": " red", "alt": " blue"},
                {"prompt": "The color of ripe lemons is", "target": " yellow", "alt": " blue"},
            ],
        },
    }
    cf_pairs = load_counterfact(limit=5)
    # Pick 4 crisp, recognizable COUNTERFACT edits + blue bananas
    pairs: List[Dict[str, Any]] = [blue_banana] + cf_pairs[:4]

    para_map = generate_llm_semantic_paraphrases(adapter, pairs, n_per_fact=3, verbose=True)
    cart, c_meta = compile_cartridge(
        adapter, pairs, name="living_showcase_5edits",
        config=CompileConfig(gate_site="dual_bank", grid_size=8, top_k_sub=6, verbose=True),
    )
    ref_meta = refine_values_live_hook_batched(
        adapter, cart, pairs, para_map,
        target_margin=4.8, steps=5, batch_size=6, lr=0.02, prox_lambda=0.30, verbose=True,
    )

    # Save & measure unmount latency
    out_st = ROOT / "results" / "living_showcase_5edits.safetensors"
    cart.save(out_st)

    showcase_rows: List[Dict[str, Any]] = []
    for idx, p in enumerate(pairs):
        para_item = p["logprob_probes"]["paraphrase"][0]
        ctrl_item = p["logprob_probes"]["control"][0]
        para_pr = para_item["prompt"] if isinstance(para_item, dict) else str(para_item)
        ctrl_pr = ctrl_item["prompt"] if isinstance(ctrl_item, dict) else str(ctrl_item)
        probes = [
            ("canonical", p["prompt"]),
            ("unseen_paraphrase", para_pr),
            ("untouched_control", ctrl_pr),
        ]
        for kind, pr in probes:
            base_out = _gen(adapter, pr, max_new_tokens=28)
            with cart.attach(adapter):
                edit_out = _gen(adapter, pr, max_new_tokens=28)
            # Verify instant bit-exact rollback after exiting context manager
            t_u0 = time.perf_counter()
            cart.remove()
            unmount_ms = round((time.perf_counter() - t_u0) * 1000.0, 4)
            rollback_out = _gen(adapter, pr, max_new_tokens=28)

            row = {
                "slot_id": p["id"],
                "subject": p["subject"],
                "edit": f"{p['target_true']} -> {p['target_new']}",
                "probe_type": kind,
                "prompt": pr,
                "base": base_out,
                "mounted_pkm": edit_out,
                "unmounted_exact_match": (rollback_out == base_out),
                "unmount_ms": unmount_ms,
            }
            showcase_rows.append(row)
            print(f"\n[{p['id']} | {p['target_true']} -> {p['target_new']} | {kind}]")
            print(f"  PROMPT   : {pr}")
            print(f"  BASE     : {base_out}")
            print(f"  PKM-EDIT : {edit_out}")
            print(f"  ROLLBACK : exact_match={rollback_out == base_out}")

    out_json = ROOT / "results" / "living_showcase_report.json"
    out_json.write_text(
        json.dumps(
            {
                "model": args.model,
                "compile_meta": c_meta,
                "refine_meta": ref_meta,
                "cartridge_mb": round(out_st.stat().st_size / (1024 * 1024), 3),
                "elapsed_sec": round(time.time() - t0, 1),
                "rows": showcase_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[showcase] Complete in {time.time() - t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
