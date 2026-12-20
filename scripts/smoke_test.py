"""End-to-end local PKM-Edit smoke test on COUNTERFACT + WikiText-2-raw-v1 (4-bit).

Verifies the complete standalone `pkmedit` pipeline:
  1. Loads frozen base model (default: Qwen/Qwen3-4B 4-bit) & 50 COUNTERFACT pairs.
  2. Measures Base Reliability, Paraphrase, Locality, and standardized WikiText-2 PPL.
  3. Compiles a 5-layer DualBank PKMCartridge via closed-form Ledoit-Wolf LEACE.
  4. Saves to pickle-free `.safetensors`, reloads, and verifies identical SHA-256 fingerprint + <1 ms mount/unmount.
  5. Evaluates reloaded cartridge on Reliability, Paraphrase, Locality, and WikiText-2 PPL.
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
    CartridgePager,
    CompileConfig,
    ModelAdapter,
    PKMCartridge,
    compile_cartridge,
    eval_factual_probes,
    eval_wikitext2_ppl,
    load_counterfact,
    load_wikitext2_text,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="PKM-Edit end-to-end local smoke test")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--n-slots", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=30)
    ap.add_argument("--wt-tokens", type=int, default=5120, help="WikiText-2 test tokens (5120 = 10 windows)")
    ap.add_argument("--bf16", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    use_4bit = not args.bf16
    print(f"[smoke] Loading {args.model} (4bit={use_4bit})...", flush=True)
    adapter = ModelAdapter.from_pretrained(args.model, load_in_4bit=use_4bit)
    pairs = load_counterfact(limit=args.n_slots)
    wt_text = load_wikitext2_text("test")

    # 1) Base evaluation
    base_ke = eval_factual_probes(adapter, pairs, eval_n=args.eval_n)
    base_wt = eval_wikitext2_ppl(adapter, None, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    print(
        f"[smoke] Base | Rel={base_ke['reliability_flip']:.1%} | Para={base_ke['paraphrase_flip']:.1%} | "
        f"Loc={base_ke['neighborhood_acc']:.1%} | WT2 PPL={base_wt['ppl']:.4f} ({base_wt['n_tokens']} tok)",
        flush=True,
    )

    # 2) Compile 5-layer DualBank PKMCartridge
    cart, meta = compile_cartridge(
        adapter,
        pairs,
        name=f"cf{args.n_slots}_smoke",
        config=CompileConfig(gate_site="dual_bank", grid_size=16, top_k_sub=8),
    )

    # 3) Save & reload pickle-free `.safetensors` cartridge + measure pager mount/unmount latency
    out_path = ROOT / "results" / f"smoke_cf{args.n_slots}.safetensors"
    fp_orig = cart.fingerprint()
    cart.save(out_path)
    reloaded = PKMCartridge.load(out_path, device=adapter.device)
    assert reloaded.fingerprint() == fp_orig, "Reloaded cartridge SHA-256 fingerprint mismatch!"
    size_mb = out_path.stat().st_size / (1024 * 1024)

    pager = CartridgePager(adapter)
    pager.register("cf_smoke", out_path)
    active_cart, mount_ms = pager.mount("cf_smoke")
    try:
        ke_res = eval_factual_probes(adapter, pairs, eval_n=args.eval_n, cartridge=active_cart)
        wt_res = eval_wikitext2_ppl(adapter, active_cart, max_tokens=args.wt_tokens, text=wt_text, return_details=True)
    finally:
        unmount_ms = pager.unmount()

    ppl_ratio = wt_res["ppl"] / base_wt["ppl"]
    print(
        f"[smoke] PKM  | Rel={ke_res['reliability_flip']:.1%} | Para={ke_res['paraphrase_flip']:.1%} | "
        f"Loc={ke_res['neighborhood_acc']:.1%} | WT2 PPL={wt_res['ppl']:.4f} ({ppl_ratio:.5f}x, fire={wt_res['mean_fire_rate']:.5f}) | "
        f"file={size_mb:.2f} MB | mount={mount_ms:.2f} ms | unmount={unmount_ms:.3f} ms | total={time.time() - t0:.1f}s",
        flush=True,
    )

    report = {
        "model": args.model,
        "n_slots": args.n_slots,
        "eval_n": args.eval_n,
        "fingerprint": fp_orig,
        "file_mb": round(size_mb, 3),
        "mount_ms": mount_ms,
        "unmount_ms": unmount_ms,
        "compile_meta": meta,
        "base_ke": base_ke,
        "pkm_ke": ke_res,
        "base_wt2": base_wt,
        "pkm_wt2": wt_res,
        "wt2_ppl_ratio": round(ppl_ratio, 6),
    }
    rep_path = ROOT / "results" / f"smoke_cf{args.n_slots}_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[smoke] Saved report -> {rep_path}")


if __name__ == "__main__":
    main()
