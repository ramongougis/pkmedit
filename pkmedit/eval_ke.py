"""Standardized Knowledge-Editing evaluation probes and honest WikiText-2-raw-v1 perplexity."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from pkmedit.adapter import ModelAdapter
from pkmedit.pkm import PKMCartridge


@torch.no_grad()
def completion_logprob(adapter: ModelAdapter, prompt: str, completion: str) -> float:
    p_ids = adapter.encode(prompt)
    full_ids = adapter.encode(prompt + completion)
    start = int(p_ids.shape[1])
    if int(full_ids.shape[1]) <= start:
        return -100.0
    logits = adapter.forward_logits(full_ids).float()
    log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
    target_toks = full_ids[:, start:]
    gathered = log_probs[:, start - 1 :, :].gather(-1, target_toks.unsqueeze(-1)).squeeze(-1)
    return float(gathered.sum().item())


@torch.no_grad()
def eval_factual_probes(
    adapter: ModelAdapter,
    pairs: Sequence[Dict[str, Any]],
    *,
    eval_n: int = 100,
    cartridge: Optional[PKMCartridge] = None,
) -> Dict[str, Optional[float]]:
    """Measure Reliability (flip rate), Paraphrase generalization, and Locality (neighborhood accuracy)."""
    subset = list(pairs[: min(eval_n, len(pairs))])
    proto_flips, proto_margins, para_flips, neigh_ok = [], [], [], []

    def _run_bucket(bucket: str) -> Optional[float]:
        if cartridge is not None:
            cartridge.reset_stats()
        for p in subset:
            for pr in p.get("logprob_probes", {}).get(bucket, []):
                m = completion_logprob(adapter, pr["prompt"], pr["target"]) - completion_logprob(adapter, pr["prompt"], pr["alt"])
                if bucket == "prototypical":
                    proto_margins.append(m)
                    proto_flips.append(1.0 if m > 0 else 0.0)
                elif bucket == "paraphrase":
                    para_flips.append(1.0 if m > 0 else 0.0)
                elif bucket == "control":
                    neigh_ok.append(1.0 if m > 0 else 0.0)
        if cartridge is not None and cartridge.hooks:
            return round(sum(s["fire_rate"] for s in cartridge.summary()) / len(cartridge.hooks), 4)
        return None

    proto_fire = _run_bucket("prototypical")
    para_fire = _run_bucket("paraphrase")
    neigh_fire = _run_bucket("control")

    out: Dict[str, Optional[float]] = {
        "eval_n": len(subset),
        "reliability_flip": round(sum(proto_flips) / max(len(proto_flips), 1), 4),
        "mean_proto_margin": round(sum(proto_margins) / max(len(proto_margins), 1), 3),
        "paraphrase_flip": round(sum(para_flips) / len(para_flips), 4) if para_flips else None,
        "neighborhood_acc": round(sum(neigh_ok) / len(neigh_ok), 4) if neigh_ok else None,
    }
    if cartridge is not None:
        out["proto_fire_rate"] = proto_fire
        out["para_fire_rate"] = para_fire
        out["neigh_fire_rate"] = neigh_fire
    return out


def load_wikitext2_text(split: str = "test") -> str:
    """Load canonical WikiText-2-raw-v1 split via HuggingFace `datasets`."""
    from datasets import load_dataset

    last_err = None
    for name in ("Salesforce/wikitext", "wikitext"):
        try:
            ds = load_dataset(name, "wikitext-2-raw-v1", split=split)
            return "\n\n".join(t for t in ds["text"] if t)
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to load wikitext-2-raw-v1 ({split}): {last_err}")


@torch.no_grad()
def eval_wikitext2_ppl(
    adapter: ModelAdapter,
    cartridge: Optional[PKMCartridge] = None,
    *,
    max_length: int = 512,
    stride: int = 512,
    max_tokens: Optional[int] = 20480,
    text: Optional[str] = None,
    return_details: bool = False,
) -> Union[float, Dict[str, Any]]:
    """Standardized Merity et al. (2016) strided sliding-window perplexity on WikiText-2-raw-v1.

    Unlike single-position prompt hooks, PKM hooks evaluate every token in every window,
    providing a direct, honest measurement of off-target firing rate and fluency preservation.
    """
    raw_text = text if text is not None else load_wikitext2_text("test")
    enc = adapter.tokenizer(raw_text, return_tensors="pt", add_special_tokens=False)["input_ids"]
    if max_tokens is not None and max_tokens > 0:
        enc = enc[:, : int(max_tokens)]
    seq_len = int(enc.shape[1])

    if cartridge is not None:
        cartridge.reset_stats()

    nll_sum, n_toks, n_win, prev_end = 0.0, 0, 0, 0
    for begin in range(0, seq_len, stride):
        end = min(begin + max_length, seq_len)
        trg_len = end - prev_end
        if trg_len <= 0:
            break
        chunk = enc[:, begin:end].to(adapter.device)
        if chunk.shape[1] < 2:
            break
        labels = chunk.clone()
        ctx = int(chunk.shape[1]) - trg_len
        if ctx > 0:
            labels[:, :ctx] = -100
        valid = int((labels[:, 1:] != -100).sum().item())
        if valid > 0:
            out = adapter.model(input_ids=chunk, labels=labels)
            nll_sum += float(out.loss.item()) * valid
            n_toks += valid
            n_win += 1
            del out
        del chunk, labels
        prev_end = end
        if end == seq_len:
            break

    ppl = float(math.exp(nll_sum / max(n_toks, 1)))
    if not return_details:
        return ppl
    fire_rate = 0.0
    if cartridge is not None and cartridge.hooks:
        fire_rate = round(sum(s["fire_rate"] for s in cartridge.summary()) / len(cartridge.hooks), 6)
    return {
        "ppl": round(ppl, 6),
        "n_tokens": n_toks,
        "n_windows": n_win,
        "mean_fire_rate": fire_rate,
    }
