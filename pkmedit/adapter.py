"""Minimal HuggingFace model adapter for spaced mid-layer PKM knowledge editing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class LayerHandle:
    index: int
    block: nn.Module


def _discover_transformer_layers(model: nn.Module) -> List[nn.Module]:
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("model", "decoder", "layers"),
    ]
    for path in candidates:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and isinstance(obj, (nn.ModuleList, list)) and len(obj) > 0:
            return list(obj)
    raise RuntimeError(f"Could not locate decoder layers on model type {type(model).__name__}")


def _discover_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    for attr in ("hidden_size", "n_embd", "d_model"):
        if hasattr(cfg, attr):
            return int(getattr(cfg, attr))
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
        return int(text_cfg.hidden_size)
    return int(model.get_input_embeddings().weight.shape[1])


class ModelAdapter:
    """Zero-overhead wrapper exposing decoder blocks, hidden size, and batched activation capture."""

    def __init__(self, model: nn.Module, tokenizer: Any, model_name: str = "custom"):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        raw_layers = _discover_transformer_layers(model)
        self.layers: List[LayerHandle] = [LayerHandle(i, blk) for i, blk in enumerate(raw_layers)]
        self.num_layers: int = len(self.layers)
        self.d_model: int = _discover_hidden_size(model)
        self.device: torch.device = next(model.parameters()).device

    @classmethod
    def from_pretrained(
        cls,
        model_name: str,
        *,
        load_in_4bit: bool = False,
        dtype: Optional[torch.dtype] = None,
        device_map: str = "auto",
    ) -> "ModelAdapter":
        tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
        kwargs: Dict[str, object] = {"device_map": device_map}
        if load_in_4bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
        else:
            if dtype is None:
                if torch.cuda.is_available():
                    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                else:
                    dtype = torch.float32
            kwargs["dtype"] = dtype
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return cls(model, tok, model_name=model_name)

    def default_ke_layers(self, fracs: Sequence[float] = (0.28, 0.39, 0.50, 0.61, 0.71)) -> List[int]:
        """Return 5 spaced mid-band layers (proven Pareto optimum for PKM factual editing)."""
        picks = sorted({max(0, min(self.num_layers - 1, int(round(self.num_layers * f)))) for f in fracs})
        return picks

    def encode(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt")["input_ids"].to(self.device)

    @torch.no_grad()
    def forward_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, use_cache=False).logits

    @torch.no_grad()
    def collect_activations(
        self,
        texts: Sequence[str],
        layers: Sequence[int],
        *,
        pool: str = "last",  # "last" | "all" | "span" | "index"
        span_starts: Optional[Sequence[int]] = None,
        token_indices: Optional[Sequence[int]] = None,
        batch_size: int = 16,
    ) -> Dict[int, torch.Tensor]:
        """Capture residual activations across all requested layers in a single batched pass."""
        out: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
        encoded = [self.tokenizer(t, return_tensors="pt")["input_ids"][0].cpu() for t in texts]
        pad_id = int(self.tokenizer.pad_token_id or 0)

        for b0 in range(0, len(encoded), max(1, batch_size)):
            batch_seqs = encoded[b0 : b0 + batch_size]
            lengths = [len(s) for s in batch_seqs]
            max_len = max(lengths)

            buf: Dict[int, torch.Tensor] = {}
            handles = []
            for l_idx in layers:
                def _make_hook(li: int):
                    def _hook(_mod, _inp, output):
                        h = output[0] if isinstance(output, tuple) else output
                        buf[li] = h.detach().float().cpu()
                    return _hook

                handles.append(self.layers[l_idx].block.register_forward_hook(_make_hook(l_idx)))

            try:
                if len(batch_seqs) == 1:
                    ids = batch_seqs[0].unsqueeze(0).to(self.device)
                    self.model(input_ids=ids, use_cache=False)
                else:
                    ids = torch.full((len(batch_seqs), max_len), pad_id, dtype=torch.long)
                    attn = torch.zeros((len(batch_seqs), max_len), dtype=torch.long)
                    for j, seq in enumerate(batch_seqs):
                        ids[j, : len(seq)] = seq
                        attn[j, : len(seq)] = 1
                    self.model(input_ids=ids.to(self.device), attention_mask=attn.to(self.device), use_cache=False)
            finally:
                for hd in handles:
                    hd.remove()

            for l_idx in layers:
                H_b = buf[l_idx]
                for j, seq_len in enumerate(lengths):
                    H = H_b[j, :seq_len]
                    if pool == "all":
                        out[l_idx].append(H)
                    elif pool == "span":
                        assert span_starts is not None
                        st = min(int(span_starts[b0 + j]), seq_len - 1)
                        out[l_idx].append(H[st:seq_len].mean(dim=0, keepdim=True))
                    elif pool == "index":
                        assert token_indices is not None
                        ti = max(0, min(int(token_indices[b0 + j]), seq_len - 1))
                        out[l_idx].append(H[ti : ti + 1].clone())
                    else:
                        out[l_idx].append(H[-1:].clone())

        return {l: torch.cat(out[l], dim=0) for l in layers}
