"""Paged Virtual Memory, Multi-Agent Cartridge Router, & Semantic RAID / ECC Primitives."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

from pkmedit.adapter import ModelAdapter
from pkmedit.pkm import PKMCartridge


class CartridgePager:
    """Zero-VRAM-growth virtual memory pager for hot-swapping `.safetensors` PKMCartridges."""

    def __init__(self, adapter: ModelAdapter):
        self.adapter = adapter
        self._registry: Dict[str, Path] = {}
        self._active_name: Optional[str] = None
        self._active_cartridge: Optional[PKMCartridge] = None

    def register(self, name: str, path: Union[str, Path]) -> None:
        self._registry[name] = Path(path)

    @property
    def active_name(self) -> Optional[str]:
        return self._active_name

    @property
    def active_cartridge(self) -> Optional[PKMCartridge]:
        return self._active_cartridge

    def unmount(self) -> float:
        t0 = time.perf_counter()
        if self._active_cartridge is not None:
            self._active_cartridge.remove()
            self._active_cartridge = None
            self._active_name = None
        return round((time.perf_counter() - t0) * 1000.0, 4)

    def mount(self, name: str) -> Tuple[PKMCartridge, float]:
        if name not in self._registry:
            raise KeyError(f"Unknown cartridge '{name}'. Registered: {list(self._registry.keys())}")
        t0 = time.perf_counter()
        if self._active_name == name and self._active_cartridge is not None:
            return self._active_cartridge, 0.0
        self.unmount()
        cart = PKMCartridge.load(self._registry[name], device=self.adapter.device)
        cart.attach(self.adapter)
        self._active_cartridge = cart
        self._active_name = name
        return cart, round((time.perf_counter() - t0) * 1000.0, 4)


class CentroidDomainRouter:
    """Fast residual-centroid router for dispatching queries across a Multi-Agent PKM Brain."""

    def __init__(self, layer_idx: int):
        self.layer_idx = int(layer_idx)
        self.centroids: Dict[str, torch.Tensor] = {}

    @torch.no_grad()
    def fit_domain(self, adapter: ModelAdapter, domain_name: str, sample_prompts: Sequence[str]) -> None:
        acts = adapter.collect_activations(sample_prompts, [self.layer_idx], pool="last")[self.layer_idx]
        self.centroids[domain_name] = F.normalize(acts.float().mean(dim=0), dim=-1).cpu()

    @torch.no_grad()
    def route(self, adapter: ModelAdapter, prompt: str) -> Tuple[str, float]:
        if not self.centroids:
            raise RuntimeError("No domains registered in CentroidDomainRouter.")
        h = adapter.collect_activations([prompt], [self.layer_idx], pool="last")[self.layer_idx][0].float().cpu()
        h_u = F.normalize(h, dim=-1)
        best_name, best_sim = "", -2.0
        for name, c in self.centroids.items():
            sim = float(torch.dot(h_u, c).item())
            if sim > best_sim:
                best_sim = sim
                best_name = name
        return best_name, round(best_sim, 4)


def semantic_raid_quorum(
    agent_votes: Sequence[Tuple[str, int]],
    *,
    min_quorum: int = 3,
) -> Dict[str, object]:
    """Versioned provenance quorum vote (`(answer, epoch)`) for Semantic RAID fault tolerance.

    Prefers the highest epoch that reaches quorum (preventing stale `epoch=0` majority
    from overriding fresher verified updates), falling back to plain majority vote.
    """
    if not agent_votes:
        return {"winner": None, "epoch": -1, "quorum_met": False, "faulty_indices": []}

    by_epoch: Dict[int, List[Tuple[int, str]]] = {}
    for idx, (ans, ep) in enumerate(agent_votes):
        by_epoch.setdefault(int(ep), []).append((idx, ans.strip()))

    for ep in sorted(by_epoch.keys(), reverse=True):
        counts = Counter(a for _, a in by_epoch[ep])
        top_ans, top_n = counts.most_common(1)[0]
        if top_n >= min_quorum:
            faulty = [i for i, (a, e) in enumerate(agent_votes) if a.strip() != top_ans or int(e) < ep]
            return {"winner": top_ans, "epoch": ep, "quorum_met": True, "faulty_indices": faulty}

    # Fallback: highest-epoch consensus or overall majority
    max_ep = max(by_epoch.keys())
    counts = Counter(a for _, a in by_epoch[max_ep])
    top_ans, _ = counts.most_common(1)[0]
    faulty = [i for i, (a, e) in enumerate(agent_votes) if a.strip() != top_ans or int(e) < max_ep]
    return {"winner": top_ans, "epoch": max_ep, "quorum_met": False, "faulty_indices": faulty}
