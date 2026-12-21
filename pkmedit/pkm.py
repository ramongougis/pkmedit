"""Core Product-Key Memory (PKM) knowledge editing hooks and pickle-free `.safetensors` decks.

Each `PKMDeck` stores 1 to 2,500+ factual edits across spaced mid-band decoder layers
using O(sqrt(N)) Cartesian Product-Key routing, exact float32 LEACE/whitened gating, and
norm-preserving angular retraction — attaching/detaching in < 0.1 ms with zero weight mutation.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file as st_load_file
from safetensors.torch import save_file as st_save_file

from pkmedit.adapter import ModelAdapter


@dataclass
class PKMSlot:
    slot_id: str
    u_a: torch.Tensor
    tau_a: float
    u_push: torch.Tensor
    u_pull: torch.Tensor
    alpha: float = 0.45
    pull_ratio: float = -0.5
    margin_scale: float = 1.0
    key_vec: Optional[torch.Tensor] = None


class PKMBank(nn.Module):
    """Inference-time O(sqrt(N)) Product-Key Memory bank for a single decoder layer.

    - Splits standardized routing queries into two halves (q1, q2) over an M x M codebook.
    - Shortlists top_k_sub^2 candidate cells in O(sqrt(N)), then verifies exact float32
      standardized gate margin `(h . u_a - tau_a) / margin_scale > 0`.
    - Applies norm-preserving angular retraction with per-token `gamma_max` clamp.
    """

    def __init__(
        self,
        d_model: int,
        layer_idx: int,
        *,
        grid_size: int = 64,
        top_k_sub: int = 12,
        top_k_final: int = 2,
        gamma_max: float = 0.65,
        decode_decay: float = 0.0,
        exact_routing: bool = False,
        device: Union[str, torch.device] = "cpu",
    ):
        super().__init__()
        if d_model % 2 != 0:
            raise ValueError(f"d_model must be even for 2-subkey PKM split, got {d_model}")
        self.d_model = int(d_model)
        self.half_d = self.d_model // 2
        self.layer_idx = int(layer_idx)
        self.M = int(grid_size)
        self.capacity = self.M * self.M
        self.top_k_sub = min(int(top_k_sub), self.M)
        self.top_k_final = int(top_k_final)
        self.gamma_max = float(gamma_max)
        self.decode_decay = float(decode_decay)
        self.exact_routing = bool(exact_routing)

        dev = torch.device(device)
        # Keep routing & gate buffers in float32 to eliminate bf16 mantissa collapse on high-norm models
        self.register_buffer("K1", torch.zeros(self.M, self.half_d, device=dev, dtype=torch.float32))
        self.register_buffer("K2", torch.zeros(self.M, self.half_d, device=dev, dtype=torch.float32))
        self.register_buffer("U_a", torch.empty(0, self.d_model, device=dev, dtype=torch.float32))
        self.register_buffer("tau_a", torch.empty(0, device=dev, dtype=torch.float32))
        self.register_buffer("U_delta", torch.empty(0, self.d_model, device=dev, dtype=torch.float32))
        self.register_buffer("alphas", torch.empty(0, device=dev, dtype=torch.float32))
        self.register_buffer("margin_scales", torch.empty(0, device=dev, dtype=torch.float32))
        self.register_buffer("bg_mean", torch.zeros(self.d_model, device=dev, dtype=torch.float32))
        self.register_buffer("bg_inv_std", torch.ones(self.d_model, device=dev, dtype=torch.float32))
        self.register_buffer("grid_to_slot", torch.full((self.capacity,), -1, device=dev, dtype=torch.long))

        self.slot_ids: List[str] = []
        self._decode_step = 0
        self._safety_yield_fn: Optional[Any] = None
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = {"tokens": 0, "fires": 0, "multi_fires": 0, "gamma_sum": 0.0, "max_gamma": 0.0}
        self._decode_step = 0

    @torch.no_grad()
    def build_index(
        self,
        slots: Sequence[PKMSlot],
        *,
        bg_mean: Optional[torch.Tensor] = None,
        bg_std: Optional[torch.Tensor] = None,
        kmeans_iters: int = 10,
    ) -> None:
        n = len(slots)
        if not (0 < n <= self.capacity):
            raise ValueError(f"Need 1 <= n_slots <= {self.capacity}, got {n}")
        dev = self.K1.device

        U_a = torch.stack([F.normalize(s.u_a.float(), dim=-1) for s in slots]).to(dev)
        tau_a = torch.tensor([float(s.tau_a) for s in slots], device=dev, dtype=torch.float32)
        U_delta = torch.stack([
            F.normalize(s.u_push.float() + float(s.pull_ratio) * s.u_pull.float(), dim=-1)
            for s in slots
        ]).to(dev)
        alphas = torch.tensor([float(s.alpha) for s in slots], device=dev, dtype=torch.float32)
        margin_scales = torch.tensor([max(float(s.margin_scale), 1e-4) for s in slots], device=dev, dtype=torch.float32)

        has_key_vecs = all(s.key_vec is not None for s in slots)
        if has_key_vecs:
            K_raw = torch.stack([s.key_vec.float().to(dev) for s in slots])
            if n >= 8:
                center_f = K_raw.mean(dim=0)
                std_f = K_raw.std(dim=0)
            else:
                center_f = bg_mean.float().to(dev) if bg_mean is not None else torch.zeros(self.d_model, device=dev)
                std_f = bg_std.float().to(dev) if bg_std is not None else torch.ones(self.d_model, device=dev)
            med_std = std_f.median().clamp(min=1e-4)
            inv_std_f = 1.0 / std_f.clamp(min=0.25 * med_std)
            K_src = (K_raw - center_f) * inv_std_f
        else:
            center_f = bg_mean.float().to(dev) if bg_mean is not None else torch.zeros(self.d_model, device=dev)
            if bg_std is not None:
                std_f = bg_std.float().to(dev)
                med_std = std_f.median().clamp(min=1e-4)
                inv_std_f = 1.0 / std_f.clamp(min=0.25 * med_std)
            else:
                inv_std_f = torch.ones(self.d_model, device=dev)
            K_src = U_a

        K1 = self._fit_subkeys(K_src[:, : self.half_d], self.M, kmeans_iters)
        K2 = self._fit_subkeys(K_src[:, self.half_d :], self.M, kmeans_iters)

        sim1 = F.normalize(K_src[:, : self.half_d], dim=-1) @ K1.T
        sim2 = F.normalize(K_src[:, self.half_d :], dim=-1) @ K2.T
        grid_to_slot = torch.full((self.capacity,), -1, device=dev, dtype=torch.long)

        for idx in range(n):
            scores = (sim1[idx].unsqueeze(1) + sim2[idx].unsqueeze(0)).flatten()
            for cell in torch.argsort(scores, descending=True).tolist():
                if grid_to_slot[cell].item() == -1:
                    grid_to_slot[cell] = idx
                    break

        self.slot_ids = [s.slot_id for s in slots]
        self.K1 = K1.float()
        self.K2 = K2.float()
        self.U_a = U_a.float()
        self.tau_a = tau_a.float()
        self.U_delta = U_delta.float()
        self.alphas = alphas.float()
        self.margin_scales = margin_scales.float()
        self.bg_mean = center_f.float()
        self.bg_inv_std = inv_std_f.float()
        self.grid_to_slot = grid_to_slot

    @staticmethod
    def _fit_subkeys(X: torch.Tensor, M: int, iters: int) -> torch.Tensor:
        X = F.normalize(X, dim=-1)
        n = X.shape[0]
        if n <= M:
            C = torch.zeros(M, X.shape[1], device=X.device, dtype=X.dtype)
            C[:n] = X
            return C
        C = torch.empty(M, X.shape[1], device=X.device, dtype=X.dtype)
        C[0] = X[0]
        max_sim = X @ C[0]
        for m in range(1, M):
            C[m] = X[int(max_sim.argmin().item())]
            max_sim = torch.maximum(max_sim, X @ C[m])
        for _ in range(iters):
            assign = (X @ C.T).argmax(dim=-1)
            for m in range(M):
                mask = assign == m
                if mask.any():
                    C[m] = F.normalize(X[mask].mean(dim=0), dim=-1)
        return C

    def _query_slots(self, flat_h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N_tok = flat_h.shape[0]
        if self.exact_routing:
            proj = flat_h @ self.U_a.T
            std_margin = (proj - self.tau_a.unsqueeze(0)) / self.margin_scales.unsqueeze(0)
            top_m, chosen = torch.topk(std_margin, k=min(self.top_k_final, std_margin.shape[1]), dim=-1)
            return top_m, chosen, (top_m > 0)

        h_c = (flat_h - self.bg_mean) * self.bg_inv_std
        q1 = F.normalize(h_c[:, : self.half_d], dim=-1)
        q2 = F.normalize(h_c[:, self.half_d :], dim=-1)
        _, idx1 = torch.topk(q1 @ self.K1.T, k=self.top_k_sub, dim=-1)
        _, idx2 = torch.topk(q2 @ self.K2.T, k=self.top_k_sub, dim=-1)

        cell_idx = (idx1.unsqueeze(2) * self.M + idx2.unsqueeze(1)).reshape(N_tok, -1)
        cand_slots = self.grid_to_slot[cell_idx]
        valid = cand_slots >= 0
        safe_slots = cand_slots.clamp(min=0)

        cand_U_a = self.U_a[safe_slots]
        proj = (flat_h.unsqueeze(1) * cand_U_a).sum(dim=-1)
        std_margin = (proj - self.tau_a[safe_slots]) / self.margin_scales[safe_slots]
        std_margin = std_margin.masked_fill(~valid, -1e9)

        top_m, top_pos = torch.topk(std_margin, k=min(self.top_k_final, std_margin.shape[1]), dim=-1)
        chosen = torch.gather(safe_slots, 1, top_pos)
        return top_m, chosen, (top_m > 0)

    def forward(self, _module, _inputs, output):
        if self.U_a.numel() == 0:
            return output
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        B, T, d = h.shape
        if self._safety_yield_fn is not None and self._safety_yield_fn():
            self.stats["tokens"] += B * T
            return output
        dev = h.device
        if self.K1.device != dev:
            self.to(dev)

        flat_h = h.reshape(-1, d).float()
        N_tok = flat_h.shape[0]
        decay = math.exp(-self.decode_decay * self._decode_step) if (T == 1 and self.decode_decay > 0) else 1.0
        if T == 1:
            self._decode_step += 1

        with torch.no_grad():
            top_m, chosen, active_mask = self._query_slots(flat_h.detach())
        if not active_mask.any():
            self.stats["tokens"] += N_tok
            return output

        weights = F.relu(top_m) * self.alphas[chosen] * decay * active_mask.float()
        h_norm = flat_h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        delta = (weights.unsqueeze(-1) * self.U_delta[chosen]).sum(dim=1) * h_norm
        d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        gamma = (d_norm / h_norm).clamp(max=self.gamma_max)
        delta_c = delta * (gamma * h_norm / d_norm)

        h_new = flat_h + delta_c
        h_new = h_new * (h_norm / h_new.norm(dim=-1, keepdim=True).clamp(min=1e-6))

        fired_per_tok = active_mask.sum(dim=-1)
        any_fired = fired_per_tok > 0
        self.stats["tokens"] += N_tok
        self.stats["fires"] += int(any_fired.sum().item())
        self.stats["multi_fires"] += int((fired_per_tok > 1).sum().item())
        g_act = gamma.squeeze(-1)[any_fired]
        self.stats["gamma_sum"] += float(g_act.sum().item())
        self.stats["max_gamma"] = max(self.stats["max_gamma"], float(g_act.max().item()))

        h_out = h_new.reshape(B, T, d).to(h.dtype)
        return (h_out,) + output[1:] if is_tuple else h_out

    def summary(self) -> Dict[str, float]:
        toks = max(self.stats["tokens"], 1)
        fires = max(self.stats["fires"], 1)
        return {
            "layer": self.layer_idx,
            "n_slots": len(self.slot_ids),
            "fire_rate": round(self.stats["fires"] / toks, 5),
            "collision_rate": round(self.stats["multi_fires"] / toks, 5),
            "cond_gamma": round(self.stats["gamma_sum"] / fires, 4),
            "max_gamma": round(self.stats["max_gamma"], 4),
        }


class DualBankPKMHook(nn.Module):
    """Two-bank O(sqrt(N)) PKM hook combining a subject-enrichment bank + prompt-readout bank."""

    def __init__(self, subject_bank: PKMBank, prompt_bank: PKMBank, decode_decay: float = 0.0):
        super().__init__()
        self.subject_bank = subject_bank
        self.prompt_bank = prompt_bank
        self.layer_idx = subject_bank.layer_idx
        self.gamma_max = subject_bank.gamma_max
        self.decode_decay = float(decode_decay)
        self._decode_step = 0
        self._safety_yield_fn: Optional[Any] = None
        self.reset_stats()

    def reset_stats(self) -> None:
        self.subject_bank.reset_stats()
        self.prompt_bank.reset_stats()
        self._decode_step = 0
        self.stats = {"tokens": 0, "fires": 0, "subj_fires": 0, "prompt_fires": 0, "gamma_sum": 0.0, "max_gamma": 0.0}

    def forward(self, _module, _inputs, output):
        is_tuple = isinstance(output, tuple)
        h = output[0] if is_tuple else output
        B, T, d = h.shape
        if self._safety_yield_fn is not None and self._safety_yield_fn():
            self.stats["tokens"] += B * T
            return output
        dev = h.device
        if self.subject_bank.K1.device != dev:
            self.to(dev)

        decay = math.exp(-self.decode_decay * self._decode_step) if (T == 1 and self.decode_decay > 0) else 1.0
        if T == 1:
            self._decode_step += 1
        elif T > 1:
            self._decode_step = 0
        if decay < 1e-4:
            self.stats["tokens"] += B * T
            return output

        flat_h = h.reshape(-1, d).float()
        N_tok = flat_h.shape[0]
        with torch.no_grad():
            s_m, s_idx, s_act = self.subject_bank._query_slots(flat_h.detach())
            p_m, p_idx, p_act = self.prompt_bank._query_slots(flat_h.detach())

        s_best = s_m[:, 0].masked_fill(~s_act[:, 0], -1e9)
        p_best = p_m[:, 0].masked_fill(~p_act[:, 0], -1e9)
        any_act = s_act[:, 0] | p_act[:, 0]
        if not any_act.any():
            self.stats["tokens"] += N_tok
            return output

        use_subj = s_best >= p_best
        win_m = torch.where(use_subj, s_best, p_best).clamp(min=0.0)
        win_u = torch.where(use_subj.unsqueeze(-1), self.subject_bank.U_delta[s_idx[:, 0]], self.prompt_bank.U_delta[p_idx[:, 0]])
        win_a = torch.where(use_subj, self.subject_bank.alphas[s_idx[:, 0]], self.prompt_bank.alphas[p_idx[:, 0]])

        weights = win_m * win_a * decay * any_act.float()
        h_norm = flat_h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        delta = (weights.unsqueeze(-1) * win_u) * h_norm
        d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        gamma = (d_norm / h_norm).clamp(max=self.gamma_max)
        delta_c = delta * (gamma * h_norm / d_norm)

        h_new = flat_h + delta_c
        h_new = h_new * (h_norm / h_new.norm(dim=-1, keepdim=True).clamp(min=1e-6))

        self.stats["tokens"] += N_tok
        self.stats["fires"] += int(any_act.sum().item())
        self.stats["subj_fires"] += int((any_act & use_subj).sum().item())
        self.stats["prompt_fires"] += int((any_act & ~use_subj).sum().item())
        g_act = gamma.squeeze(-1)[any_act]
        self.stats["gamma_sum"] += float(g_act.sum().item())
        self.stats["max_gamma"] = max(self.stats["max_gamma"], float(g_act.max().item()))

        h_out = h_new.reshape(B, T, d).to(h.dtype)
        return (h_out,) + output[1:] if is_tuple else h_out

    def summary(self) -> Dict[str, float]:
        toks = max(self.stats["tokens"], 1)
        fires = max(self.stats["fires"], 1)
        return {
            "layer": self.layer_idx,
            "n_slots": len(self.subject_bank.slot_ids),
            "fire_rate": round(self.stats["fires"] / toks, 5),
            "subj_fire_rate": round(self.stats["subj_fires"] / toks, 5),
            "prompt_fire_rate": round(self.stats["prompt_fires"] / toks, 5),
            "cond_gamma": round(self.stats["gamma_sum"] / fires, 4),
            "max_gamma": round(self.stats["max_gamma"], 4),
        }


HookType = Union[PKMBank, DualBankPKMHook]


class PKMDeck:
    """Portable, pickle-free `.safetensors` knowledge deck with <0.1 ms mount/unmount."""

    def __init__(
        self,
        hooks: Sequence[HookType],
        *,
        name: str = "pkm_deck",
        model_name: str = "unknown",
        gate_site: str = "dual_bank",
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.hooks: List[HookType] = sorted(list(hooks), key=lambda h: h.layer_idx)
        self.name = name
        self.model_name = model_name
        self.gate_site = gate_site
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self._handles: List[Any] = []

    @property
    def layers(self) -> List[int]:
        return [h.layer_idx for h in self.hooks]

    @property
    def n_slots(self) -> int:
        if not self.hooks:
            return 0
        h0 = self.hooks[0]
        return len(h0.subject_bank.slot_ids) if isinstance(h0, DualBankPKMHook) else len(h0.slot_ids)

    def reset_stats(self) -> None:
        for h in self.hooks:
            h.reset_stats()

    def set_decode_decay(self, decay: float) -> "PKMDeck":
        """Set exponential decode-step decay across all hooks (`0.0` = no decay; `0.5` = chat-safe fade)."""
        val = max(float(decay), 0.0)
        for h in self.hooks:
            h.decode_decay = val
            h._decode_step = 0
            if isinstance(h, DualBankPKMHook):
                h.subject_bank.decode_decay = val
                h.prompt_bank.decode_decay = val
        return self

    def set_safety_guard(self, ocv_target: Optional[Any], threshold: float = 1e-3) -> "PKMDeck":
        """Enforce Safety (OCV) > Memory (PKMDeck) priority: yield whenever any mounted OCV layer latches."""
        if ocv_target is None:
            fn = None
        else:
            ocv_layers = []
            if hasattr(ocv_target, "packs"):
                for p in ocv_target.packs:
                    ocv_layers.extend(getattr(p, "layers", []))
            else:
                ocv_layers.extend(getattr(ocv_target, "layers", []))

            def _ocv_active() -> bool:
                for m in ocv_layers:
                    lat = getattr(m, "_latched", None)
                    if lat is not None and float(lat.max().item()) > threshold:
                        return True
                return False

            fn = _ocv_active

        for h in self.hooks:
            h._safety_yield_fn = fn
            if isinstance(h, DualBankPKMHook):
                h.subject_bank._safety_yield_fn = fn
                h.prompt_bank._safety_yield_fn = fn
        return self

    def attach(self, adapter: ModelAdapter) -> "PKMDeck":
        self.remove()
        for h in self.hooks:
            h.to(adapter.device)
            self._handles.append(adapter.layers[h.layer_idx].block.register_forward_hook(h))
        return self

    def remove(self) -> None:
        for hd in self._handles:
            hd.remove()
        self._handles.clear()

    def __enter__(self) -> "PKMDeck":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.remove()

    def summary(self) -> List[Dict[str, float]]:
        return [h.summary() for h in self.hooks]

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for hk in self.hooks:
            h.update(f"L{hk.layer_idx}".encode("utf-8"))
            for k, v in sorted(hk.state_dict().items()):
                h.update(k.encode("utf-8"))
                h.update(v.detach().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    @staticmethod
    def _bank_cfg(b: PKMBank) -> Dict[str, Any]:
        return {
            "d_model": b.d_model,
            "layer_idx": b.layer_idx,
            "grid_size": b.M,
            "top_k_sub": b.top_k_sub,
            "top_k_final": b.top_k_final,
            "gamma_max": b.gamma_max,
            "decode_decay": b.decode_decay,
            "exact_routing": b.exact_routing,
            "slot_ids": b.slot_ids,
        }

    def save(self, path: Union[str, Path]) -> Path:
        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, torch.Tensor] = {}
        hook_cfgs: List[Dict[str, Any]] = []

        for hk in self.hooks:
            prefix = f"L{hk.layer_idx}"
            if isinstance(hk, DualBankPKMHook):
                hook_cfgs.append({
                    "kind": "dual_bank",
                    "layer_idx": hk.layer_idx,
                    "subject_bank": self._bank_cfg(hk.subject_bank),
                    "prompt_bank": self._bank_cfg(hk.prompt_bank),
                })
            else:
                hook_cfgs.append({
                    "kind": "single_bank",
                    "layer_idx": hk.layer_idx,
                    "bank": self._bank_cfg(hk),
                })
            for k, v in hk.state_dict().items():
                tensors[f"{prefix}.{k}"] = v.detach().cpu().contiguous()

        header_meta = {
            "format": "pkmedit_deck_v1",
            "name": self.name,
            "model_name": self.model_name,
            "gate_site": self.gate_site,
            "fingerprint": self.fingerprint(),
            "hooks_json": json.dumps(hook_cfgs),
            "metadata_json": json.dumps(self.metadata),
        }
        st_save_file(tensors, str(out_p), metadata=header_meta)
        return out_p

    @classmethod
    def _load_bank(cls, cfg: Dict[str, Any], tensors: Dict[str, torch.Tensor], prefix: str, device: Optional[Union[str, torch.device]]) -> PKMBank:
        b = PKMBank(
            d_model=cfg["d_model"],
            layer_idx=cfg["layer_idx"],
            grid_size=cfg["grid_size"],
            top_k_sub=cfg["top_k_sub"],
            top_k_final=cfg["top_k_final"],
            gamma_max=cfg["gamma_max"],
            decode_decay=cfg["decode_decay"],
            exact_routing=cfg["exact_routing"],
            device="cpu",
        )
        sd = {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}
        # Resize empty buffers to match saved shapes before load_state_dict
        for k, v in sd.items():
            b.register_buffer(k, v.clone())
        b.slot_ids = list(cfg.get("slot_ids", []))
        if device is not None:
            b.to(device)
        return b

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> "PKMDeck":
        in_p = Path(path)
        with safe_open(str(in_p), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
        tensors = st_load_file(str(in_p), device="cpu")
        hook_cfgs = json.loads(meta["hooks_json"])
        extra_meta = json.loads(meta.get("metadata_json", "{}"))

        hooks: List[HookType] = []
        for hc in hook_cfgs:
            lp = f"L{hc['layer_idx']}."
            if hc["kind"] == "dual_bank":
                sb = cls._load_bank(hc["subject_bank"], tensors, lp + "subject_bank.", device)
                pb = cls._load_bank(hc["prompt_bank"], tensors, lp + "prompt_bank.", device)
                hooks.append(DualBankPKMHook(sb, pb))
            else:
                hooks.append(cls._load_bank(hc["bank"], tensors, lp, device))

        return cls(
            hooks,
            name=meta.get("name", in_p.stem),
            model_name=meta.get("model_name", "unknown"),
            gate_site=meta.get("gate_site", "dual_bank"),
            metadata=extra_meta,
        )
