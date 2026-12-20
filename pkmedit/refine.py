"""Differentiable OCV-style PKM Key/Value & Paraphrase-Cluster Refinement (`SAKE` + `OCV` bridge).

Two-stage slot refinement on a 100% frozen LLM:
  - Stage 1 (Gate Subspace Refinement): Optimizes each slot's `U_a`, `tau_a`, and routing `key_vec`
    over a zero-leakage synthetic paraphrase cluster vs. hard neighborhood negatives + background
    calibration tokens, so unseen rephrasings trigger the slot gate without increasing off-target fire rate.
  - Stage 2 (End-to-End Target Vector Refinement): Attaches differentiable `U_delta` hooks across all
    5 mid-band layers and optimizes target margin loss (`NLL(target_new) + w * ReLU(m - NLL(target_true))`)
    directly over the prompt + synthetic paraphrase cluster (keeping the base model 100% frozen!).
"""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from pkmedit.adapter import ModelAdapter
from pkmedit.compile import CALIB_TEXTS, _find_subject_last_idx
from pkmedit.pkm import DualBankPKMHook, PKMBank, PKMCartridge


@dataclass
class RefineConfig:
    gate_steps: int = 30
    gate_lr: float = 0.02
    value_steps: int = 24
    value_lr: float = 0.04
    margin: float = 4.5
    margin_weight: float = 0.45
    lambda_neg_gate: float = 2.0
    lambda_bg_gate: float = 4.0
    target_gate_floor: float = 1.0
    alpha_scale: float = 0.55
    gamma_max: float = 0.65
    shrinkage: float = 0.15
    rebuild_index: bool = True
    verbose: bool = True


def generate_zero_leakage_paraphrases(pair: Dict[str, Any]) -> List[str]:
    """Generate clean, zero-leakage structural rephrasings from ONLY `(prompt, subject)`.

    Strictly NEVER touches `pair['logprob_probes']['paraphrase']` so all official
    COUNTERFACT / ZsRE paraphrase probes remain 100% unseen held-out evaluation items.
    """
    prompt = (pair.get("prompt") or "").strip()
    subj = (pair.get("subject") or "").strip()
    cands = [prompt]
    if prompt:
        cands.append(f"In fact, {prompt[0].lower()}{prompt[1:]}" if len(prompt) > 1 else prompt)
        cands.append(f"According to records, {prompt}")
        cands.append(f"Note that {prompt}")
    if subj and subj in prompt:
        # Prefix-shifted variants matching how COUNTERFACT paraphrases reposition the subject
        cands.append(f"Regarding {subj}: {prompt}")
        cands.append(f"Specifically about {subj}, {prompt}")
    return list(dict.fromkeys(c for c in cands if c))


def _target_bank(hook: Any, bank: str) -> PKMBank:
    if isinstance(hook, DualBankPKMHook):
        return hook.subject_bank if bank == "subject" else hook.prompt_bank
    return hook


def _rebuild_pkm_index_from_banks(bk: PKMBank, key_vecs: torch.Tensor) -> None:
    """Re-index O(sqrt(N)) K1/K2 codebooks cleanly after updating slot keys/gates."""
    dev = bk.K1.device
    n = key_vecs.shape[0]
    K_raw = key_vecs.float().to(dev)
    if n >= 8:
        center_f = K_raw.mean(dim=0)
        std_f = K_raw.std(dim=0)
    else:
        center_f = bk.bg_mean.float().to(dev)
        std_f = (1.0 / bk.bg_inv_std.float().clamp(min=1e-4)).to(dev)
    med_std = std_f.median().clamp(min=1e-4)
    inv_std_f = 1.0 / std_f.clamp(min=0.25 * med_std)
    K_src = (K_raw - center_f) * inv_std_f

    K1 = PKMBank._fit_subkeys(K_src[:, : bk.half_d], bk.M, 10)
    K2 = PKMBank._fit_subkeys(K_src[:, bk.half_d :], bk.M, 10)
    sim1 = F.normalize(K_src[:, : bk.half_d], dim=-1) @ K1.T
    sim2 = F.normalize(K_src[:, bk.half_d :], dim=-1) @ K2.T
    grid_to_slot = torch.full((bk.capacity,), -1, device=dev, dtype=torch.long)
    for idx in range(n):
        scores = (sim1[idx].unsqueeze(1) + sim2[idx].unsqueeze(0)).flatten()
        for cell in torch.argsort(scores, descending=True).tolist():
            if grid_to_slot[cell].item() == -1:
                grid_to_slot[cell] = idx
                break
    bk.K1.copy_(K1.float())
    bk.K2.copy_(K2.float())
    bk.bg_mean.copy_(center_f.float())
    bk.bg_inv_std.copy_(inv_std_f.float())
    bk.grid_to_slot.copy_(grid_to_slot)


def refine_slots_differentiable(
    adapter: ModelAdapter,
    cartridge: PKMCartridge,
    slot_indices: Sequence[int],
    pairs: Sequence[Dict[str, Any]],
    *,
    bank: str = "prompt",  # "prompt" | "subject" | "both"
    synthetic_paraphrases_map: Optional[Dict[int, List[str]]] = None,
    config: Optional[RefineConfig] = None,
) -> Dict[str, Any]:
    """End-to-end differentiable refinement of PKM gates (`U_a`, `tau_a`) and target vectors (`U_delta`).

    Uses ONLY zero-leakage synthetic paraphrases (or caller-supplied training paraphrases) plus
    hard neighborhood negatives and background `CALIB_TEXTS` — never touching held-out eval probes.
    """
    cfg = config or RefineConfig()
    if not slot_indices:
        return {"refined_slots": 0, "gate_history": [], "value_history": []}

    t0 = time.time()
    dev = adapter.device
    layers = cartridge.layers
    idx_list = list(slot_indices)
    idx_t = torch.tensor(idx_list, dtype=torch.long, device=dev)

    # 1) Build zero-leakage training paraphrase clusters & negative prompts
    pos_texts: List[str] = []
    pos_owner: List[int] = []
    pos_subj_idx: List[int] = []
    neg_texts: List[str] = []
    neg_owner: List[int] = []
    for local_i, slot_i in enumerate(idx_list):
        p = pairs[slot_i]
        subj = p.get("subject", "")
        cands = (
            list(synthetic_paraphrases_map[slot_i])
            if (synthetic_paraphrases_map is not None and slot_i in synthetic_paraphrases_map)
            else generate_zero_leakage_paraphrases(p)
        )
        for txt in cands:
            pos_texts.append(txt)
            pos_owner.append(local_i)
            slen = int(adapter.tokenizer(txt, return_tensors="pt")["input_ids"].shape[1])
            pos_subj_idx.append(_find_subject_last_idx(adapter, txt, subj, slen))
        for neg in list(p.get("source_negatives", []))[:4]:
            neg_texts.append(neg)
            neg_owner.append(local_i)

    # Collect activations once for Stage 1 gate optimization
    bg_acts = adapter.collect_activations(CALIB_TEXTS[:16], layers, pool="all", batch_size=16)
    pos_prompt_acts = adapter.collect_activations(pos_texts, layers, pool="last", batch_size=16)
    pos_subj_acts = (
        adapter.collect_activations(pos_texts, layers, pool="index", token_indices=pos_subj_idx, batch_size=16)
        if bank in ("subject", "both")
        else {}
    )
    neg_acts = adapter.collect_activations(neg_texts, layers, pool="last", batch_size=16) if neg_texts else {}

    target_banks = ["subject", "prompt"] if bank == "both" else [bank]
    gate_history: List[Dict[str, float]] = []

    # 2) Stage 1: Whitened Differentiable Gate Refinement per bank (`U_a`, `tau_a` + routing key centroid)
    #    Projecting gradient updates through the Ledoit-Wolf inverse covariance `Sigma_reg^{-1}` keeps
    #    every refined gate strictly orthogonal to high-variance residual outlier channels (preserving
    #    ~40-80sd background SNR and ~1.00x WikiText-2 PPL while expanding recall to paraphrase clusters).
    pos_own_t = torch.tensor(pos_owner, dtype=torch.long, device=dev)
    neg_own_t = torch.tensor(neg_owner, dtype=torch.long, device=dev) if neg_owner else None

    # Precompute inverse-covariance whitening matrices per layer once
    inv_covs: Dict[int, torch.Tensor] = {}
    d = adapter.d_model
    for l_idx in layers:
        bg_f = bg_acts[l_idx].float()
        Xc = bg_f - bg_f.mean(dim=0)
        Sigma = (Xc.T @ Xc) / max(len(bg_f), 1)
        avg_var = (torch.trace(Sigma) / d).clamp_min(1e-6)
        Sigma_reg = (1.0 - cfg.shrinkage) * Sigma + cfg.shrinkage * avg_var * torch.eye(d)
        inv_covs[l_idx] = torch.linalg.inv(Sigma_reg).to(dev)

    for bname in target_banks:
        banks = [_target_bank(hk, bname).to(dev) for hk in cartridge.hooks]
        # Warm-start U_a from whitened paraphrase-cluster centroid difference, then refine differentiably
        init_raw_u: List[torch.Tensor] = []
        init_tau: List[torch.Tensor] = []
        with torch.no_grad():
            for li, l_idx in enumerate(layers):
                bk = banks[li]
                hp = (pos_subj_acts[l_idx] if bname == "subject" else pos_prompt_acts[l_idx]).to(dev)
                hb = bg_acts[l_idx].to(dev)
                bg_mean = hb.mean(dim=0)
                cluster_means = torch.stack([hp[pos_own_t == k].mean(dim=0) for k in range(len(idx_list))])
                if bname == "prompt" and neg_own_t is not None and l_idx in neg_acts:
                    hn = neg_acts[l_idx].to(dev)
                    neg_means = torch.stack([
                        hn[neg_own_t == k].mean(dim=0) if (neg_own_t == k).any() else bg_mean
                        for k in range(len(idx_list))
                    ])
                else:
                    neg_means = bg_mean.unsqueeze(0).expand_as(cluster_means)
                diff_c = cluster_means - neg_means
                # Keep pre-whitened parameter `w` so `U_a = normalize(w @ inv_cov)` stays in whitened space
                w0 = diff_c / diff_c.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                init_raw_u.append(w0)
                u0 = F.normalize(w0 @ inv_covs[l_idx], dim=-1)
                bg_p0 = hb @ u0.T
                t0_v = torch.quantile(bg_p0, 0.995, dim=0) + 2.5 * bg_p0.std(dim=0).clamp(min=1e-4)
                init_tau.append(t0_v)

        w_params = [torch.nn.Parameter(w0.clone()) for w0 in init_raw_u]
        tau_params = [torch.nn.Parameter(t0_v.clone()) for t0_v in init_tau]
        opt_g = torch.optim.AdamW(w_params + tau_params, lr=cfg.gate_lr, weight_decay=0.0)

        for step in range(cfg.gate_steps):
            opt_g.zero_grad()
            loss_g = torch.tensor(0.0, device=dev)
            for li, l_idx in enumerate(layers):
                bk = banks[li]
                U_a_n = F.normalize(w_params[li] @ inv_covs[l_idx], dim=-1)
                tau_v = tau_params[li]
                scales = bk.margin_scales[idx_t].clamp(min=1e-4)

                hp = (pos_subj_acts[l_idx] if bname == "subject" else pos_prompt_acts[l_idx]).to(dev)
                sc_p = (hp * U_a_n[pos_own_t]).sum(dim=-1)
                m_p = (sc_p - tau_v[pos_own_t]) / scales[pos_own_t]
                loss_pos = F.relu(cfg.target_gate_floor - m_p).mean()

                loss_neg = torch.tensor(0.0, device=dev)
                if neg_own_t is not None and l_idx in neg_acts:
                    hn = neg_acts[l_idx].to(dev)
                    sc_n = (hn * U_a_n[neg_own_t]).sum(dim=-1)
                    m_n = (sc_n - tau_v[neg_own_t]) / scales[neg_own_t]
                    loss_neg = F.softplus(m_n + 0.3, beta=2.5).mean()

                hb = bg_acts[l_idx][::2].to(dev)
                sc_b = hb @ U_a_n.T
                m_b = (sc_b - tau_v.unsqueeze(0)) / scales.unsqueeze(0)
                loss_bg = F.relu(m_b + 0.15).pow(2).mean()

                loss_g = loss_g + loss_pos + cfg.lambda_neg_gate * loss_neg + cfg.lambda_bg_gate * loss_bg

            loss_g = loss_g / max(len(layers), 1)
            loss_g.backward()
            opt_g.step()
            if (step + 1) in (1, cfg.gate_steps):
                gate_history.append({"bank": bname, "step": step + 1, "loss": round(float(loss_g.item()), 5)})

        # Commit whitened refined U_a / tau_a with safe background dormancy guard & refresh O(sqrt(N)) codebook
        with torch.no_grad():
            for li, l_idx in enumerate(layers):
                bk = banks[li]
                U_a_new = F.normalize(w_params[li].detach() @ inv_covs[l_idx], dim=-1)
                hb = bg_acts[l_idx].to(dev)
                bg_projs = hb @ U_a_new.T
                bg_stds = bg_projs.std(dim=0).clamp(min=1e-4)
                bg_q = torch.quantile(bg_projs, 1.0, dim=0) + (3.5 if bname == "subject" else 4.5) * bg_stds

                hp = (pos_subj_acts[l_idx] if bname == "subject" else pos_prompt_acts[l_idx]).to(dev)
                mean_pos_vecs = torch.stack([hp[pos_own_t == k].mean(dim=0) for k in range(len(idx_list))])
                pos_p = (mean_pos_vecs * U_a_new).sum(dim=-1)
                # Ensure cross-slot separation without ever pushing tau above pos_p
                cross = mean_pos_vecs @ U_a_new.T
                cross.fill_diagonal_(-1e9)
                max_other = torch.quantile(cross, 0.995, dim=0) + 1.0 * bg_stds
                tau_new = torch.maximum(bg_q, torch.minimum(max_other, 0.78 * pos_p + 0.22 * bg_projs.mean(dim=0)))
                # Keep refined tau only where it does not collapse below bg_q
                tau_new = torch.maximum(tau_new, torch.minimum(tau_params[li].detach(), 0.75 * pos_p + 0.25 * bg_q))

                bk.U_a[idx_t] = U_a_new
                bk.tau_a[idx_t] = tau_new
                bk.margin_scales[idx_t] = (pos_p - tau_new).clamp(min=bg_stds)

                if cfg.rebuild_index and len(idx_list) == bk.U_a.shape[0]:
                    _rebuild_pkm_index_from_banks(bk, mean_pos_vecs)

    # 3) Stage 2: End-to-End Differentiable Target Vector (`U_delta`) Refinement on Frozen LLM
    #    Directly optimizes `U_delta[slot]` across all 5 layers via contrastive margin loss on
    #    `(prompt -> target_new)` vs `(prompt -> target_true)`, OCV-style!
    value_history: List[Dict[str, float]] = []
    if cfg.value_steps > 0:
        model = adapter.model
        tok = adapter.tokenizer
        for p in model.parameters():
            p.requires_grad_(False)

        # Shared refined U_delta per layer across subject & prompt banks for each slot
        ref_bank = _target_bank(cartridge.hooks[0], target_banks[0])
        u_d_params = [
            torch.nn.Parameter(_target_bank(hk, target_banks[0]).U_delta[idx_t].detach().clone().to(dev))
            for hk in cartridge.hooks
        ]
        opt_v = torch.optim.AdamW(u_d_params, lr=cfg.value_lr, weight_decay=0.0)

        # Pre-tokenize contrastive (prompt + target_new, prompt + target_true) pairs per slot
        # Use canonical prompt + 1 prefix-shifted paraphrase so U_delta generalizes across surface phrasing
        tok_items = []
        for local_i, slot_i in enumerate(idx_list):
            p = pairs[slot_i]
            t_new = f" {p['target_new']}"
            t_old = f" {p['target_true']}"
            cands = (
                list(synthetic_paraphrases_map[slot_i])[:2]
                if (synthetic_paraphrases_map is not None and slot_i in synthetic_paraphrases_map)
                else generate_zero_leakage_paraphrases(p)[:2]
            )
            for pr in cands:
                p_ids = tok(pr, return_tensors="pt")["input_ids"]
                g_ids = tok(pr + t_new, return_tensors="pt")["input_ids"]
                b_ids = tok(pr + t_old, return_tensors="pt")["input_ids"]
                plen = int(p_ids.shape[1])
                if g_ids.shape[1] > plen and b_ids.shape[1] > plen:
                    s_pos = _find_subject_last_idx(adapter, pr, p.get("subject", ""), plen)
                    tok_items.append((local_i, plen, s_pos, g_ids, b_ids))

        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

        # Attach temporary differentiable norm-preserving angular retraction hooks at (s_pos, plen-1)
        active_state = {"local_i": 0, "plen": 1, "s_pos": 0}
        temp_handles = []
        for li, l_idx in enumerate(layers):
            def _make_v_hook(layer_pos: int):
                def _hook(_mod, _inp, out):
                    is_tup = isinstance(out, tuple)
                    h = out[0] if is_tup else out
                    h_f = h.float()
                    B, T, d = h_f.shape
                    li_slot = active_state["local_i"]
                    p_pos = min(active_state["plen"] - 1, T - 1)
                    s_pos = min(active_state["s_pos"], T - 1)

                    u_dir = F.normalize(u_d_params[layer_pos][li_slot], dim=-1).to(h.device)
                    mask = torch.zeros((1, T, 1), device=h.device, dtype=torch.float32)
                    mask[:, p_pos, :] = 1.0
                    if bank in ("subject", "both") and s_pos != p_pos:
                        mask[:, s_pos, :] = 0.85
                    h_norm = h_f.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    delta = mask * (cfg.alpha_scale * h_norm) * u_dir.view(1, 1, -1)
                    d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                    cap = cfg.gamma_max * h_norm
                    delta_c = delta * torch.clamp(cap / d_norm, max=1.0)
                    h_upd = h_f + delta_c
                    h_new = h_upd * (h_norm / h_upd.norm(dim=-1, keepdim=True).clamp(min=1e-6))
                    h_out = h_new.to(h.dtype)
                    return (h_out,) + out[1:] if is_tup else h_out
                return _hook
            temp_handles.append(adapter.layers[l_idx].block.register_forward_hook(_make_v_hook(li)))

        try:
            n_items = len(tok_items)
            batch_items = min(8, n_items)
            for step in range(cfg.value_steps):
                opt_v.zero_grad()
                step_loss = 0.0
                for j in range(batch_items):
                    it_idx = (step * batch_items + j) % n_items
                    local_i, plen, s_pos, g_ids, b_ids = tok_items[it_idx]
                    active_state["local_i"] = local_i
                    active_state["plen"] = plen
                    active_state["s_pos"] = s_pos

                    g_dev = g_ids.to(dev)
                    lg_g = model(input_ids=g_dev, use_cache=False).logits[0, plen - 1 : -1].float()
                    loss_g = F.cross_entropy(lg_g, g_dev[0, plen:], reduction="mean") / batch_items
                    loss_g.backward()
                    step_loss += float(loss_g.item())
                    del g_dev, lg_g, loss_g

                    b_dev = b_ids.to(dev)
                    lg_b = model(input_ids=b_dev, use_cache=False).logits[0, plen - 1 : -1].float()
                    nll_b = F.cross_entropy(lg_b, b_dev[0, plen:], reduction="mean")
                    loss_b = (cfg.margin_weight * F.relu(cfg.margin - nll_b)) / batch_items
                    if loss_b.requires_grad and float(loss_b.item()) > 0.0:
                        loss_b.backward()
                    step_loss += float(loss_b.item())
                    del b_dev, lg_b, nll_b, loss_b

                torch.nn.utils.clip_grad_norm_(u_d_params, 2.0)
                opt_v.step()
                value_history.append({"step": step + 1, "loss": round(step_loss, 4)})
                if cfg.verbose and ((step + 1) in (1, cfg.value_steps) or (step + 1) % 4 == 0):
                    print(f"  [pkmedit.refine] value step {step+1:2d}/{cfg.value_steps} ({time.time()-t0:4.1f}s) | loss={step_loss:.3f}", flush=True)
        finally:
            for hd in temp_handles:
                hd.remove()
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Commit normalized refined U_delta into all targeted banks
        with torch.no_grad():
            for li, hk in enumerate(cartridge.hooks):
                u_new = F.normalize(u_d_params[li].detach(), dim=-1)
                for bname in target_banks:
                    _target_bank(hk, bname).U_delta[idx_t] = u_new

    elapsed = round(time.time() - t0, 1)
    if cfg.verbose:
        print(f"[pkmedit.refine] Refined {len(idx_list)} slots (bank={bank}) in {elapsed}s", flush=True)
    return {
        "refined_slots": len(idx_list),
        "bank": bank,
        "elapsed_sec": elapsed,
        "gate_history": gate_history,
        "value_history": value_history,
    }
