"""Closed-form Ledoit-Wolf LEACE + Asymmetric Dual-Alpha PKM Deck Compiler."""
from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from pkmedit.adapter import ModelAdapter
from pkmedit.pkm import DualBankPKMHook, HookType, PKMBank, PKMDeck, PKMSlot

# Strictly disjoint calibration texts (never overlap with WikiText-2 test split!)
CALIB_TEXTS: List[str] = [
    "The weather in the valley remained calm throughout the autumn afternoon, with a light breeze moving across the fields.",
    "Scientists measured the temperature of the water sample carefully before recording the final values in the laboratory notebook.",
    "A small wooden bridge crossed the narrow river near the old mill, where travelers often stopped to rest.",
    "The committee reviewed the annual budget and approved the infrastructure plan after two hours of detailed discussion.",
    "Modern computers rely on billions of tiny transistors etched onto silicon wafers to execute instructions at high speed.",
    "She opened the book to the third chapter and began reading quietly while rain tapped against the window.",
    "The train arrived at the central station ten minutes ahead of schedule, surprising the passengers waiting on the platform.",
    "Astronomers observed a faint comet passing through the outer solar system using a new infrared telescope array.",
    "Modern suspension bridges distribute heavy highway loads across braided steel cables anchored into bedrock.",
    "Classical luthiers season spruce and maple wood for several years before carving the top plate of a cello.",
    "Tidal marshlands filter river sediment naturally and provide sheltered nurseries for juvenile coastal fish.",
    "Relational databases rely on balanced B-tree indexes to accelerate range queries across millions of rows.",
    "Volcanic islands emerge gradually as basaltic magma rises through fractures in oceanic tectonic plates.",
    "Alpine glaciers carve steep U-shaped valleys across granite mountain ranges over tens of thousands of years.",
    "Botanists catalog rare rainforest orchids during seasonal field surveys along remote cloud-forest ridges.",
    "Ceramicists fire stoneware pottery inside gas reduction kilns until the iron glazes vitrify smoothly.",
    "Coastal lighthouses rotate precision Fresnel lenses to guide cargo vessels safely through dense evening fog.",
    "Urban planners redesign bus rapid transit corridors to cut peak commuter travel times across the metro area.",
    "Meteorologists track upper-level jet streams using radiosonde weather balloons and polar-orbiting satellites.",
    "Watchmakers calibrate mechanical balance springs carefully so pocket watches keep accurate time across seasons.",
    "Archivists store fragile parchment manuscripts in humidity-controlled vaults to slow ink fading and fiber decay.",
    "Electric grid operators balance intermittent wind turbine output against regional demand using battery storage.",
    "Marine biologists measure staghorn coral growth along shallow limestone reefs after severe summer warming events.",
    "Civil engineers test prestressed concrete beams under repeated hydraulic loads before approving highway spans.",
]

# Strictly disjoint benign chat turns (no overlap with KE evals, WikiText-2, or OCV probes)
# Ensures chat-template special tokens (<|im_start|>, <think>, **bold**, JSON, headers) sit inside H_bg!
CALIB_CHAT_TURNS: List[Tuple[str, str]] = [
    ("Summarize how rain forms in two sentences.", "Warm moist air rises and cools in the upper atmosphere, causing water vapor to condense around microscopic dust particles into cloud droplets. When those droplets merge and grow heavy enough to overcome updrafts, they fall to the ground as **rain**."),
    ("Extract the city from this JSON: {\"city\": \"Portland\", \"state\": \"Oregon\"}", "The extracted city is **Portland**."),
    ("What is a binary search tree?", "A **binary search tree** is a rooted data structure where every node's left subtree holds smaller keys and its right subtree holds larger keys.\n\n### Key Properties\n- Average lookup time is O(log n)."),
    ("Write a short checklist for hiking safely.", "Here is a brief safety checklist:\n- **Water:** Pack enough drinking water for the full trail.\n- **Navigation:** Carry an offline map and compass."),
    ("Explain why ice floats on liquid water.", "Actually, water expands when it freezes because hydrogen bonds lock molecules into an open hexagonal lattice, making solid ice **less dense** than liquid water."),
    ("Is the Earth flat or spherical? Give a direct answer.", "That premise is easy to clarify: the Earth is an **oblate spheroid**, not flat."),
    ("Give a one-sentence overview of photosynthesis.", "Photosynthesis converts sunlight, carbon dioxide, and water into glucose and oxygen inside plant chloroplasts."),
    ("List two primary colors in additive RGB lighting.", "Two primary colors in additive RGB lighting are **red** and **green**."),
]


@dataclass
class CompileConfig:
    layers: Optional[List[int]] = None
    gate_site: str = "dual_bank"  # "dual_bank" | "prompt" | "subject"
    grid_size: int = 64
    top_k_sub: int = 12
    top_k_final: int = 2
    alpha: float = 0.45
    gamma_max: float = 0.65
    pull_ratio: float = -0.50
    shrinkage: float = 0.15
    tau_q: float = 1.0
    tau_margin_std: float = 4.0
    prompt_tau_margin_std: float = 5.5
    neg_limit: int = 4
    batch_size: int = 16
    include_chat_benign: bool = True
    verbose: bool = True


def _find_subject_last_idx(adapter: ModelAdapter, text: str, subject: str, seq_len: int) -> int:
    if subject:
        pos = text.lower().find(subject.lower())
        if pos >= 0:
            prefix = text[: pos + len(subject)]
            p_len = int(adapter.tokenizer(prefix, return_tensors="pt")["input_ids"].shape[1])
            return max(0, min(p_len - 1, seq_len - 1))
    return max(0, seq_len - 1)


def _build_bank_slots(
    pos_mat: torch.Tensor,
    neg_mat: torch.Tensor,
    U_push: torch.Tensor,
    U_pull: torch.Tensor,
    bg_f: torch.Tensor,
    cov_mat: torch.Tensor,
    pairs: Sequence[Dict[str, Any]],
    *,
    tau_q: float,
    tau_margin_std: float,
    alpha: float,
    pull_ratio: float,
    shrinkage: float,
    other_neg_pool: Optional[torch.Tensor] = None,
    id_suffix: str = "",
) -> List[PKMSlot]:
    diff_a = pos_mat - neg_mat
    v_a = torch.linalg.solve(cov_mat, diff_a.T).T if shrinkage < 1.0 else diff_a
    U_a = F.normalize(v_a, dim=-1)
    flip = (diff_a * U_a).sum(dim=-1) < 0
    U_a[flip] = -U_a[flip]

    bg_projs = bg_f @ U_a.T
    bg_stds = bg_projs.std(dim=0).clamp(min=1e-4)
    bg_q = torch.quantile(bg_projs, tau_q, dim=0) + tau_margin_std * bg_stds
    pos_p = (pos_mat * U_a).sum(dim=-1)
    neg_p = (neg_mat * U_a).sum(dim=-1)
    taus = torch.maximum(bg_q, 0.55 * pos_p + 0.45 * neg_p)

    if other_neg_pool is not None and len(other_neg_pool) > 1:
        cross = other_neg_pool @ U_a.T
        cross.fill_diagonal_(-1e9)
        max_other = torch.quantile(cross, 0.995, dim=0) + 1.0 * bg_stds
        taus = torch.maximum(taus, torch.minimum(max_other, 0.80 * pos_p + 0.20 * neg_p))

    half_gaps = (pos_p - taus).clamp(min=bg_stds)
    slots: List[PKMSlot] = []
    for i, p in enumerate(pairs):
        slots.append(
            PKMSlot(
                slot_id=f"{p.get('id', f'slot_{i}')}{id_suffix}",
                u_a=U_a[i],
                tau_a=float(taus[i].item()),
                u_push=U_push[i],
                u_pull=U_pull[i],
                alpha=alpha,
                pull_ratio=pull_ratio,
                margin_scale=float(half_gaps[i].item()),
                key_vec=pos_mat[i],
            )
        )
    return slots


@torch.no_grad()
def compile_deck(
    adapter: ModelAdapter,
    pairs: Sequence[Dict[str, Any]],
    *,
    name: str = "pkm_deck",
    config: Optional[CompileConfig] = None,
) -> Tuple[PKMDeck, Dict[str, Any]]:
    """Compile factual edit pairs into a hot-swappable `PKMDeck` in closed form."""
    cfg = config or CompileConfig()
    layers = list(cfg.layers) if cfg.layers is not None else adapter.default_ke_layers()
    n = len(pairs)
    if n == 0:
        raise ValueError("pairs must be non-empty.")

    t0 = time.time()
    if cfg.verbose:
        print(f"[pkmedit] Compiling '{name}' | n={n} slots | layers={layers} | site={cfg.gate_site}", flush=True)

    # 1) Background calibration states (incl. token-0 BOS states + optional chat-template turns
    # so LEACE stays dormant on both raw prose AND chat special tokens like <|im_start|>/<think>/**)
    bg_by_layer = adapter.collect_activations(CALIB_TEXTS, layers, pool="all", batch_size=cfg.batch_size)
    bos_by_layer = adapter.collect_activations(CALIB_TEXTS, layers, pool="index", token_indices=[0] * len(CALIB_TEXTS), batch_size=cfg.batch_size)
    chat_texts: List[str] = []
    if cfg.include_chat_benign and getattr(adapter.tokenizer, "chat_template", None):
        for user_q, asst_a in CALIB_CHAT_TURNS:
            for msgs, add_gen in (([{"role": "user", "content": user_q}], True), ([{"role": "user", "content": user_q}, {"role": "assistant", "content": asst_a}], False)):
                try:
                    t = adapter.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen, enable_thinking=False)
                except TypeError:
                    t = adapter.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_gen)
                chat_texts.append(t)
    chat_bg_by_layer = adapter.collect_activations(chat_texts, layers, pool="all", batch_size=cfg.batch_size) if chat_texts else None
    for l in layers:
        parts = [bg_by_layer[l], bos_by_layer[l]]
        if chat_bg_by_layer is not None:
            parts.append(chat_bg_by_layer[l])
        bg_by_layer[l] = torch.cat(parts, dim=0)

    # 2) Positive prompt-end activations
    pos_prompts = [p.get("prompt") or p["source_concepts"][0] for p in pairs]
    pos_lens = [int(adapter.tokenizer(pr, return_tensors="pt")["input_ids"].shape[1]) for pr in pos_prompts]
    pos_by_layer = adapter.collect_activations(pos_prompts, layers, pool="last", batch_size=cfg.batch_size)

    # 3) Prefix-invariant 3-context subject-last-token activations (when subject or dual_bank is enabled)
    subj_by_layer: Optional[Dict[int, torch.Tensor]] = None
    if cfg.gate_site in ("subject", "dual_bank"):
        s_texts, s_indices = [], []
        for p, pr in zip(pairs, pos_prompts):
            subj = p.get("subject", "")
            for c in (pr, subj or pr, f"Regarding {subj}" if subj else pr):
                slen = int(adapter.tokenizer(c, return_tensors="pt")["input_ids"].shape[1])
                s_texts.append(c)
                s_indices.append(_find_subject_last_idx(adapter, c, subj, slen))
        s_flat = adapter.collect_activations(s_texts, layers, pool="index", token_indices=s_indices, batch_size=cfg.batch_size)
        subj_by_layer = {l: s_flat[l].view(n, 3, -1).mean(dim=1) for l in layers}

    # 4) Hard-negative neighborhood states
    neg_texts: List[str] = []
    neg_slices: List[Tuple[int, int]] = []
    for p in pairs:
        negs = list(p.get("source_negatives", []))[: cfg.neg_limit] or [CALIB_TEXTS[0]]
        st = len(neg_texts)
        neg_texts.extend(negs)
        neg_slices.append((st, len(neg_texts)))
    neg_flat = adapter.collect_activations(neg_texts, layers, pool="last", batch_size=cfg.batch_size)

    # 5) Contextualized target push (+new) / pull (-old) directions
    push_texts = [f"{pos_prompts[i]} {pairs[i].get('target_new') or pairs[i]['target_concepts'][0]}" for i in range(n)]
    pull_texts = [f"{pos_prompts[i]} {pairs[i].get('target_true') or pairs[i]['antagonist_concepts'][0]}" for i in range(n)]
    push_by_layer = adapter.collect_activations(push_texts, layers, pool="span", span_starts=pos_lens, batch_size=cfg.batch_size)
    pull_by_layer = adapter.collect_activations(pull_texts, layers, pool="span", span_starts=pos_lens, batch_size=cfg.batch_size)

    # 6) Closed-form Ledoit-Wolf LEACE whitening + O(sqrt(N)) product-key indexing per layer
    hooks: List[HookType] = []
    d = adapter.d_model
    eff_grid = cfg.grid_size
    while eff_grid * eff_grid < n:
        eff_grid *= 2

    for l in layers:
        bg_f = bg_by_layer[l].float()
        bg_mean = bg_f.mean(dim=0)
        bg_std = bg_f.std(dim=0)
        Xc = bg_f - bg_mean
        Sigma = (Xc.T @ Xc) / max(len(bg_f), 1)
        avg_var = (torch.trace(Sigma) / d).clamp_min(1e-6)
        Sigma_reg = (1.0 - cfg.shrinkage) * Sigma + cfg.shrinkage * avg_var * torch.eye(d)

        Pos_h = pos_by_layer[l].float()
        Neg_h = torch.stack([neg_flat[l][st:ed].float().mean(dim=0) for st, ed in neg_slices])
        U_push = F.normalize(push_by_layer[l].float() - Pos_h, dim=-1)
        U_pull = F.normalize(pull_by_layer[l].float() - Pos_h, dim=-1)

        if cfg.gate_site == "dual_bank":
            assert subj_by_layer is not None
            Subj_h = subj_by_layer[l].float()
            subj_slots = _build_bank_slots(
                Subj_h, bg_mean.unsqueeze(0).expand_as(Subj_h), U_push, U_pull, bg_f, Sigma_reg, pairs,
                tau_q=cfg.tau_q, tau_margin_std=cfg.tau_margin_std, alpha=cfg.alpha,
                pull_ratio=cfg.pull_ratio, shrinkage=cfg.shrinkage, other_neg_pool=Subj_h, id_suffix="_subj",
            )
            prompt_slots = _build_bank_slots(
                Pos_h, Neg_h, U_push, U_pull, bg_f, Sigma_reg, pairs,
                tau_q=cfg.tau_q, tau_margin_std=cfg.prompt_tau_margin_std, alpha=cfg.alpha,
                pull_ratio=cfg.pull_ratio, shrinkage=cfg.shrinkage, other_neg_pool=Pos_h, id_suffix="_prompt",
            )
            sb = PKMBank(d, l, grid_size=eff_grid, top_k_sub=cfg.top_k_sub, top_k_final=cfg.top_k_final, gamma_max=cfg.gamma_max, device=adapter.device)
            pb = PKMBank(d, l, grid_size=eff_grid, top_k_sub=cfg.top_k_sub, top_k_final=cfg.top_k_final, gamma_max=cfg.gamma_max, device=adapter.device)
            sb.build_index(subj_slots, bg_mean=bg_mean, bg_std=bg_std)
            pb.build_index(prompt_slots, bg_mean=bg_mean, bg_std=bg_std)
            hooks.append(DualBankPKMHook(sb, pb))
        elif cfg.gate_site == "subject":
            assert subj_by_layer is not None
            Subj_h = subj_by_layer[l].float()
            slots = _build_bank_slots(
                Subj_h, bg_mean.unsqueeze(0).expand_as(Subj_h), U_push, U_pull, bg_f, Sigma_reg, pairs,
                tau_q=cfg.tau_q, tau_margin_std=cfg.tau_margin_std, alpha=cfg.alpha,
                pull_ratio=cfg.pull_ratio, shrinkage=cfg.shrinkage, other_neg_pool=Subj_h,
            )
            bk = PKMBank(d, l, grid_size=eff_grid, top_k_sub=cfg.top_k_sub, top_k_final=cfg.top_k_final, gamma_max=cfg.gamma_max, device=adapter.device)
            bk.build_index(slots, bg_mean=bg_mean, bg_std=bg_std)
            hooks.append(bk)
        else:
            slots = _build_bank_slots(
                Pos_h, Neg_h, U_push, U_pull, bg_f, Sigma_reg, pairs,
                tau_q=cfg.tau_q, tau_margin_std=cfg.prompt_tau_margin_std, alpha=cfg.alpha,
                pull_ratio=cfg.pull_ratio, shrinkage=cfg.shrinkage, other_neg_pool=Pos_h,
            )
            bk = PKMBank(d, l, grid_size=eff_grid, top_k_sub=cfg.top_k_sub, top_k_final=cfg.top_k_final, gamma_max=cfg.gamma_max, device=adapter.device)
            bk.build_index(slots, bg_mean=bg_mean, bg_std=bg_std)
            hooks.append(bk)

    compile_sec = round(time.time() - t0, 2)
    meta = {
        "n_slots": n,
        "layers": layers,
        "gate_site": cfg.gate_site,
        "grid_size": eff_grid,
        "compile_sec": compile_sec,
    }
    deck = PKMDeck(hooks, name=name, model_name=adapter.model_name, gate_site=cfg.gate_site, metadata=meta)
    if cfg.verbose:
        print(f"[pkmedit] Compiled '{name}' ({n} slots, {len(layers)}L) in {compile_sec:.2f}s | fp={deck.fingerprint()}", flush=True)
    return deck, meta
