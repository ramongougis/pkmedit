"""PKM-Edit: Zero-Weight-Mutation Product-Key Memory Knowledge Decks for Frozen LLMs."""
from pkmedit.adapter import ModelAdapter
from pkmedit.compile import CALIB_TEXTS, CompileConfig, compile_deck
from pkmedit.eval_ke import completion_logprob, eval_factual_probes, eval_wikitext2_ppl, load_wikitext2_text
from pkmedit.loaders import load_counterfact, load_mquake, load_zsre
from pkmedit.pager import DeckPager, CentroidDomainRouter, semantic_raid_quorum
from pkmedit.pkm import DualBankPKMHook, PKMBank, PKMDeck, PKMSlot
from pkmedit.refine import (
    RefineConfig,
    expand_prompt_bank_multikey_leace,
    generate_llm_semantic_paraphrases,
    refine_slots_differentiable,
    refine_values_live_hook,
    refine_values_live_hook_batched,
)

__version__ = "0.1.0"

__all__ = [
    "ModelAdapter",
    "PKMSlot",
    "PKMBank",
    "DualBankPKMHook",
    "PKMDeck",
    "CompileConfig",
    "compile_deck",
    "CALIB_TEXTS",
    "RefineConfig",
    "refine_slots_differentiable",
    "generate_llm_semantic_paraphrases",
    "expand_prompt_bank_multikey_leace",
    "refine_values_live_hook",
    "refine_values_live_hook_batched",
    "DeckPager",
    "CentroidDomainRouter",
    "semantic_raid_quorum",
    "load_counterfact",
    "load_zsre",
    "load_mquake",
    "completion_logprob",
    "eval_factual_probes",
    "eval_wikitext2_ppl",
    "load_wikitext2_text",
]
