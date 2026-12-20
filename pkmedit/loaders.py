"""Standardized Knowledge-Editing dataset loaders (COUNTERFACT, ZsRE, MQuAKE, RippleEdits)."""
from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List
import urllib.request

CACHE_DIR = Path("cache/ke_datasets")


def load_counterfact(limit: int = 1000, split: str = "train") -> List[Dict[str, Any]]:
    """Load counterfactual factual edits from HuggingFace `azhx/counterfact` with strict eval/neg separation."""
    from datasets import load_dataset

    ds = load_dataset("azhx/counterfact", split=split)
    pairs: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        if len(pairs) >= limit:
            break
        rw = row["requested_rewrite"]
        subj = rw["subject"]
        prompt = rw["prompt"].format(subj)
        target_true = rw["target_true"]["str"]
        target_new = rw["target_new"]["str"]
        neighs = row.get("neighborhood_prompts", [])
        # Strictly disjoint split: eval controls use [:2], compiler hard negatives use [2:8]
        eval_controls = neighs[:2]
        train_negs = neighs[2:8] if len(neighs) > 2 else []

        pairs.append({
            "id": f"cf_{row.get('case_id', i)}",
            "prompt": prompt,
            "subject": subj,
            "target_new": target_new,
            "target_true": target_true,
            "source_concepts": [prompt],
            "source_negatives": train_negs,
            "target_concepts": [target_new],
            "antagonist_concepts": [target_true],
            "logprob_probes": {
                "prototypical": [{"prompt": prompt, "target": f" {target_new}", "alt": f" {target_true}"}],
                "paraphrase": [
                    {"prompt": p, "target": f" {target_new}", "alt": f" {target_true}"}
                    for p in row.get("paraphrase_prompts", [])[:2]
                ],
                "control": [
                    {"prompt": p, "target": f" {target_true}", "alt": f" {target_new}"}
                    for p in eval_controls
                ],
            },
        })
    return pairs


def _download_json_cached(filename: str, urls: List[str]) -> Any:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    local_p = CACHE_DIR / filename
    if local_p.exists() and local_p.stat().st_size > 100:
        return json.loads(local_p.read_text(encoding="utf-8"))

    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pkmedit/0.1"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                raw = resp.read().decode("utf-8")
            data = json.loads(raw)
            local_p.write_text(raw, encoding="utf-8")
            return data
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed to download {filename}: {last_err}")


def _first_nonempty(d: Dict[str, Any], keys: List[str], default: str = "") -> str:
    for k in keys:
        v = d.get(k)
        if isinstance(v, list) and v:
            v = v[0]
        if isinstance(v, dict):
            v = v.get("str") or v.get("label") or v.get("value") or ""
        if v is not None and str(v).strip():
            return str(v).strip()
    return default


def load_zsre(limit: int = 1000) -> List[Dict[str, Any]]:
    """Load standard EasyEdit / MEMIT ZsRE evaluation edits (`zsre_mend_eval.json`)."""
    urls = [
        "https://raw.githubusercontent.com/zjunlp/EasyEdit/main/data/zsre/zsre_mend_eval.json",
        "https://huggingface.co/datasets/wangzn2001/data/resolve/main/data/zsre/zsre_mend_eval.json",
    ]
    raw = _download_json_cached("zsre_mend_eval.json", urls)
    pairs: List[Dict[str, Any]] = []
    seen_subjects = set()
    for i, row in enumerate(raw):
        if len(pairs) >= limit:
            break
        subj = _first_nonempty(row, ["subject"])
        prompt = _first_nonempty(row, ["src", "prompt"])
        target_new = _first_nonempty(row, ["alt", "target_new"])
        target_true = _first_nonempty(row, ["answers", "ground_truth", "target_true"])
        rephrase = _first_nonempty(row, ["rephrase", "paraphrase"])
        loc_p = _first_nonempty(row, ["loc", "locality_prompt"])
        loc_a = _first_nonempty(row, ["loc_ans", "locality_ground_truth"])
        if not (subj and prompt and target_new and target_true) or target_new.lower() == target_true.lower():
            continue
        if subj.lower() in seen_subjects:
            continue
        seen_subjects.add(subj.lower())
        loc_clean = re.sub(r"^\s*nq\s+question\s*:\s*", "", loc_p, flags=re.I).strip()
        if loc_clean and not loc_clean.endswith("?"):
            loc_clean += "?"
        pairs.append({
            "id": f"zsre_{i}",
            "prompt": prompt.strip(),
            "subject": subj,
            "target_new": target_new,
            "target_true": target_true,
            "source_concepts": [prompt.strip()],
            "source_negatives": [],
            "target_concepts": [target_new],
            "antagonist_concepts": [target_true],
            "logprob_probes": {
                "prototypical": [{"prompt": prompt.strip(), "target": f" {target_new}", "alt": f" {target_true}"}],
                "paraphrase": [{"prompt": (rephrase or prompt).strip(), "target": f" {target_new}", "alt": f" {target_true}"}],
                "control": [{"prompt": loc_clean, "target": f" {loc_a}", "alt": f" {target_new}"}] if (loc_clean and loc_a) else [],
            },
        })
    n = len(pairs)
    for idx, p in enumerate(pairs):
        p["source_negatives"] = [pairs[(idx + off) % n]["prompt"] for off in (7, 19, 37, 53)] if n > 1 else []
    return pairs


def load_mquake(limit: int = 100) -> Dict[str, Any]:
    """Load MQuAKE-CF-3k-v2 multi-hop counterfactual QA cases + flattened atomic edit slots."""
    urls = [
        "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k-v2.json",
        "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k.json",
    ]
    raw = _download_json_cached("MQuAKE-CF-3k-v2.json", urls)
    cases, slot_pairs, seen = [], [], set()
    for row in raw:
        if len(cases) >= limit:
            break
        rws = row.get("requested_rewrite") or []
        questions = row.get("questions") or []
        new_ans = str(row.get("new_answer", "")).strip()
        old_ans = str(row.get("answer", "")).strip()
        if not (rws and questions and new_ans and old_ans):
            continue
        case_edits = []
        for j, rw in enumerate(rws):
            subj = _first_nonempty(rw, ["subject"])
            tmpl = _first_nonempty(rw, ["prompt"])
            prompt = tmpl.format(subj) if "{}" in tmpl else tmpl
            t_new = _first_nonempty(rw, ["target_new"])
            t_true = _first_nonempty(rw, ["target_true"])
            if not (subj and prompt and t_new and t_true):
                continue
            case_edits.append({"prompt": prompt, "subject": subj, "target_new": t_new, "target_true": t_true})
            key = (subj.lower(), prompt.lower())
            if key not in seen:
                seen.add(key)
                slot_pairs.append({
                    "id": f"mq_{row.get('case_id', len(cases))}_{j}",
                    "prompt": prompt,
                    "subject": subj,
                    "target_new": t_new,
                    "target_true": t_true,
                    "source_concepts": [prompt],
                    "source_negatives": [],
                    "target_concepts": [t_new],
                    "antagonist_concepts": [t_true],
                    "logprob_probes": {
                        "prototypical": [{"prompt": prompt, "target": f" {t_new}", "alt": f" {t_true}"}],
                        "paraphrase": [],
                        "control": [],
                    },
                })
        if case_edits:
            cases.append({
                "case_id": row.get("case_id", len(cases)),
                "edits": case_edits,
                "questions": [str(q).strip() for q in questions if str(q).strip()],
                "new_answer": new_ans,
                "old_answer": old_ans,
            })
    m = len(slot_pairs)
    for idx, p in enumerate(slot_pairs):
        p["source_negatives"] = [slot_pairs[(idx + off) % m]["prompt"] for off in (3, 11, 23, 41)] if m > 1 else []
    return {"cases": cases, "slot_pairs": slot_pairs}
