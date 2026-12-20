from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..config import get_settings
from ..database import to_json, utc_now
from ..ml.drift_simulator import compute_image_pil_hash
from .base import BaseAgent


def select_informative_indices(
    probs: np.ndarray,
    embeddings: Optional[np.ndarray],
    budget_count: int,
    strategy: str = "hybrid",
    duplicate_sim_threshold: float = 0.96,
) -> Tuple[List[int], Dict[int, Dict[str, Any]]]:
    """Select informative, diverse, non-duplicate indices using uncertainty + embedding diversity.

    Supports: confidence | entropy | margin | hybrid | random (for research baseline comparison).
    """
    n = len(probs)
    if n == 0 or budget_count <= 0:
        return [], {}
    budget_count = min(budget_count, n)

    sorted_p = np.sort(probs, axis=1)
    max_p = sorted_p[:, -1]
    second_p = sorted_p[:, -2] if probs.shape[1] > 1 else np.zeros(n)
    margin = max_p - second_p
    p_clip = np.clip(probs, 1e-12, 1.0)
    entropy = -np.sum(p_clip * np.log(p_clip), axis=1)
    norm_entropy = entropy / max(np.log(probs.shape[1]), 1e-6)
    least_conf = 1.0 - max_p
    margin_unc = 1.0 - margin

    strat = strategy.lower().strip()
    if strat == "confidence":
        base_score = least_conf
    elif strat == "entropy":
        base_score = norm_entropy
    elif strat == "margin":
        base_score = margin_unc
    elif strat == "random":
        rng = np.random.default_rng(42)
        idxs = rng.choice(n, size=budget_count, replace=False).tolist()
        meta = {
            i: {
                "confidence": float(max_p[i]),
                "entropy": float(entropy[i]),
                "margin": float(margin[i]),
                "uncertainty_score": float(least_conf[i]),
                "diversity_score": 0.0,
                "reason": "Random baseline selection",
            }
            for i in idxs
        }
        return idxs, meta
    else:
        # Hybrid uncertainty combines least-confidence, normalized entropy, and inverse margin
        base_score = 0.35 * least_conf + 0.40 * norm_entropy + 0.25 * margin_unc

    norm_embs: Optional[np.ndarray] = None
    if embeddings is not None and len(embeddings) == n:
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-12
        norm_embs = embeddings / norms

    selected: List[int] = []
    meta_out: Dict[int, Dict[str, Any]] = {}
    candidates = np.argsort(base_score)[::-1].tolist()

    # Greedy uncertainty + cosine diversity filtering (avoids near-duplicate selections)
    if norm_embs is None:
        selected = candidates[:budget_count]
        for i in selected:
            meta_out[i] = {
                "confidence": float(max_p[i]),
                "entropy": float(entropy[i]),
                "margin": float(margin[i]),
                "uncertainty_score": float(base_score[i]),
                "diversity_score": 0.0,
                "reason": _format_reason(strat, float(max_p[i]), float(entropy[i]), float(margin[i]), 0.0),
            }
        return selected, meta_out

    # Start with highest-uncertainty sample
    remaining = set(candidates)
    first = candidates[0]
    selected.append(first)
    remaining.remove(first)
    meta_out[first] = {
        "confidence": float(max_p[first]),
        "entropy": float(entropy[first]),
        "margin": float(margin[first]),
        "uncertainty_score": float(base_score[first]),
        "diversity_score": 1.0,
        "reason": _format_reason(strat, float(max_p[first]), float(entropy[first]), float(margin[first]), 1.0),
    }

    # Evaluate pool of top remaining uncertain samples for diversity speedup
    while len(selected) < budget_count and remaining:
        sel_embs = norm_embs[selected]
        rem_list = sorted(remaining, key=lambda idx: base_score[idx], reverse=True)
        shortlist = rem_list[: min(len(rem_list), 250)]

        best_idx = None
        best_combined = -1e9
        best_div = 0.0

        sims_mat = norm_embs[shortlist] @ sel_embs.T  # shape (len(shortlist), len(selected))
        max_sims = np.max(sims_mat, axis=1)

        for pos, idx in enumerate(shortlist):
            sim = float(max_sims[pos])
            # Skip near-duplicates unless we are running out of options
            if sim >= duplicate_sim_threshold and len(shortlist) > (budget_count - len(selected)):
                continue
            div_score = float(np.clip(1.0 - sim, 0.0, 1.0))
            if strat == "hybrid":
                score = 0.72 * float(base_score[idx]) + 0.28 * div_score
            else:
                score = float(base_score[idx]) + 0.05 * div_score
            if score > best_combined:
                best_combined = score
                best_idx = idx
                best_div = div_score

        if best_idx is None:
            best_idx = shortlist[0]
            best_div = float(np.clip(1.0 - max_sims[0], 0.0, 1.0))

        selected.append(best_idx)
        remaining.remove(best_idx)
        meta_out[best_idx] = {
            "confidence": float(max_p[best_idx]),
            "entropy": float(entropy[best_idx]),
            "margin": float(margin[best_idx]),
            "uncertainty_score": float(base_score[best_idx]),
            "diversity_score": best_div,
            "reason": _format_reason(strat, float(max_p[best_idx]), float(entropy[best_idx]), float(margin[best_idx]), best_div),
        }

    return selected, meta_out


def _format_reason(strategy: str, conf: float, entropy: float, margin: float, div: float) -> str:
    parts = [f"Strategy={strategy}"]
    if conf < 0.65:
        parts.append(f"low confidence ({conf * 100:.1f}%)")
    if entropy > 0.8:
        parts.append(f"high entropy ({entropy:.2f})")
    if margin < 0.25:
        parts.append(f"small top-2 margin ({margin:.2f})")
    if div > 0.35:
        parts.append(f"diverse embedding ({div:.2f})")
    if len(parts) == 1:
        parts.append(f"ranked highest uncertainty (conf={conf * 100:.1f}%, H={entropy:.2f})")
    return "; ".join(parts)


class ActiveLearningAgent(BaseAgent):
    """Agent 4: Selects informative, diverse images for human labeling under strict budget constraints."""

    name = "ActiveLearningAgent"
    role = "Uncertainty + diversity active sample selection and labeling queue"

    def __init__(self, db=None) -> None:
        super().__init__(db=db)
        self.settings = get_settings()

    def select_and_queue(
        self,
        images: np.ndarray,
        probs: np.ndarray,
        preds: np.ndarray,
        embeddings: Optional[np.ndarray],
        class_names: List[str],
        model_version: str,
        dataset_origin: str,
        batch_id: Optional[str] = None,
        budget_ratio: Optional[float] = None,
        strategy: Optional[str] = None,
        oracle_labels: Optional[np.ndarray] = None,
        allow_duplicates: bool = False,
    ) -> Dict[str, Any]:
        cfg = self.db.get_runtime_config()
        ratio = float(budget_ratio if budget_ratio is not None else cfg["active_learning_budget"])
        strat = (strategy or cfg["active_learning_strategy"] or "hybrid").lower()
        dup_thresh = float(cfg["duplicate_similarity_threshold"])

        budget_count = max(1, int(round(len(images) * ratio)))
        selected_idxs, meta_map = select_informative_indices(
            probs=probs,
            embeddings=embeddings,
            budget_count=budget_count,
            strategy=strat,
            duplicate_sim_threshold=dup_thresh,
        )

        # Fetch existing hashes to prevent duplicate queuing
        existing_hashes = set()
        if not allow_duplicates:
            for r in self.db.fetch_all("SELECT image_hash FROM labeling_queue"):
                existing_hashes.add(r["image_hash"])
            for r in self.db.fetch_all("SELECT image_hash FROM labeled_images"):
                existing_hashes.add(r["image_hash"])

        out_dir = self.settings.images_dir / "active_learning"
        out_dir.mkdir(parents=True, exist_ok=True)
        queued_items = []
        skipped_dups = 0

        for idx in selected_idxs:
            pil = Image.fromarray(images[idx]).convert("RGB")
            img_hash = compute_image_pil_hash(pil)
            if not allow_duplicates and img_hash in existing_hashes:
                skipped_dups += 1
                continue
            existing_hashes.add(img_hash)

            sample_id = f"al-{uuid.uuid4().hex[:10]}"
            fname = f"{sample_id}.png"
            full_path = out_dir / fname
            pil.save(full_path, format="PNG")

            m = meta_map[idx]
            pred_idx = int(preds[idx])
            pred_cls = class_names[pred_idx]
            oracle_cls = class_names[int(oracle_labels[idx])] if oracle_labels is not None else None
            probs_list = [
                {"class_name": class_names[c], "probability": round(float(probs[idx, c]), 5)}
                for c in range(len(class_names))
            ]

            self.db.execute(
                """
                INSERT INTO labeling_queue (
                    sample_id, batch_id, source_image_path, preview_path, image_hash,
                    dataset_origin, model_version, predicted_class, predicted_index,
                    confidence, entropy, margin, uncertainty_score, diversity_score,
                    selection_strategy, selection_reason, probabilities_json,
                    status, oracle_label_hidden, selected_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?)
                """,
                (
                    sample_id,
                    batch_id,
                    str(full_path),
                    f"/api/files/active_learning/{fname}",
                    img_hash,
                    dataset_origin,
                    model_version,
                    pred_cls,
                    pred_idx,
                    round(m["confidence"], 5),
                    round(m["entropy"], 5),
                    round(m["margin"], 5),
                    round(m["uncertainty_score"], 5),
                    round(m["diversity_score"], 5),
                    strat,
                    m["reason"],
                    to_json(probs_list),
                    oracle_cls,
                    utc_now(),
                ),
            )
            queued_items.append(
                {
                    "sample_id": sample_id,
                    "predicted_class": pred_cls,
                    "confidence": round(m["confidence"], 4),
                    "uncertainty_score": round(m["uncertainty_score"], 4),
                    "diversity_score": round(m["diversity_score"], 4),
                    "selection_reason": m["reason"],
                    "preview_url": f"/api/files/active_learning/{fname}",
                }
            )

        self._record(
            "select_samples",
            f"Selected {len(queued_items)}/{len(images)} samples ({ratio * 100:.0f}% budget, strategy={strat}, skipped_dups={skipped_dups}) into labeling queue.",
            status="success",
            metadata={"queued": len(queued_items), "pool_size": len(images), "budget_ratio": ratio, "strategy": strat},
        )
        return {
            "pool_size": int(len(images)),
            "requested_budget": budget_count,
            "budget_ratio": ratio,
            "strategy": strat,
            "queued_count": len(queued_items),
            "skipped_duplicates": skipped_dups,
            "items": queued_items,
        }
