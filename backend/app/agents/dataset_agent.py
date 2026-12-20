from __future__ import annotations

import shutil
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ..config import get_settings
from ..database import to_json, utc_now
from ..ml.dataset_registry import (
    get_class_names,
    load_locked_test_hashes,
    load_split,
)
from ..ml.drift_simulator import compute_image_pil_hash
from .base import BaseAgent


class DatasetManagementAgent(BaseAgent):
    """Agent 5: Manages versioned datasets, validates images, blocks duplicates & test-set leakage."""

    name = "DatasetManagementAgent"
    role = "Dataset versioning, replay buffer assembly, duplicate & test-leakage prevention"

    def __init__(self, db=None) -> None:
        super().__init__(db=db)
        self.settings = get_settings()

    def validate_and_register_label(
        self,
        sample_id: str,
        label: str,
        label_source: str = "human",
    ) -> Dict[str, Any]:
        class_names = get_class_names()
        if label not in class_names:
            raise ValueError(f"Invalid label '{label}'. Must be one of {class_names}.")
        label_idx = class_names.index(label)

        qrow = self.db.fetch_one("SELECT * FROM labeling_queue WHERE sample_id = ?", (sample_id,))
        if not qrow:
            raise ValueError(f"Sample '{sample_id}' not found in labeling queue.")

        src_path = Path(qrow["source_image_path"])
        if not src_path.exists():
            raise FileNotFoundError(f"Image file missing on disk: {src_path}")

        # Validate image readability and dimensions
        with Image.open(src_path) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            if w < 8 or h < 8:
                raise ValueError(f"Image dimensions ({w}x{h}) are too small.")
            img_hash = compute_image_pil_hash(im_rgb)

        # Anti-leakage guard: reject any image matching fixed test datasets
        locked = load_locked_test_hashes()
        if img_hash in locked:
            self._record(
                "anti_leakage_block",
                f"Blocked sample {sample_id}: hash matches locked fixed test dataset!",
                status="error",
                metadata={"sample_id": sample_id, "image_hash": img_hash},
            )
            raise ValueError("Leakage protection triggered: image matches the fixed test dataset and cannot be added to training.")

        # Duplicate check in labeled_images
        dup = self.db.fetch_one("SELECT sample_id FROM labeled_images WHERE image_hash = ? AND sample_id != ?", (img_hash, sample_id))
        if dup:
            raise ValueError(f"Duplicate image already labeled under sample_id '{dup['sample_id']}'.")

        dest_dir = self.settings.images_dir / "labeled"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / f"{sample_id}.png"
        shutil.copy2(src_path, dest_path)

        now = utc_now()
        self.db.execute(
            """
            UPDATE labeling_queue
            SET status = 'labeled', assigned_label = ?, assigned_index = ?, labeled_at = ?
            WHERE sample_id = ?
            """,
            (label, label_idx, now, sample_id),
        )
        existing_lbl = self.db.fetch_one("SELECT id FROM labeled_images WHERE sample_id = ?", (sample_id,))
        if existing_lbl:
            self.db.execute(
                "UPDATE labeled_images SET label = ?, label_index = ?, image_path = ? WHERE sample_id = ?",
                (label, label_idx, str(dest_path), sample_id),
            )
        else:
            self.db.execute(
                """
                INSERT INTO labeled_images (
                    sample_id, image_path, image_hash, label, label_index,
                    label_source, origin_batch, dataset_version, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    sample_id,
                    str(dest_path),
                    img_hash,
                    label,
                    label_idx,
                    label_source,
                    qrow.get("batch_id"),
                    to_json({"width": w, "height": h, "predicted_class": qrow.get("predicted_class"), "confidence": qrow.get("confidence")}),
                    now,
                ),
            )

        self._record(
            "save_label",
            f"Saved verified {label_source} label '{label}' for sample {sample_id} (leakage check passed).",
            status="success",
            metadata={"sample_id": sample_id, "label": label, "source": label_source},
        )
        return {"sample_id": sample_id, "label": label, "label_index": label_idx, "image_hash": img_hash}

    def build_retraining_dataset(
        self,
        replay_ratio: float = 0.5,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Combine validated newly labeled samples with stratified replay from original_train.

        Creates a new dataset_version record. Fixed test sets are NEVER touched.
        """
        labeled_rows = self.db.fetch_all("SELECT * FROM labeled_images ORDER BY id ASC")
        file_paths = [r["image_path"] for r in labeled_rows if Path(r["image_path"]).exists()]
        file_labels = [int(r["label_index"]) for r in labeled_rows if Path(r["image_path"]).exists()]

        orig_imgs, orig_lbls = load_split("original_train")
        n_replay = max(min(len(orig_imgs), int(round(len(orig_imgs) * replay_ratio))), min(len(orig_imgs), 400))
        rng = np.random.default_rng(seed)

        # Stratified replay selection so original classes stay well-represented (anti-forgetting)
        replay_idx_list: List[int] = []
        classes = np.unique(orig_lbls)
        per_cls = max(1, n_replay // len(classes))
        for c in classes:
            c_idx = np.where(orig_lbls == c)[0]
            take = min(per_cls, len(c_idx))
            replay_idx_list.extend(rng.choice(c_idx, size=take, replace=False).tolist())
        replay_idx = np.array(replay_idx_list, dtype=np.int64)
        rng.shuffle(replay_idx)

        replay_imgs = orig_imgs[replay_idx]
        replay_lbls = orig_lbls[replay_idx]

        # Repeat newly labeled samples slightly when small so fine-tuning adapts effectively without drowning replay
        aug_paths = list(file_paths)
        aug_labels = list(file_labels)
        if 0 < len(file_paths) < len(replay_imgs) // 2:
            repeat = min(8, max(2, int(round((0.35 * len(replay_imgs)) / len(file_paths)))))
            aug_paths = file_paths * repeat
            aug_labels = file_labels * repeat

        ds_version = f"ds-v{self._next_minor_version()}"
        val_imgs, val_lbls = load_split("original_val")
        ot_imgs, _ = load_split("fixed_original_test")
        dt_imgs, _ = load_split("fixed_drifted_test")

        self.db.execute(
            """
            INSERT INTO dataset_versions (
                version, dataset_name, parent_version, orig_train_count, new_labeled_count,
                val_count, fixed_orig_test_count, fixed_drift_test_count, manifest_path,
                test_hashes_locked, notes, created_at
            ) VALUES (?, ?, 'ds-v1.0.0', ?, ?, ?, ?, ?, NULL, 1, ?, ?)
            """,
            (
                ds_version,
                self.settings.dataset_name,
                int(len(replay_imgs)),
                int(len(file_paths)),
                int(len(val_imgs)),
                int(len(ot_imgs)),
                int(len(dt_imgs)),
                f"Replay ({replay_ratio*100:.0f}%) + {len(file_paths)} verified new labels (effective weight={len(aug_paths)})",
                utc_now(),
            ),
        )

        self._record(
            "build_retraining_dataset",
            f"Built dataset {ds_version}: {len(replay_imgs)} replay + {len(file_paths)} unique new labels (effective={len(aug_paths)}).",
            status="success",
            metadata={"dataset_version": ds_version, "replay_count": len(replay_imgs), "new_labeled_count": len(file_paths)},
        )
        return {
            "dataset_version": ds_version,
            "replay_images": replay_imgs,
            "replay_labels": replay_lbls,
            "new_file_paths": aug_paths,
            "new_file_labels": aug_labels,
            "unique_new_count": len(file_paths),
            "replay_count": int(len(replay_imgs)),
            "effective_total": int(len(replay_imgs) + len(aug_paths)),
        }

    def _next_minor_version(self) -> str:
        cnt = self.db.fetch_one("SELECT COUNT(*) AS c FROM dataset_versions")
        return f"1.{int(cnt['c']) if cnt else 1}.0"

    def get_summary(self) -> Dict[str, Any]:
        versions = self.db.fetch_all("SELECT * FROM dataset_versions ORDER BY id DESC LIMIT 10")
        labeled_cnt = self.db.fetch_one("SELECT COUNT(*) AS c FROM labeled_images")
        pending_cnt = self.db.fetch_one("SELECT COUNT(*) AS c FROM labeling_queue WHERE status = 'pending'")
        return {
            "versions": versions,
            "unique_labeled_count": int(labeled_cnt["c"]) if labeled_cnt else 0,
            "pending_queue_count": int(pending_cnt["c"]) if pending_cnt else 0,
        }
