from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import datasets, transforms

from ..config import get_settings
from ..database import get_db, to_json, utc_now
from .drift_simulator import apply_drift_to_array, compute_array_hash

CIFAR10_CLASSES = [
    "Airplane",
    "Automobile",
    "Bird",
    "Cat",
    "Deer",
    "Dog",
    "Frog",
    "Horse",
    "Ship",
    "Truck",
]

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_eval_transform(image_size: Optional[int] = None) -> transforms.Compose:
    size = image_size or get_settings().image_size
    return transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def get_train_transform(image_size: Optional[int] = None, augment: bool = True) -> transforms.Compose:
    size = image_size or get_settings().image_size
    ops: List[Any] = [transforms.Resize((size, size))]
    if augment:
        ops.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomCrop(size, padding=max(4, size // 12), padding_mode="reflect"),
            ]
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
    return transforms.Compose(ops)


class ArrayImageDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform: Optional[transforms.Compose] = None):
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.fromarray(self.images[idx])
        if self.transform:
            img = self.transform(img)
        return img, int(self.labels[idx])


class MixedImageDataset(Dataset):
    """Combines numpy arrays (replay data) with file paths (newly labeled samples)."""

    def __init__(
        self,
        arrays: Optional[np.ndarray] = None,
        array_labels: Optional[np.ndarray] = None,
        file_paths: Optional[Sequence[str]] = None,
        file_labels: Optional[Sequence[int]] = None,
        transform: Optional[transforms.Compose] = None,
    ):
        self.arrays = arrays if arrays is not None else np.empty((0, 32, 32, 3), dtype=np.uint8)
        self.array_labels = np.asarray(array_labels, dtype=np.int64) if array_labels is not None else np.empty((0,), dtype=np.int64)
        self.file_paths = list(file_paths or [])
        self.file_labels = [int(x) for x in (file_labels or [])]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.arrays) + len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if idx < len(self.arrays):
            img = Image.fromarray(self.arrays[idx]).convert("RGB")
            label = int(self.array_labels[idx])
        else:
            fidx = idx - len(self.arrays)
            img = Image.open(self.file_paths[fidx]).convert("RGB")
            label = self.file_labels[fidx]
        if self.transform:
            img = self.transform(img)
        return img, label


def _stratified_split(labels: np.ndarray, sizes: List[int], seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    per_class_indices = {int(c): rng.permutation(np.where(labels == c)[0]) for c in classes}
    pointers = {int(c): 0 for c in classes}
    groups: List[List[int]] = []

    for sz in sizes:
        bucket: List[int] = []
        base_per_cls = sz // len(classes)
        rem = sz % len(classes)
        for ci, c in enumerate(classes):
            c_int = int(c)
            take = base_per_cls + (1 if ci < rem else 0)
            start = pointers[c_int]
            end = start + take
            arr = per_class_indices[c_int]
            if end > len(arr):
                raise ValueError(f"Not enough samples in class {c_int} for requested split size {sz}.")
            bucket.extend(arr[start:end].tolist())
            pointers[c_int] = end
        rng.shuffle(bucket)
        groups.append(np.array(bucket, dtype=np.int64))
    return groups


def get_splits_dir() -> Path:
    d = get_settings().data_dir / "splits"
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_class_names() -> List[str]:
    meta_path = get_splits_dir() / "metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            if meta.get("class_names"):
                return list(meta["class_names"])
    return list(CIFAR10_CLASSES)


def is_dataset_prepared() -> bool:
    sdir = get_splits_dir()
    required = [
        "metadata.json",
        "original_train.npz",
        "original_val.npz",
        "incoming_pool.npz",
        "fixed_original_test.npz",
        "fixed_drifted_test.npz",
        "test_hashes.json",
    ]
    return all((sdir / r).exists() for r in required)


def prepare_cifar10_splits(force: bool = False) -> Dict[str, Any]:
    """Download CIFAR-10 and create strictly disjoint, reproducible splits.

    Guarantees fixed_original_test and fixed_drifted_test never overlap with training or incoming pool.
    """
    settings = get_settings()
    sdir = get_splits_dir()
    if not force and is_dataset_prepared():
        with open(sdir / "metadata.json", "r", encoding="utf-8") as f:
            return json.load(f)

    raw_dir = settings.data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    train_ds = datasets.CIFAR10(root=str(raw_dir), train=True, download=True)
    test_ds = datasets.CIFAR10(root=str(raw_dir), train=False, download=True)

    train_images = np.asarray(train_ds.data, dtype=np.uint8)
    train_labels = np.asarray(train_ds.targets, dtype=np.int64)
    test_images = np.asarray(test_ds.data, dtype=np.uint8)
    test_labels = np.asarray(test_ds.targets, dtype=np.int64)

    orig_train_sz = min(settings.orig_train_size, 40000)
    orig_val_sz = min(settings.orig_val_size, 5000)
    pool_sz = min(settings.incoming_pool_size, len(train_images) - orig_train_sz - orig_val_sz)

    idx_train, idx_val, idx_pool = _stratified_split(
        train_labels, [orig_train_sz, orig_val_sz, pool_sz], seed=settings.random_seed
    )

    orig_test_sz = min(settings.orig_test_size, 5000)
    drift_test_sz = min(settings.drift_test_size, len(test_images) - orig_test_sz)
    idx_orig_test, idx_drift_src = _stratified_split(
        test_labels, [orig_test_sz, drift_test_sz], seed=settings.random_seed + 101
    )

    # Save pristine splits
    np.savez_compressed(sdir / "original_train.npz", images=train_images[idx_train], labels=train_labels[idx_train])
    np.savez_compressed(sdir / "original_val.npz", images=train_images[idx_val], labels=train_labels[idx_val])
    np.savez_compressed(sdir / "incoming_pool.npz", images=train_images[idx_pool], labels=train_labels[idx_pool])
    np.savez_compressed(
        sdir / "fixed_original_test.npz", images=test_images[idx_orig_test], labels=test_labels[idx_orig_test]
    )

    # Fixed drifted test set (reproducible combined environmental shift)
    drift_src_imgs = test_images[idx_drift_src]
    drift_src_labels = test_labels[idx_drift_src]
    drifted_test_imgs, _ = apply_drift_to_array(
        drift_src_imgs, drift_type="combined", intensity=0.65, affected_ratio=1.0, seed=settings.random_seed + 999
    )
    np.savez_compressed(sdir / "fixed_drifted_test_clean.npz", images=drift_src_imgs, labels=drift_src_labels)
    np.savez_compressed(sdir / "fixed_drifted_test.npz", images=drifted_test_imgs, labels=drift_src_labels)

    # Lock hashes for both fixed test sets + clean source so anti-leakage agent can reject any duplicate
    locked_hashes = set()
    for arr in (test_images[idx_orig_test], drifted_test_imgs, drift_src_imgs):
        for im in arr:
            locked_hashes.add(compute_array_hash(im))
            # Also lock 64x64 resized hash to catch uploaded/re-encoded test images
            pil_64 = np.array(Image.fromarray(im).resize((64, 64), Image.BILINEAR), dtype=np.uint8)
            locked_hashes.add(compute_array_hash(pil_64))

    with open(sdir / "test_hashes.json", "w", encoding="utf-8") as f:
        json.dump({"locked_hashes": sorted(locked_hashes), "count": len(locked_hashes)}, f)

    meta = {
        "dataset_name": "cifar10",
        "class_names": CIFAR10_CLASSES,
        "num_classes": len(CIFAR10_CLASSES),
        "image_size": settings.image_size,
        "seed": settings.random_seed,
        "counts": {
            "original_train": int(len(idx_train)),
            "original_val": int(len(idx_val)),
            "incoming_pool": int(len(idx_pool)),
            "fixed_original_test": int(len(idx_orig_test)),
            "fixed_drifted_test": int(len(idx_drift_src)),
        },
        "fixed_drifted_test_spec": {"drift_type": "combined", "intensity": 0.65, "affected_ratio": 1.0},
        "prepared_at": utc_now(),
    }
    with open(sdir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    db = get_db()
    existing = db.fetch_one("SELECT id FROM dataset_versions WHERE version = ?", ("ds-v1.0.0",))
    if not existing:
        db.execute(
            """
            INSERT INTO dataset_versions (
                version, dataset_name, parent_version, orig_train_count, new_labeled_count,
                val_count, fixed_orig_test_count, fixed_drift_test_count, manifest_path,
                test_hashes_locked, notes, created_at
            ) VALUES (?, ?, NULL, ?, 0, ?, ?, ?, ?, 1, ?, ?)
            """,
            (
                "ds-v1.0.0",
                "cifar10",
                int(len(idx_train)),
                int(len(idx_val)),
                int(len(idx_orig_test)),
                int(len(idx_drift_src)),
                str(sdir / "metadata.json"),
                "Initial disjoint CIFAR-10 splits with locked test hashes",
                utc_now(),
            ),
        )
    db.log_agent_activity(
        "DatasetManagementAgent",
        "prepare_dataset",
        f"Prepared CIFAR-10 splits: train={len(idx_train)}, val={len(idx_val)}, pool={len(idx_pool)}, orig_test={len(idx_orig_test)}, drift_test={len(idx_drift_src)}",
        status="success",
        metadata=meta["counts"],
    )
    return meta


def load_split(split_name: str, max_samples: Optional[int] = None, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    if not is_dataset_prepared():
        prepare_cifar10_splits()
    sdir = get_splits_dir()
    mapping = {
        "original_train": sdir / "original_train.npz",
        "original_val": sdir / "original_val.npz",
        "incoming_pool": sdir / "incoming_pool.npz",
        "fixed_original_test": sdir / "fixed_original_test.npz",
        "fixed_drifted_test": sdir / "fixed_drifted_test.npz",
        "fixed_drifted_test_clean": sdir / "fixed_drifted_test_clean.npz",
    }
    if split_name not in mapping:
        raise ValueError(f"Unknown split '{split_name}'. Available: {list(mapping.keys())}")
    data = np.load(mapping[split_name])
    images = data["images"]
    labels = data["labels"]
    if max_samples is not None and max_samples < len(images):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(images), size=max_samples, replace=False)
        images = images[idx]
        labels = labels[idx]
    return images, labels


def load_locked_test_hashes() -> set:
    path = get_splits_dir() / "test_hashes.json"
    if not path.exists():
        return set()
    with open(path, "r", encoding="utf-8") as f:
        return set(json.load(f).get("locked_hashes", []))


def save_image_bytes_as_png(arr: np.ndarray, dest_path: Path) -> Path:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).convert("RGB").save(dest_path, format="PNG")
    return dest_path


def register_custom_imagefolder_dataset(folder_path: str, dataset_name: str = "custom") -> Dict[str, Any]:
    """Optional helper allowing users to switch to waste/fruit/defect ImageFolder datasets."""
    root = Path(folder_path)
    if not root.exists():
        raise FileNotFoundError(f"Custom dataset folder not found: {folder_path}")
    ds = datasets.ImageFolder(root=str(root))
    classes = list(ds.classes)
    imgs = []
    labels = []
    for path, lbl in ds.samples:
        im = Image.open(path).convert("RGB").resize((64, 64), Image.BILINEAR)
        imgs.append(np.array(im, dtype=np.uint8))
        labels.append(lbl)
    imgs_arr = np.stack(imgs)
    labels_arr = np.asarray(labels, dtype=np.int64)
    n = len(imgs_arr)
    if n < 50:
        raise ValueError("Custom ImageFolder dataset must contain at least 50 images.")
    rng = np.random.default_rng(get_settings().random_seed)
    perm = rng.permutation(n)
    n_tr = int(n * 0.5)
    n_val = int(n * 0.1)
    n_pool = int(n * 0.2)
    n_ot = int(n * 0.1)
    sdir = get_splits_dir()
    np.savez_compressed(sdir / "original_train.npz", images=imgs_arr[perm[:n_tr]], labels=labels_arr[perm[:n_tr]])
    np.savez_compressed(sdir / "original_val.npz", images=imgs_arr[perm[n_tr : n_tr + n_val]], labels=labels_arr[perm[n_tr : n_tr + n_val]])
    np.savez_compressed(sdir / "incoming_pool.npz", images=imgs_arr[perm[n_tr + n_val : n_tr + n_val + n_pool]], labels=labels_arr[perm[n_tr + n_val : n_tr + n_val + n_pool]])
    ot_imgs = imgs_arr[perm[n_tr + n_val + n_pool : n_tr + n_val + n_pool + n_ot]]
    ot_lbls = labels_arr[perm[n_tr + n_val + n_pool : n_tr + n_val + n_pool + n_ot]]
    np.savez_compressed(sdir / "fixed_original_test.npz", images=ot_imgs, labels=ot_lbls)
    dt_clean = imgs_arr[perm[n_tr + n_val + n_pool + n_ot :]]
    dt_lbls = labels_arr[perm[n_tr + n_val + n_pool + n_ot :]]
    dt_imgs, _ = apply_drift_to_array(dt_clean, "combined", 0.65, 1.0, seed=42)
    np.savez_compressed(sdir / "fixed_drifted_test_clean.npz", images=dt_clean, labels=dt_lbls)
    np.savez_compressed(sdir / "fixed_drifted_test.npz", images=dt_imgs, labels=dt_lbls)
    meta = {
        "dataset_name": dataset_name,
        "class_names": classes,
        "num_classes": len(classes),
        "image_size": get_settings().image_size,
        "counts": {
            "original_train": int(len(ot_imgs) * 0 + n_tr),
            "original_val": int(n_val),
            "incoming_pool": int(n_pool),
            "fixed_original_test": int(len(ot_imgs)),
            "fixed_drifted_test": int(len(dt_imgs)),
        },
        "prepared_at": utc_now(),
    }
    with open(sdir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta
