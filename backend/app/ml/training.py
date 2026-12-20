from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from .dataset_registry import get_eval_transform
from .model_factory import extract_features_from_resnet


def compute_entropy(probs: np.ndarray) -> np.ndarray:
    p = np.clip(probs, 1e-12, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def train_model(
    model: nn.Module,
    train_dataset: Dataset,
    val_dataset: Optional[Dataset],
    device: str = "cpu",
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 5e-4,
    weight_decay: float = 1e-4,
    progress_callback: Optional[Callable[[int, int, float, Optional[float], str], None]] = None,
) -> Dict[str, Any]:
    """Train or fine-tune a ResNet18 model and return loss/val accuracy history."""
    model.to(device)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    train_loader = DataLoader(
        train_dataset,
        batch_size=min(batch_size, max(8, len(train_dataset))),
        shuffle=True,
        num_workers=0,
        pin_memory=(device == "cuda"),
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=min(batch_size * 2, max(16, len(val_dataset))),
            shuffle=False,
            num_workers=0,
            pin_memory=(device == "cuda"),
        )
        if val_dataset is not None and len(val_dataset) > 0
        else None
    )

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss()

    loss_history: List[float] = []
    val_acc_history: List[float] = []
    best_state = None
    best_val_acc = -1.0
    t0 = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        total_items = 0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item()) * len(yb)
            total_items += len(yb)

        scheduler.step()
        avg_loss = running_loss / max(total_items, 1)
        loss_history.append(round(avg_loss, 5))

        val_acc: Optional[float] = None
        if val_loader is not None:
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for xb, yb in val_loader:
                    xb = xb.to(device, non_blocking=True)
                    yb = yb.to(device, non_blocking=True)
                    logits = model(xb)
                    preds = torch.argmax(logits, dim=1)
                    correct += int((preds == yb).sum().item())
                    total += len(yb)
            val_acc = round(correct / max(total, 1), 5)
            val_acc_history.append(val_acc)
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            val_acc_history.append(0.0)

        msg = f"Epoch {epoch}/{epochs} — loss: {avg_loss:.4f}" + (
            f", val_acc: {val_acc * 100:.2f}%" if val_acc is not None else ""
        )
        if progress_callback:
            progress_callback(epoch, epochs, avg_loss, val_acc, msg)

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    duration = round(time.perf_counter() - t0, 2)
    return {
        "train_loss_history": loss_history,
        "val_acc_history": val_acc_history,
        "best_val_acc": round(max(best_val_acc, 0.0), 5),
        "final_loss": loss_history[-1] if loss_history else 0.0,
        "duration_sec": duration,
        "epochs": epochs,
    }


@torch.no_grad()
def predict_dataset(
    model: nn.Module,
    dataset: Dataset,
    device: str = "cpu",
    batch_size: int = 128,
    return_embeddings: bool = False,
) -> Dict[str, Any]:
    """Run batch inference on a dataset, tracking per-image latency."""
    model.to(device)
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    all_probs: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    all_embs: List[np.ndarray] = []
    total_ms = 0.0
    total_samples = 0

    for xb, yb in loader:
        xb = xb.to(device)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if return_embeddings:
            feats = extract_features_from_resnet(model, xb)
            logits = model.fc(feats)
            all_embs.append(feats.detach().cpu().numpy())
        else:
            logits = model(xb)
        probs = F.softmax(logits, dim=1)
        if device == "cuda":
            torch.cuda.synchronize()
        total_ms += (time.perf_counter() - t0) * 1000.0
        total_samples += len(xb)
        probs_np = probs.detach().cpu().numpy()
        all_probs.append(probs_np)
        all_preds.append(np.argmax(probs_np, axis=1))
        all_labels.append(yb.numpy())

    probs_arr = np.concatenate(all_probs, axis=0) if all_probs else np.empty((0, 10))
    preds_arr = np.concatenate(all_preds, axis=0) if all_preds else np.empty((0,), dtype=np.int64)
    labels_arr = np.concatenate(all_labels, axis=0) if all_labels else np.empty((0,), dtype=np.int64)
    conf_arr = np.max(probs_arr, axis=1) if len(probs_arr) else np.empty((0,))
    ent_arr = compute_entropy(probs_arr) if len(probs_arr) else np.empty((0,))

    out: Dict[str, Any] = {
        "probs": probs_arr,
        "preds": preds_arr,
        "labels": labels_arr,
        "confidences": conf_arr,
        "entropies": ent_arr,
        "avg_latency_ms": round(total_ms / max(total_samples, 1), 3),
        "total_samples": total_samples,
    }
    if return_embeddings:
        out["embeddings"] = np.concatenate(all_embs, axis=0) if all_embs else np.empty((0, 512))
    return out


@torch.no_grad()
def extract_embeddings(
    encoder: nn.Module,
    dataset: Dataset,
    device: str = "cpu",
    batch_size: int = 128,
) -> np.ndarray:
    """Extract normalized 512-d embeddings using a feature extractor network."""
    encoder.to(device)
    encoder.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    feats: List[np.ndarray] = []
    for xb, _ in loader:
        xb = xb.to(device)
        z = encoder(xb)
        if z.ndim > 2:
            z = torch.flatten(z, 1)
        feats.append(z.detach().cpu().numpy())
    return np.concatenate(feats, axis=0) if feats else np.empty((0, 512))


def evaluate_predictions(
    preds: np.ndarray,
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    avg_latency_ms: float = 0.0,
) -> Dict[str, Any]:
    num_classes = len(class_names)
    acc = float(np.mean(preds == labels)) if len(labels) else 0.0
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), average="macro", zero_division=0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), average="weighted", zero_division=0
    )
    cm = confusion_matrix(labels, preds, labels=list(range(num_classes)))

    per_class: List[Dict[str, Any]] = []
    per_class_p, per_class_r, per_class_f1, per_class_sup = precision_recall_fscore_support(
        labels, preds, labels=list(range(num_classes)), average=None, zero_division=0
    )
    for i, cname in enumerate(class_names):
        mask = labels == i
        c_acc = float(np.mean(preds[mask] == labels[mask])) if np.any(mask) else 0.0
        per_class.append(
            {
                "class_index": i,
                "class_name": cname,
                "accuracy": round(c_acc, 4),
                "precision": round(float(per_class_p[i]), 4),
                "recall": round(float(per_class_r[i]), 4),
                "f1": round(float(per_class_f1[i]), 4),
                "support": int(per_class_sup[i]),
            }
        )

    avg_conf = float(np.mean(np.max(probs, axis=1))) if len(probs) else 0.0
    return {
        "accuracy": round(acc, 4),
        "precision_macro": round(float(precision), 4),
        "recall_macro": round(float(recall), 4),
        "f1_macro": round(float(f1), 4),
        "f1_weighted": round(float(wf1), 4),
        "avg_confidence": round(avg_conf, 4),
        "avg_latency_ms": round(avg_latency_ms, 3),
        "num_samples": int(len(labels)),
        "per_class": per_class,
        "min_class_accuracy": round(min((c["accuracy"] for c in per_class), default=0.0), 4),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }


def evaluate_model_on_dataset(
    model: nn.Module,
    dataset: Dataset,
    class_names: List[str],
    device: str = "cpu",
    batch_size: int = 128,
) -> Dict[str, Any]:
    out = predict_dataset(model, dataset, device=device, batch_size=batch_size, return_embeddings=False)
    return evaluate_predictions(out["preds"], out["labels"], out["probs"], class_names, out["avg_latency_ms"])


@torch.no_grad()
def predict_single_pil(
    model: nn.Module,
    pil_image: Image.Image,
    class_names: List[str],
    image_size: int = 96,
    device: str = "cpu",
) -> Dict[str, Any]:
    model.to(device)
    model.eval()
    tf = get_eval_transform(image_size)
    tensor = tf(pil_image.convert("RGB")).unsqueeze(0).to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    logits = model(tensor)
    probs = F.softmax(logits, dim=1)[0]
    if device == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    probs_np = probs.detach().cpu().numpy()
    pred_idx = int(np.argmax(probs_np))
    ent = float(compute_entropy(probs_np))
    return {
        "predicted_index": pred_idx,
        "predicted_class": class_names[pred_idx],
        "confidence": round(float(probs_np[pred_idx]), 5),
        "entropy": round(ent, 5),
        "latency_ms": round(latency_ms, 3),
        "probabilities": [
            {"class_name": class_names[i], "probability": round(float(probs_np[i]), 5)}
            for i in range(len(class_names))
        ],
    }
