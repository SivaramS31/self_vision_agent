from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torchvision import models


def build_resnet18_classifier(
    num_classes: int = 10,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    try:
        model = models.resnet18(weights=weights)
    except Exception:
        # Offline fallback if pretrained weights cannot be downloaded
        model = models.resnet18(weights=None)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, num_classes),
    )
    return model


def save_checkpoint(
    model: nn.Module,
    path: Path,
    class_names: List[str],
    version: str,
    image_size: int,
    extra: Optional[Dict] = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": version,
        "architecture": "resnet18",
        "class_names": class_names,
        "num_classes": len(class_names),
        "image_size": image_size,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "extra": extra or {},
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)
    return path


def load_checkpoint(path: Path, device: str = "cpu") -> Tuple[nn.Module, Dict]:
    if not path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    num_classes = int(ckpt.get("num_classes", 10))
    model = build_resnet18_classifier(num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device)
    model.eval()
    return model, ckpt


def extract_features_from_resnet(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Extract 512-d penultimate features from a ResNet18 classifier."""
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)
    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)
    x = model.avgpool(x)
    return torch.flatten(x, 1)


_drift_encoder_cache: Optional[nn.Module] = None
_drift_encoder_device: Optional[str] = None
_drift_encoder_lock = threading.Lock()


def get_pretrained_embedding_extractor(device: str = "cpu") -> nn.Module:
    """Singleton frozen pretrained ResNet18 backbone for unbiased drift embeddings."""
    global _drift_encoder_cache, _drift_encoder_device
    with _drift_encoder_lock:
        if _drift_encoder_cache is None or _drift_encoder_device != device:
            try:
                enc = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception:
                enc = models.resnet18(weights=None)
            enc.fc = nn.Identity()
            enc.to(device)
            enc.eval()
            for p in enc.parameters():
                p.requires_grad = False
            _drift_encoder_cache = enc
            _drift_encoder_device = device
        return _drift_encoder_cache
