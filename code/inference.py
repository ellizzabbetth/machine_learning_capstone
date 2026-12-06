
"""
inference.py - SageMaker PyTorch inference handler for pneumonia classification.
Supports VGG-16, DenseNet-121, and ResNet-50 checkpoints saved as best_model.pt.
"""
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


def _build_model(backbone_name: str, dropout: float = 0.5) -> nn.Module:
    backbone = (backbone_name or "vgg16").lower()
    if backbone == "vgg16":
        model = models.vgg16(weights=None)
        in_features = model.classifier[-1].in_features
        model.classifier[-2] = nn.Dropout(p=dropout)
        model.classifier[-1] = nn.Linear(in_features, 1)
    elif backbone == "densenet121":
        model = models.densenet121(weights=None)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
    elif backbone == "resnet50":
        model = models.resnet50(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
    else:
        raise ValueError(f"Unsupported backbone in checkpoint: {backbone_name}")
    return model


def _build_transform(img_size: int = 224) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def model_fn(model_dir: str):
    model_path = Path(model_dir)
    ckpt_file = model_path / "best_model.pt"
    if not ckpt_file.exists():
        matches = list(model_path.rglob("*.pt"))
        if not matches:
            raise FileNotFoundError(f"No .pt checkpoint found in {model_dir}")
        ckpt_file = matches[0]

    meta_file = model_path / "metadata.json"
    meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_file, map_location=device)

    state_dict = ckpt.get("model_state_dict", ckpt)
    backbone = ckpt.get("backbone") or meta.get("backbone") or "vgg16"
    img_size = int(ckpt.get("img_size") or meta.get("img_size") or 224)
    threshold = float(ckpt.get("threshold", meta.get("threshold", 0.5)))

    model = _build_model(backbone)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return {
        "model": model,
        "device": device,
        "transform": _build_transform(img_size),
        "threshold": threshold,
        "backbone": backbone,
        "img_size": img_size,
    }


def _image_from_bytes(payload: bytes) -> Image.Image:
    # Reject raw DICOM files early if DICOM magic bytes are present
    if len(payload) > 132 and payload[128:132] == b"DICM":
        raise ValueError("DICOM input received; convert to PNG/JPEG before inference.")
    img = Image.open(io.BytesIO(payload))
    img.load()
    return img.convert("RGB")


def input_fn(request_body, content_type: str = "application/x-image"):
    ctype = (content_type or "").lower()
    if isinstance(request_body, (bytes, bytearray)):
        raw = bytes(request_body)
        if "json" in ctype:
            obj = json.loads(raw.decode("utf-8"))
            if "image_bytes" in obj:
                import base64
                return _image_from_bytes(base64.b64decode(obj["image_bytes"]))
            if "array" in obj:
                arr = np.asarray(obj["array"], dtype=np.uint8)
                return Image.fromarray(arr).convert("RGB")
        return _image_from_bytes(raw)

    if isinstance(request_body, Image.Image):
        return request_body.convert("RGB")

    raise ValueError(f"Unsupported input type ({type(request_body)}) or content_type ({content_type})")


@torch.no_grad()
def predict_fn(input_data, bundle: dict):
    model = bundle["model"]
    device = bundle["device"]
    transform = bundle["transform"]
    threshold = float(bundle.get("threshold", 0.5))

    tensor = transform(input_data).unsqueeze(0).to(device)
    logit = model(tensor).squeeze()
    prob = float(torch.sigmoid(logit).item())
    pred = int(prob >= threshold)

    return {
        "probability": prob,
        "prediction": pred,
        "threshold": threshold,
    }


def output_fn(prediction_output: dict, accept: str = "application/json"):
    return json.dumps(prediction_output), "application/json"