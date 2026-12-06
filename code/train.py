"""
train.py - PyTorch training script with Average Precision (PR-AUC) early stopping,
pos_weight class weighting, per-epoch negative resampling, and 10 + 10 staging.
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True   # fixed 224x224 input: let cuDNN pick the fastest kernels


class ChestXrayDataset(Dataset):
    def __init__(self, df: pd.DataFrame, img_dir: Path, transform=None):
        self.df = df.reset_index(drop=True)
        self.img_dir = img_dir
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(self.img_dir / row["Image Index"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return img, label


def build_transforms(img_size: int, is_train: bool):
    if is_train:
        return transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])


def build_model(backbone_name: str, pretrained: bool = True, dropout: float = 0.5):
    weights = "DEFAULT" if pretrained else None
    if backbone_name == "vgg16":
        model = models.vgg16(weights=weights)
        in_features = model.classifier[-1].in_features
        model.classifier[-2] = nn.Dropout(p=dropout)
        model.classifier[-1] = nn.Linear(in_features, 1)
    elif backbone_name == "densenet121":
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
    elif backbone_name == "resnet50":
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, 1))
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")
    return model


def set_stage_trainable(model, backbone_name: str, stage: int):
    for param in model.parameters():
        param.requires_grad = False

    if backbone_name == "vgg16":
        for param in model.classifier.parameters():
            param.requires_grad = True
        if stage >= 2:
            for layer in list(model.features.children())[24:]:
                for param in layer.parameters():
                    param.requires_grad = True
    elif backbone_name == "densenet121":
        for param in model.classifier.parameters():
            param.requires_grad = True
        if stage >= 2:
            for name, param in model.features.named_parameters():
                if any(k in name for k in ("denseblock3", "denseblock4", "norm5", "transition3")):
                    param.requires_grad = True
    elif backbone_name == "resnet50":
        for param in model.fc.parameters():
            param.requires_grad = True
        if stage >= 2:
            for name, param in model.named_parameters():
                if name.startswith(("layer3.", "layer4.")):
                    param.requires_grad = True


def sample_epoch_df(pool_df: pd.DataFrame, epoch_neg_ratio: float, epoch: int, seed: int) -> pd.DataFrame:
    pos = pool_df[pool_df["label"] == 1]
    neg = pool_df[pool_df["label"] == 0]
    if epoch_neg_ratio > 0 and len(pos) > 0 and len(neg) > 0:
        n_neg = min(len(neg), int(round(len(pos) * epoch_neg_ratio)))
        neg_sampled = neg.sample(n=n_neg, random_state=seed + epoch)
        return pd.concat([pos, neg_sampled], ignore_index=True).sample(frac=1, random_state=seed + epoch).reset_index(drop=True)
    return pool_df.sample(frac=1, random_state=seed + epoch).reset_index(drop=True)


def compute_pos_weight(epoch_df: pd.DataFrame, override_weight: float, neg_ratio_hint: float) -> float:
    if override_weight > 0:
        return float(override_weight)
    n_pos = int((epoch_df["label"] == 1).sum())
    n_neg = int((epoch_df["label"] == 0).sum())
    if n_pos > 0 and n_neg > 0:
        return float(n_neg / n_pos)
    return float(neg_ratio_hint if neg_ratio_hint > 0 else 1.0)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    prec, rec, thresh = precision_recall_curve(y_true, y_prob)
    if len(thresh) == 0:
        return 0.5
    f1s = 2 * prec[:-1] * rec[:-1] / np.maximum(prec[:-1] + rec[:-1], 1e-12)
    return float(thresh[int(np.argmax(f1s))])


def train_one_epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    use_amp = scaler.is_enabled()
    total_loss, n_samples = torch.zeros((), device=device), 0
    for x, y in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.to(device, non_blocking=True).unsqueeze(1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        loss = criterion(logits.float(), y)      # loss in fp32
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        bs = y.size(0)
        total_loss += loss.detach() * bs          # no per-batch GPU sync
        n_samples += bs
    return float(total_loss) / max(1, n_samples)


@torch.inference_mode()
def evaluate(model, loader, criterion, device, use_amp=False):
    model.eval()
    total_loss, n_samples = 0.0, 0
    all_probs, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        y_col = y.to(device, non_blocking=True).unsqueeze(1)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        logits = logits.float()
        loss = criterion(logits, y_col)
        probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
        bs = y.size(0)
        total_loss += loss.item() * bs
        n_samples += bs
        all_probs.append(probs)
        all_labels.append(y.numpy())

    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probs)
    ap = float(average_precision_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    best_thresh = find_best_f1_threshold(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5

    return {
        "loss": total_loss / max(1, n_samples),
        "val_ap": ap,
        "val_auc": auc,
        "best_thresh": best_thresh,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "/opt/ml/input/data/train"))
    p.add_argument("--val-dir", default=os.environ.get("SM_CHANNEL_VAL", "/opt/ml/input/data/val"))
    p.add_argument("--output-dir", default=os.environ.get("SM_MODEL_DIR", "/opt/ml/model"))
    p.add_argument("--backbone", choices=["vgg16", "densenet121", "resnet50"], default="vgg16")
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--head-epochs", "--epochs-head", dest="head_epochs", type=int, default=10)
    p.add_argument("--fine-tune-epochs", "--epochs-finetune", dest="fine_tune_epochs", type=int, default=10)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-finetune", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--epoch-neg-ratio", type=float, default=10.0)
    p.add_argument("--pos-weight", type=float, default=0.0)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 2))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", type=int, default=1, help="1 = mixed precision on GPU (faster, less memory)")
    return p.parse_args()


def main():
    a = parse_args()
    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(a.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_pool_df = pd.read_csv(Path(a.train_dir) / "manifest.csv")
    val_df = pd.read_csv(Path(a.val_dir) / "manifest.csv")

    val_ds = ChestXrayDataset(val_df, Path(a.val_dir) / "images", transform=build_transforms(a.img_size, False))
    val_loader = DataLoader(
        val_ds, batch_size=a.batch_size, shuffle=False,
        num_workers=a.workers, pin_memory=torch.cuda.is_available(),
        persistent_workers=a.workers > 0,          # val workers are reused every epoch
        prefetch_factor=4 if a.workers > 0 else None,
    )

    model = build_model(a.backbone, pretrained=True, dropout=a.dropout)
    model = model.to(device).to(memory_format=torch.channels_last)
    use_amp = bool(a.amp) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best_val_ap = -1.0
    best_epoch = 0
    best_threshold = 0.5
    epochs_without_improvement = 0
    history = []

    total_epochs = a.head_epochs + a.fine_tune_epochs
    current_stage = None
    optimizer = None

    for epoch in range(1, total_epochs + 1):
        stage = 1 if epoch <= a.head_epochs else 2
        if stage != current_stage:
            current_stage = stage
            set_stage_trainable(model, a.backbone, stage)
            lr = a.lr_head if stage == 1 else a.lr_finetune
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=a.weight_decay)
            print(f"=== Entering Stage {stage} (lr={lr}) ===", flush=True)

        epoch_df = sample_epoch_df(train_pool_df, a.epoch_neg_ratio, epoch, a.seed)
        pos_w_val = compute_pos_weight(epoch_df, a.pos_weight, a.epoch_neg_ratio)
        pos_weight_tensor = torch.tensor([pos_w_val], dtype=torch.float32, device=device)

        train_criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        val_criterion = nn.BCEWithLogitsLoss()

        train_ds = ChestXrayDataset(epoch_df, Path(a.train_dir) / "images", transform=build_transforms(a.img_size, True))
        train_loader = DataLoader(
            train_ds, batch_size=a.batch_size, shuffle=True,
            num_workers=a.workers, pin_memory=torch.cuda.is_available(),
            prefetch_factor=4 if a.workers > 0 else None,
        )

        tr_loss = train_one_epoch(model, train_loader, train_criterion, optimizer, device, scaler)
        val_metrics = evaluate(model, val_loader, val_criterion, device, use_amp)

        improved = val_metrics["val_ap"] > (best_val_ap + a.min_delta)
        if improved:
            best_val_ap = val_metrics["val_ap"]
            best_epoch = epoch
            best_threshold = val_metrics["best_thresh"]
            epochs_without_improvement = 0
            torch.save({
                "epoch": epoch,
                "stage": stage,
                "backbone": a.backbone,
                "img_size": a.img_size,
                "best_val_ap": best_val_ap,
                "val_auc": val_metrics["val_auc"],
                "threshold": best_threshold,
                "pos_weight": pos_w_val,
                "model_state_dict": model.state_dict(),
            }, out_dir / "best_model.pt")
        else:
            epochs_without_improvement += 1

        rec = {
            "epoch": epoch,
            "stage": stage,
            "train_rows": len(epoch_df),
            "pos_weight": round(pos_w_val, 4),
            "train_loss": round(tr_loss, 5),
            "val_loss": round(val_metrics["loss"], 5),
            "val_ap": round(val_metrics["val_ap"], 5),
            "val_auc": round(val_metrics["val_auc"], 5),
            "val_best_thresh": round(val_metrics["best_thresh"], 5),
            "best_val_ap": round(best_val_ap, 5),
            "improved": improved,
        }
        history.append(rec)
        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} [S{stage}] "
            f"loss={tr_loss:.4f} val_loss={val_metrics['loss']:.4f} "
            f"val_AP={val_metrics['val_ap']:.4f} val_AUC={val_metrics['val_auc']:.4f} "
            f"(best_AP={best_val_ap:.4f} @ ep{best_epoch}){' *' if improved else ''}",
            flush=True,
        )

        if epochs_without_improvement >= a.patience:
            print(f"Early stopping at epoch {epoch} (best_AP={best_val_ap:.4f} @ ep{best_epoch}).", flush=True)
            break

    metadata = {
        "backbone": a.backbone,
        "img_size": a.img_size,
        "best_epoch": best_epoch,
        "best_val_ap": best_val_ap,
        "threshold": best_threshold,
        "stopping_metric": "val_ap",
        "history": history,
    }
    with open(out_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    import sys
    if "ipykernel" in sys.modules:
        print("train.py is a SageMaker training script: estimator.fit() launches it. "
              "It is not meant to be run inside the notebook.")
    else:
        main()
