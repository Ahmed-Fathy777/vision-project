import gc
import hashlib
import os
import sys
import json
import time
import random
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# Configure local cache directories before importing Hugging Face / timm / torch
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache_m2"
HF_CACHE_DIR = CACHE_DIR / "hf_hub"
DATA_CACHE_DIR = CACHE_DIR / "pet_data"

CACHE_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
DATA_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

try:
    import timm
except ImportError as exc:
    raise ImportError("Please install timm: pip install timm") from exc

try:
    from sklearn.metrics import f1_score, confusion_matrix
except ImportError as exc:
    raise ImportError("Please install scikit-learn: pip install scikit-learn") from exc

import matplotlib.pyplot as plt


# ==============================================================================
# CONFIGURATION & REPRODUCIBILITY
# ==============================================================================
SEED = 42
IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
NUM_CLASSES = 37

M1_BEST_KNN = {
    "model": "M1 k-NN (backbone, K=9, cosine)",
    "val_acc": 0.8560,
    "val_f1": 0.8534,
    "test_acc": 0.8286,
    "test_f1": 0.8232,
}

# Maximum-speed CPU budget while keeping all Task 1 deliverables intact
MAX_TRIALS_PER_MODEL = 2
MAX_RANDOM_SEARCH_TRIALS = 3
EVAL_BATCH_SIZE = 16
MAX_EPOCHS_GRID = 3
PATIENCE_GRID = 1
MAX_EPOCHS_RS = 3
PATIENCE_RS = 1


try:
    import psutil
except ImportError:  # optional: pip install psutil
    psutil = None


def mem_str() -> str:
    if psutil is None:
        return ""
    return f" | RAM: this process {psutil.Process().memory_info().rss / 2**30:.1f} GB, system free {psutil.virtual_memory().available / 2**30:.1f} GB"


def log(msg: str) -> None:
    print(msg, flush=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    cpu_cnt = os.cpu_count() or 4
    torch.set_num_threads(max(1, min(4, cpu_cnt)))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    return torch.device("cpu")


def uses_channels_last(arch_name: str, device: torch.device) -> bool:
    return device.type == "cpu" and arch_name.startswith(("resnet", "convnext"))


# ==============================================================================
# DATASET LOADER (USES LOCAL CACHE FIRST, THEN SPLITS / TORCHVISION)
# ==============================================================================
BILINEAR_PIL = getattr(Image, "Resampling", Image).BILINEAR


class CachedPetDataset(Dataset):
    """Serves pre-resized uint8 images (N, H, W, 3) from a memory-mapped .npy file.

    JPEG decoding and resizing happen ONCE (see build_image_cache) instead of every epoch.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = torch.from_numpy(np.array(self.images[idx])).permute(2, 0, 1)  # uint8, CHW
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.labels[idx])


def build_image_cache(split_name: str, samples: List[Tuple[str, int]]) -> Tuple[np.ndarray, np.ndarray]:
    """Resize every image to IMG_SIZE x IMG_SIZE once and store it as a uint8 .npy (reused across runs)."""
    key = hashlib.md5("|".join(p for p, _ in samples).encode("utf-8")).hexdigest()[:8]
    path = DATA_CACHE_DIR / f"{split_name}_{IMG_SIZE}_{key}.npy"
    labels = np.array([lbl for _, lbl in samples], dtype=np.int64)

    if not path.exists():
        log(f"Building {IMG_SIZE}x{IMG_SIZE} uint8 cache for {split_name} ({len(samples)} images)...")
        tmp = path.with_name(path.stem + "_tmp.npy")
        arr = np.lib.format.open_memmap(str(tmp), mode="w+", dtype=np.uint8, shape=(len(samples), IMG_SIZE, IMG_SIZE, 3))
        for i, (p, _) in enumerate(samples):
            with Image.open(p) as im:
                arr[i] = np.asarray(im.convert("RGB").resize((IMG_SIZE, IMG_SIZE), BILINEAR_PIL))
        arr.flush()
        del arr
        tmp.replace(path)

    return np.load(path, mmap_mode="r"), labels


def load_m1_splits(splits_dir: Path) -> Dict[str, List[Tuple[str, int]]]:
    cached_splits_file = CACHE_DIR / "m1_splits_cache.json"
    if cached_splits_file.exists():
        raw_cache = json.loads(cached_splits_file.read_text(encoding="utf-8"))
        if all(k in raw_cache for k in ("train", "val", "test")):
            log(f"Loaded cached splits from: {cached_splits_file}")
            return {
                split_name: [(str(p), int(lbl)) for p, lbl in raw_cache[split_name]]
                for split_name in ["train", "val", "test"]
            }

    splits: Dict[str, List[Tuple[str, int]]] = {}
    for split_name in ["train", "val", "test"]:
        csv_path = splits_dir / f"{split_name}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            path_col = next(c for c in df.columns if "path" in c.lower() or "file" in c.lower() or "img" in c.lower())
            label_col = next(c for c in df.columns if "label" in c.lower() or "target" in c.lower() or "class" in c.lower())
            splits[split_name] = list(zip(df[path_col].astype(str), df[label_col].astype(int)))

    if len(splits) == 3:
        cached_splits_file.write_text(json.dumps(splits), encoding="utf-8")
        return splits

    json_path = splits_dir / "splits.json"
    if json_path.exists():
        raw = json.loads(json_path.read_text(encoding="utf-8"))
        for split_name in ["train", "val", "test"]:
            items = raw[split_name]
            splits[split_name] = [(str(item[0]), int(item[1])) for item in items]
        cached_splits_file.write_text(json.dumps(splits), encoding="utf-8")
        return splits

    from torchvision.datasets import OxfordIIITPet
    from sklearn.model_selection import StratifiedShuffleSplit

    data_root = (
        DATA_CACHE_DIR
        if (DATA_CACHE_DIR / "oxford-iiit-pet").exists() or not (splits_dir.parent / "data").exists()
        else (splits_dir.parent / "data")
    )
    ds_trainval = OxfordIIITPet(root=str(data_root), split="trainval", target_types="category", download=True)
    ds_test = OxfordIIITPet(root=str(data_root), split="test", target_types="category", download=True)

    tv_samples = [(str(ds_trainval._images[i]), int(ds_trainval._labels[i])) for i in range(len(ds_trainval))]
    test_samples = [(str(ds_test._images[i]), int(ds_test._labels[i])) for i in range(len(ds_test))]

    labels = np.array([y for _, y in tv_samples])
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    train_idx, val_idx = next(sss.split(np.zeros(len(labels)), labels))

    built_splits = {
        "train": [tv_samples[i] for i in train_idx],
        "val": [tv_samples[i] for i in val_idx],
        "test": test_samples,
    }
    cached_splits_file.write_text(json.dumps(built_splits), encoding="utf-8")
    return built_splits


# ==============================================================================
# TRANSFORMS, MODEL BUILDER & LAYER FREEZING
# ==============================================================================
def build_transforms(aug_strength: float = 0.5) -> Tuple[T.Compose, T.Compose]:
    """Both pipelines take a uint8 CHW tensor already resized to IMG_SIZE.

    aug_strength in [0, 1] scales ALL augmentations (crop scale range and colour jitter), 0 = none.
    """
    s = float(np.clip(aug_strength, 0.0, 1.0))
    to_norm = [T.ConvertImageDtype(torch.float32), T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)]
    aug: list = []
    if s > 0:
        aug = [
            T.RandomHorizontalFlip(p=0.5),
            T.RandomResizedCrop(IMG_SIZE, scale=(1.0 - 0.6 * s, 1.0), ratio=(0.8, 1.25),
                                interpolation=T.InterpolationMode.BILINEAR, antialias=True),
            T.ColorJitter(brightness=0.4 * s, contrast=0.4 * s, saturation=0.2 * s),
        ]
    return T.Compose(aug + to_norm), T.Compose(to_norm)


def apply_freeze_ratio(model: nn.Module, freeze_ratio: float) -> None:
    """Freeze the first `freeze_ratio` of the backbone parameter tensors; the classifier head is always trained.

    The head is identified with model.get_classifier() (NOT by name substring: 'fc' also matches
    'mlp.fc1/fc2' inside every ViT / ConvNeXt block, which silently left those blocks trainable).
    """
    freeze_ratio = float(np.clip(freeze_ratio, 0.0, 0.95))
    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    n_freeze = int(round(len(backbone_params) * freeze_ratio))
    for idx, p in enumerate(backbone_params):
        p.requires_grad = idx >= n_freeze
    for p in head_params:
        p.requires_grad = True


def set_train_mode(model: nn.Module) -> None:
    """model.train(), but frozen BatchNorm layers stay in eval mode so their ImageNet statistics are kept."""
    model.train()
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            if not any(p.requires_grad for p in m.parameters(recurse=False)):
                m.eval()


def create_classifier(arch_name: str, dropout: float = 0.2, freeze_ratio: float = 0.85, pretrained: bool = True) -> nn.Module:
    model = timm.create_model(
        arch_name,
        pretrained=pretrained,
        num_classes=NUM_CLASSES,
        drop_rate=dropout,
    )
    apply_freeze_ratio(model, freeze_ratio=freeze_ratio)
    return model


def count_parameters_and_size(model: nn.Module) -> Tuple[int, int, float]:
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 ** 2)
    return total_params, trainable_params, round(size_mb, 2)


# ==============================================================================
# TRAINING, EVALUATION & INFERENCE TIMING
# ==============================================================================
@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    arch_name: str = "",
    return_preds: bool = False,
):
    model.eval()
    ch_last = uses_channels_last(arch_name, device)
    total_loss = 0.0
    total_samples = 0
    all_preds: List[int] = []
    all_targets: List[int] = []
    infer_time_total = 0.0

    for x, y in loader:
        if ch_last:
            x = x.to(device, memory_format=torch.channels_last, non_blocking=True)
        else:
            x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        t0 = time.perf_counter()
        logits = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        infer_time_total += time.perf_counter() - t0

        loss = criterion(logits, y)
        bs = y.size(0)
        total_loss += loss.item() * bs
        total_samples += bs

        preds = torch.argmax(logits, dim=1).cpu().numpy()
        all_preds.extend(preds.tolist())
        all_targets.extend(y.cpu().numpy().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    acc = float(np.mean(y_true == y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    avg_loss = float(total_loss / max(total_samples, 1))
    ms_per_img = float((infer_time_total / max(total_samples, 1)) * 1000.0)

    if return_preds:
        return avg_loss, acc, macro_f1, ms_per_img, y_true, y_pred
    return avg_loss, acc, macro_f1, ms_per_img


def make_loader(split_data, transform, batch_size: int, shuffle: bool, device: torch.device) -> DataLoader:
    images, labels = split_data
    ds = CachedPetDataset(images, labels, transform=transform)
    num_workers = 0 if device.type == "cpu" else min(4, os.cpu_count() or 1)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=(device.type == "cuda"))


@torch.inference_mode()
def measure_latency_bs1(model: nn.Module, device: torch.device, arch_name: str, n_warmup: int = 3, n_runs: int = 20) -> float:
    """Single-image latency in ms (what a deployed model would see), after warm-up."""
    model.eval()
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE, device=device)
    if uses_channels_last(arch_name, device):
        x = x.contiguous(memory_format=torch.channels_last)
    for _ in range(n_warmup):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_runs):
        model(x)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return round((time.perf_counter() - t0) / n_runs * 1000.0, 3)


def fit_and_eval_trial(
    arch_name: str,
    tag: str,
    data: Dict,
    cfg: Dict,
    device: torch.device,
    max_epochs: int,
    patience: int,
    ckpt_path: Path,
) -> Dict:
    """Train one configuration. Returns a JSON-serialisable record; the best-VAL weights go to ckpt_path.

    Progress is saved after every epoch (ckpt_path.partial.pt), so a crash or a deliberate restart
    (EXIT_AFTER_EPOCH=1) resumes at the next epoch with identical optimiser / schedule state.
    """
    train_tf, eval_tf = build_transforms(aug_strength=cfg.get("aug_strength", 0.5))
    batch_size = int(cfg["batch_size"])
    ch_last = uses_channels_last(arch_name, device)
    partial_path = ckpt_path.with_suffix(".partial.pt")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    val_loader = make_loader(data["val"], eval_tf, EVAL_BATCH_SIZE, False, device)

    freeze_ratio = float(cfg.get("freeze_ratio", 0.85))
    log(f"  [{tag}] Loading model '{arch_name}' (freeze_ratio={freeze_ratio}, channels_last={ch_last})...")
    set_seed(SEED)  # reproducible initialisation of the new classification head
    model = create_classifier(arch_name, dropout=float(cfg.get("dropout", 0.2)), freeze_ratio=freeze_ratio).to(device)
    if ch_last:
        model = model.to(memory_format=torch.channels_last)

    total_params, trainable_params, size_mb = count_parameters_and_size(model)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.1)))
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["lr"]),
        weight_decay=float(cfg.get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    best_val_acc, best_val_f1, best_val_ms_img = -1.0, 0.0, 0.0
    epochs_no_improve = 0
    elapsed_before = 0.0
    start_epoch = 1
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    if partial_path.exists():
        ps = torch.load(partial_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ps["model"])
        optimizer.load_state_dict(ps["optimizer"])
        scheduler.load_state_dict(ps["scheduler"])
        history = ps["history"]
        best_val_acc, best_val_f1, best_val_ms_img = ps["best_val_acc"], ps["best_val_f1"], ps["best_val_ms_img"]
        epochs_no_improve = ps["epochs_no_improve"]
        elapsed_before = ps["elapsed_s"]
        start_epoch = ps["epoch"] + 1
        del ps
        gc.collect()
        log(f"  [{tag}] Resuming after epoch {start_epoch - 1} (best VAL so far {best_val_acc:.4f})")

    stopped_early = epochs_no_improve >= patience
    t_session_start = time.perf_counter()

    for epoch in range(start_epoch, max_epochs + 1):
        if stopped_early:
            break
        set_seed(SEED + epoch)  # per-epoch seed: shuffling/augmentation identical whether or not the run was restarted
        train_loader = make_loader(data["train"], train_tf, batch_size, True, device)
        num_batches = len(train_loader)
        t_ep = time.perf_counter()
        set_train_mode(model)
        tr_loss_sum, tr_correct, tr_total = 0.0, 0, 0

        for step_idx, (x, y) in enumerate(train_loader, start=1):
            if ch_last:
                x = x.to(device, memory_format=torch.channels_last, non_blocking=True)
            else:
                x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            bs = y.size(0)
            tr_loss_sum += loss.item() * bs
            tr_correct += int((logits.argmax(dim=1) == y).sum().item())
            tr_total += bs

            if step_idx % 50 == 0 or step_idx == num_batches:
                log(f"    [{tag}] Ep {epoch} batch {step_idx}/{num_batches} ({time.perf_counter() - t_ep:.1f}s){mem_str()}")

        scheduler.step()
        val_loss, val_acc, val_f1, val_ms_img = evaluate_model(model, val_loader, criterion, device, arch_name=arch_name)

        tr_loss, tr_acc = tr_loss_sum / max(tr_total, 1), tr_correct / max(tr_total, 1)
        history["train_loss"].append(float(tr_loss))
        history["val_loss"].append(float(val_loss))
        history["train_acc"].append(float(tr_acc))
        history["val_acc"].append(float(val_acc))
        log(f"  [{tag}] Epoch {epoch}/{max_epochs} ({time.perf_counter() - t_ep:.1f}s) - "
            f"tr_acc={tr_acc:.4f}, val_acc={val_acc:.4f}, val_loss={val_loss:.4f}")

        if val_acc > best_val_acc:
            best_val_acc, best_val_f1, best_val_ms_img = val_acc, val_f1, val_ms_img
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_path)  # best-VAL weights
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                log(f"  [{tag}] Early stopping at epoch {epoch}.")
                stopped_early = True

        del train_loader
        gc.collect()

        finished = stopped_early or epoch == max_epochs
        if not finished:
            torch.save({
                "epoch": epoch,
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "history": history,
                "best_val_acc": best_val_acc, "best_val_f1": best_val_f1, "best_val_ms_img": best_val_ms_img,
                "epochs_no_improve": epochs_no_improve,
                "elapsed_s": elapsed_before + (time.perf_counter() - t_session_start),
            }, partial_path)
            if os.environ.get("EXIT_AFTER_EPOCH") == "1":
                log(f"  [{tag}] Epoch {epoch} saved. Exiting to release memory; relaunch to continue.")
                sys.exit(3)

    train_time_s = round(elapsed_before + (time.perf_counter() - t_session_start), 2)  # incl. per-epoch VAL passes

    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))  # best-VAL weights
    latency_ms = measure_latency_bs1(model, device, arch_name)
    if partial_path.exists():
        partial_path.unlink()

    del model, optimizer, scheduler, val_loader
    gc.collect()

    return {
        "model": arch_name,
        "config": cfg,
        "val_acc": round(float(best_val_acc), 4),
        "val_f1": round(float(best_val_f1), 4),
        "params": int(total_params),
        "trainable_params": int(trainable_params),
        "size_mb": float(size_mb),
        "train_time_s": float(train_time_s),
        "infer_ms_per_img": round(float(best_val_ms_img), 4),   # batched (EVAL_BATCH_SIZE) throughput
        "latency_bs1_ms": float(latency_ms),                    # single-image latency
        "epochs_ran": len(history["val_acc"]),
        "history": history,
        "ckpt_path": str(ckpt_path),
    }


class RunState:
    """Tiny JSON store so a crash / Ctrl-C does not throw away finished trials (each one costs minutes on CPU)."""

    def __init__(self, path: Path):
        self.path = path
        self.data: Dict = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def get(self, key: str):
        return self.data.get(key)

    def put(self, key: str, value) -> None:
        self.data[key] = value
        self.path.write_text(json.dumps(self.data, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


def run_trial_cached(state: RunState, arch: str, tag: str, data: Dict, cfg: Dict, device: torch.device,
                     max_epochs: int, patience: int, ckpt_dir: Path) -> Dict:
    key = f"trial|{arch}|{json.dumps(cfg, sort_keys=True)}|{max_epochs}|{patience}"
    rec = state.get(key)
    if rec is not None and Path(rec["ckpt_path"]).exists():
        log(f"[{tag}] Resumed finished trial: VAL acc={rec['val_acc']:.4f}")
        return rec
    ckpt_path = ckpt_dir / f"{arch}_{hashlib.md5(key.encode()).hexdigest()[:8]}.pt"
    rec = fit_and_eval_trial(arch, tag, data, cfg, device, max_epochs, patience, ckpt_path)
    state.put(key, rec)
    if os.environ.get("EXIT_AFTER_TRIAL") == "1":
        # Used by run_task1.bat: a fresh process per trial keeps RAM clean. Finished trials resume automatically.
        log(f"[{tag}] Trial saved. Exiting to release memory; relaunch to continue.")
        sys.exit(3)
    return rec


def load_trained_model(rec: Dict, device: torch.device) -> nn.Module:
    arch = rec["model"]
    model = timm.create_model(arch, pretrained=False, num_classes=NUM_CLASSES,
                              drop_rate=float(rec["config"].get("dropout", 0.2)))
    model.load_state_dict(torch.load(rec["ckpt_path"], map_location="cpu"))
    model = model.to(device)
    if uses_channels_last(arch, device):
        model = model.to(memory_format=torch.channels_last)
    return model


def evaluate_once_on_test(rec: Dict, data: Dict, device: torch.device, state: RunState, out_dir: Path) -> Dict:
    """TEST is evaluated once per checkpoint; the result is stored and reused, never recomputed."""
    key = f"test|{rec['ckpt_path']}"
    cached = state.get(key)
    if cached is not None:
        return {**cached, "confusion_matrix": np.load(cached["cm_path"])}  # copy: never put arrays into the saved state

    model = load_trained_model(rec, device)
    _, eval_tf = build_transforms(0.0)
    loader = make_loader(data["test"], eval_tf, EVAL_BATCH_SIZE, False, device)
    _, test_acc, test_f1, test_ms_img, y_true, y_pred = evaluate_model(
        model, loader, nn.CrossEntropyLoss(), device, arch_name=rec["model"], return_preds=True
    )
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(NUM_CLASSES))
    cm_path = out_dir / f"cm_{Path(rec['ckpt_path']).stem}.npy"
    np.save(cm_path, cm)
    result = {
        "test_acc": round(float(test_acc), 4),
        "test_f1": round(float(test_f1), 4),
        "test_infer_ms_per_img": round(float(test_ms_img), 4),
        "cm_path": str(cm_path),
    }
    state.put(key, result)
    del model, loader
    gc.collect()
    return {**result, "confusion_matrix": cm}


# ==============================================================================
# PLOTTING HELPERS
# ==============================================================================
def plot_curves_and_cm(best_per_arch: Dict[str, Dict], test_results: Dict[str, Dict], out_dir: Path) -> None:
    n = len(best_per_arch)
    fig, axes = plt.subplots(2, n, figsize=(5.2 * n, 7.5), dpi=180, squeeze=False)
    for col, (arch, res) in enumerate(best_per_arch.items()):
        h = res["history"]
        ep = np.arange(1, len(h["val_acc"]) + 1)
        ax = axes[0, col]
        ax.plot(ep, h["train_acc"], marker="o", label="Train Acc")
        ax.plot(ep, h["val_acc"], marker="s", label="Val Acc")
        ax.set_title(f"{arch} (Best VAL={res['val_acc']:.4f})")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy")
        ax.set_ylim(0, 1.02)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        ax = axes[1, col]
        ax.plot(ep, h["train_loss"], marker="o", label="Train Loss")
        ax.plot(ep, h["val_loss"], marker="s", label="Val Loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_1_training_val_curves.png", dpi=180)
    plt.close()

    for arch, tr in test_results.items():
        fig, ax = plt.subplots(figsize=(7.5, 6.5), dpi=180)
        im = ax.imshow(tr["confusion_matrix"], cmap="Blues", aspect="auto")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"{arch} — 37-Breed TEST Confusion Matrix (acc={tr['test_acc']:.4f})")
        ax.set_xlabel("Predicted Breed Index")
        ax.set_ylabel("True Breed Index")
        plt.tight_layout()
        plt.savefig(out_dir / f"fig2_2_test_confusion_matrix_{arch}.png", dpi=180)
        plt.close()


def plot_hyperparameter_scatter(trials_df: pd.DataFrame, out_dir: Path) -> None:
    hp_cols = ["lr", "weight_decay", "batch_size", "dropout", "label_smoothing", "aug_strength", "freeze_ratio"]
    available = [c for c in hp_cols if c in trials_df.columns]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5), dpi=180)
    axes_flat = axes.flatten()

    for idx, col in enumerate(available):
        ax = axes_flat[idx]
        x_vals = trials_df[col]
        if col in ("lr", "weight_decay"):
            ax.scatter(x_vals, trials_df["val_acc"], color="#1D4ED8", alpha=0.8)
            ax.set_xscale("log")
        else:
            ax.scatter(x_vals, trials_df["val_acc"], color="#0D9488", alpha=0.8)
        ax.set_xlabel(col)
        ax.set_ylabel("VAL Accuracy")
        ax.set_title(f"VAL Acc vs. {col}")
        ax.grid(True, linestyle="--", alpha=0.4)

    for j in range(len(available), len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout()
    plt.savefig(out_dir / "fig2_3_hp_tuning_scatter.png", dpi=180)
    plt.close()


# ==============================================================================
# MAIN EXECUTION
# ==============================================================================
def run_task1(splits_dir: str = "splits_out", out_dir: str = "results_m2_task1") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_path / "ckpt"
    device = get_device()
    log(f"Running Milestone 2 Task 1 on device: {device}")
    log(f"Using cache directory: {CACHE_DIR}")

    splits = load_m1_splits(Path(splits_dir))
    log(f"Loaded splits -> TRAIN: {len(splits['train'])}, VAL: {len(splits['val'])}, TEST: {len(splits['test'])}")

    # Decode + resize every image once (fast memory-mapped uint8 arrays afterwards)
    data = {name: build_image_cache(name, splits[name]) for name in ("train", "val", "test")}
    state = RunState(out_path / "run_state.json")

    architectures = ["resnet50", "vit_base_patch16_224", "convnext_tiny"]

    shared_grid: List[Dict] = [
        {"lr": 3e-4, "weight_decay": 1e-4, "batch_size": 16, "dropout": 0.2, "label_smoothing": 0.1, "aug_strength": 0.5, "freeze_ratio": 0.85},
        {"lr": 1e-4, "weight_decay": 1e-2, "batch_size": 16, "dropout": 0.2, "label_smoothing": 0.1, "aug_strength": 0.5, "freeze_ratio": 0.90},
    ][:MAX_TRIALS_PER_MODEL]

    best_per_arch: Dict[str, Dict] = {}
    all_arch_trials: List[Dict] = []

    for arch in architectures:
        recs = []
        for t_idx, cfg in enumerate(shared_grid, start=1):
            tag = f"{arch} T{t_idx}/{len(shared_grid)}"
            log(f"[{tag}] lr={cfg['lr']}, wd={cfg['weight_decay']}, bs={cfg['batch_size']}, drop={cfg['dropout']}")
            rec = run_trial_cached(state, arch, tag, data, cfg, device, MAX_EPOCHS_GRID, PATIENCE_GRID, ckpt_dir)
            recs.append(rec)
            all_arch_trials.append({
                "arch": arch, "trial": t_idx, **cfg,
                "val_acc": rec["val_acc"], "val_f1": rec["val_f1"],
                "train_time_s": rec["train_time_s"],
                "infer_ms_per_img": rec["infer_ms_per_img"], "latency_bs1_ms": rec["latency_bs1_ms"],
            })
        best_per_arch[arch] = max(recs, key=lambda r: r["val_acc"])
        log(f"==> Best {arch}: VAL acc={best_per_arch[arch]['val_acc']:.4f}, F1={best_per_arch[arch]['val_f1']:.4f}")

    pd.DataFrame(all_arch_trials).to_csv(out_path / "task1_model_trials.csv", index=False)

    # The winner is chosen on VAL only. TEST is then evaluated once for each selected model (Table 2.1
    # needs all three); no decision below depends on these TEST numbers.
    best_arch_name = max(best_per_arch, key=lambda k: best_per_arch[k]["val_acc"])
    winner_rec = best_per_arch[best_arch_name]
    log(f"Best architecture on VAL: {best_arch_name}. Evaluating the three selected models once on TEST...")
    test_results = {a: evaluate_once_on_test(best_per_arch[a], data, device, state, out_path) for a in architectures}

    table_2_1_rows = [{
        "model": M1_BEST_KNN["model"],
        "val_acc": M1_BEST_KNN["val_acc"], "val_f1": M1_BEST_KNN["val_f1"],
        "test_acc": M1_BEST_KNN["test_acc"], "test_f1": M1_BEST_KNN["test_f1"],
        "params": "N/A (non-parametric)", "trainable_params": "N/A", "size_mb": 9.04,
        "train_time_s": 0.0, "infer_ms_per_img": 0.60, "latency_bs1_ms": None,
    }]
    for arch in architectures:
        r, tr = best_per_arch[arch], test_results[arch]
        table_2_1_rows.append({
            "model": f"{arch} (fine-tuned)" + (" [VAL winner]" if arch == best_arch_name else ""),
            "val_acc": r["val_acc"], "val_f1": r["val_f1"],
            "test_acc": tr["test_acc"], "test_f1": tr["test_f1"],
            "params": r["params"], "trainable_params": r["trainable_params"], "size_mb": r["size_mb"],
            "train_time_s": r["train_time_s"],
            "infer_ms_per_img": tr["test_infer_ms_per_img"], "latency_bs1_ms": r["latency_bs1_ms"],
        })
    pd.DataFrame(table_2_1_rows).to_csv(out_path / "table_2_1_classifiers.csv", index=False)
    plot_curves_and_cm(best_per_arch, test_results, out_path)

    # Random search on the best-VAL model (the grid winner is kept as trial 0, the baseline)
    rng = random.Random(SEED + 100)
    random_search_records: List[Dict] = [{
        "trial": 0, "source": "grid winner (baseline)", **winner_rec["config"],
        "val_acc": winner_rec["val_acc"], "val_f1": winner_rec["val_f1"],
        "train_time_s": winner_rec["train_time_s"], "infer_ms_per_img": winner_rec["infer_ms_per_img"],
    }]
    best_rs_rec = winner_rec

    for r_idx in range(1, MAX_RANDOM_SEARCH_TRIALS + 1):
        rand_cfg = {
            "lr": float(f"{10 ** rng.uniform(-4.5, -3.2):.3e}"),
            "weight_decay": float(f"{10 ** rng.uniform(-5.0, -1.5):.3e}"),
            "batch_size": rng.choice([16, 32]),
            "dropout": round(rng.uniform(0.0, 0.5), 2),
            "label_smoothing": round(rng.uniform(0.0, 0.2), 2),
            "aug_strength": round(rng.uniform(0.0, 1.0), 2),
            "freeze_ratio": round(rng.uniform(0.80, 0.90), 2),
        }
        tag = f"RS {r_idx}/{MAX_RANDOM_SEARCH_TRIALS} ({best_arch_name})"
        log(f"[{tag}] {rand_cfg}")
        rec = run_trial_cached(state, best_arch_name, tag, data, rand_cfg, device, MAX_EPOCHS_RS, PATIENCE_RS, ckpt_dir)
        random_search_records.append({
            "trial": r_idx, "source": "random search", **rand_cfg,
            "val_acc": rec["val_acc"], "val_f1": rec["val_f1"],
            "train_time_s": rec["train_time_s"], "infer_ms_per_img": rec["infer_ms_per_img"],
        })
        if rec["val_acc"] > best_rs_rec["val_acc"]:   # strict: ties keep the baseline
            best_rs_rec = rec

    rs_df = pd.DataFrame(random_search_records)
    rs_df.to_csv(out_path / "table_2_4_hp_tuning.csv", index=False)
    plot_hyperparameter_scatter(rs_df, out_path)

    final_tuned_test = evaluate_once_on_test(best_rs_rec, data, device, state, out_path)  # reuses TEST result if unchanged
    summary = {
        "best_val_architecture": best_arch_name,
        "best_val_acc_after_random_search": best_rs_rec["val_acc"],
        "best_val_f1_after_random_search": best_rs_rec["val_f1"],
        "chosen_hyperparameters": best_rs_rec["config"],
        "single_test_acc": final_tuned_test["test_acc"],
        "single_test_f1": final_tuned_test["test_f1"],
        "single_test_infer_ms_per_img": final_tuned_test["test_infer_ms_per_img"],
        "latency_bs1_ms": best_rs_rec["latency_bs1_ms"],
    }
    (out_path / "task1_final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"Task 1 finished. Summary saved to: {out_path / 'task1_final_summary.json'}")


if __name__ == "__main__":
    run_task1()