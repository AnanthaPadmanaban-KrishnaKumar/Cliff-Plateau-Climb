#!/usr/bin/env python3
# train_cls_probes.py
"""
Train linear classification probes on cached CLS features (ViT-S/B/L).

Inputs (from extract_vit_features.py):
  cache_dir/
    class_mapping.json
    split_ids/{train,val,test}.json
    norm_stats/cls_layer_XX.json
    features/CLS_layer_XX/{train,val,test}/batch_*.pt  # {'cls': [B,D], 'labels': [B], 'ids': [...]}

Outputs:
  out_dir/
    probes/
      layer_XX/
        best_model.pth
        results.json            # test_acc, 95% CI, val_acc_best, curves, config
        test_preds.pt           # {'y_true': Tensor[N], 'y_pred': Tensor[N]}
    summary.json                # per-layer best test acc (+CI)
    probes_sanity/
      random_labels_summary.json  # per-layer accs on random-label control; FAIL flag if any > 3×chance
"""

import os, sys, json, math, time, random, hashlib
from pathlib import Path
from dataclasses import dataclass, asdict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm


# ------------------------------
# Determinism & utilities
# ------------------------------
def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def load_json(p: Path):
    with open(p) as f: return json.load(f)

def save_json(p: Path, obj):
    with open(p, "w") as f: json.dump(obj, f, indent=2)

def device_name():
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"

# ------------------------------
# Data loading
# ------------------------------
def load_layer_split(cache_dir: Path, layer_idx: int, split: str):
    """
    Load all batches for a given layer & split; concatenate into tensors.
    Returns (X: [N,D] float32, y: [N] long).
    """
    split_dir = cache_dir / "features" / f"CLS_layer_{layer_idx:02d}" / split
    files = sorted(split_dir.glob("batch_*.pt"))
    if not files:
        raise FileNotFoundError(f"No batch_*.pt in {split_dir}")
    xs, ys = [], []
    for f in files:
        d = torch.load(f, map_location="cpu")
        x = d["cls"].to(torch.float32)
        y = d["labels"].to(torch.long)
        xs.append(x)
        ys.append(y)
    X = torch.cat(xs, dim=0)
    y = torch.cat(ys, dim=0)
    return X, y

def load_norm_stats(cache_dir: Path, layer_idx: int):
    p = cache_dir / "norm_stats" / f"cls_layer_{layer_idx:02d}.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing norm stats: {p}")
    js = load_json(p)
    mu = torch.tensor(js["mean"], dtype=torch.float32)
    std = torch.tensor(js["std"], dtype=torch.float32).clamp_min(1e-6)
    return mu, std, js.get("n", None)

def standardize_inplace(X: torch.Tensor, mu: torch.Tensor, std: torch.Tensor):
    X.sub_(mu)  # (X - mu)
    X.div_(std) # / std
    return X

# ------------------------------
# Model / train / eval
# ------------------------------
class LinearProbe(nn.Module):
    def __init__(self, d, k=1000):  # Removed default for d
        super().__init__()
        self.fc = nn.Linear(d, k, bias=True)
    def forward(self, x): return self.fc(x)

@torch.no_grad()
def accuracy_top1(logits: torch.Tensor, y: torch.Tensor) -> float:
    pred = logits.argmax(dim=1)
    return (pred == y).float().mean().item() * 100.0

def train_one_layer(
    layer_idx: int,
    Xtr: torch.Tensor, ytr: torch.Tensor,
    Xva: torch.Tensor, yva: torch.Tensor,
    Xte: torch.Tensor, yte: torch.Tensor,
    k_classes: int,
    feature_dim: int,  # Added this parameter
    device: torch.device,
    lr: float = 1e-2,
    batch_size: int = 8192,
    max_epochs: int = 100,
    patience: int = 10,
    num_workers: int = 8,
):
    # Datasets & loaders
    tr_ds = TensorDataset(Xtr, ytr)
    va_ds = TensorDataset(Xva, yva)
    te_ds = TensorDataset(Xte, yte)

    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True,
                           num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers>0))
    va_loader = DataLoader(va_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers>0))
    te_loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False,
                           num_workers=num_workers, pin_memory=True, persistent_workers=(num_workers>0))

    model = LinearProbe(feature_dim, k_classes).to(device)  # Use feature_dim instead of hardcoded 768
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_epoch = -1
    best_state = None
    train_losses, train_accs, val_losses, val_accs = [], [], [], []
    epochs_no_improve = 0

    for epoch in range(1, max_epochs+1):
        # Train
        model.train()
        run_loss, run_correct, run_total = 0.0, 0, 0
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            run_loss += loss.item() * yb.size(0)
            run_correct += (logits.argmax(1) == yb).sum().item()
            run_total += yb.size(0)
        tr_loss = run_loss / run_total
        tr_acc = 100.0 * run_correct / run_total
        train_losses.append(tr_loss); train_accs.append(tr_acc)

        # Val
        model.eval()
        v_loss, v_correct, v_total = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in va_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                v_loss += loss.item() * yb.size(0)
                v_correct += (logits.argmax(1) == yb).sum().item()
                v_total += yb.size(0)
        va_loss = v_loss / v_total
        va_acc = 100.0 * v_correct / v_total
        val_losses.append(va_loss); val_accs.append(va_acc)

        # Early stopping on val acc
        improved = va_acc > best_val_acc + 1e-9
        if improved:
            best_val_acc = va_acc
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # tqdm-like print
        print(f"[Layer {layer_idx:02d}] Epoch {epoch:03d} | train_acc {tr_acc:.2f} | val_acc {va_acc:.2f} | best {best_val_acc:.2f} (ep {best_epoch})")

        if epochs_no_improve >= patience:
            print(f"[Layer {layer_idx:02d}] Early stopping at epoch {epoch}")
            break

    # Load best and compute test logits
    model.load_state_dict(best_state)
    model.eval()
    logits_list = []
    with torch.no_grad():
        for xb, _ in te_loader:
            xb = xb.to(device, non_blocking=True)
            logits = model(xb)
            logits_list.append(logits.detach().cpu())
    logits_test = torch.cat(logits_list, dim=0)  # [N_test, K]
    test_acc = accuracy_top1(logits_test, yte)

    curves = {
        "train_losses": train_losses,
        "train_accs": train_accs,
        "val_losses": val_losses,
        "val_accs": val_accs,
    }
    return model.state_dict(), test_acc, best_val_acc, best_epoch, logits_test, curves

# ------------------------------
# Stratified bootstrap CI
# ------------------------------
def stratified_bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, reps: int = 2000, seed: int = 123, alpha=0.05):
    """
    y_true, y_pred: arrays of shape [N], integer labels
    Stratified by class counts in y_true.
    Returns (acc_mean, (low, high))
    """
    rng = np.random.default_rng(seed)
    # partition indices by class
    classes, counts = np.unique(y_true, return_counts=True)
    idxs_by_class = {c: np.where(y_true == c)[0] for c in classes}
    accs = np.empty(reps, dtype=np.float32)
    N = len(y_true)
    for b in range(reps):
        sample_idx = []
        for c, n_c in zip(classes, counts):
            choices = rng.integers(0, idxs_by_class[c].shape[0], size=n_c)
            sample_idx.append(idxs_by_class[c][choices])
        sample_idx = np.concatenate(sample_idx, axis=0)
        accs[b] = (y_true[sample_idx] == y_pred[sample_idx]).mean() * 100.0
    low = float(np.percentile(accs, 100*alpha/2))
    high = float(np.percentile(accs, 100*(1 - alpha/2)))
    return float(accs.mean()), (low, high)

# ------------------------------
# Main
# ------------------------------
def main():
    import argparse
    ap = argparse.ArgumentParser(description="Train linear classification probes on cached CLS features.")
    ap.add_argument("--cache_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--start_layer", type=int, default=0)
    ap.add_argument("--end_layer", type=int, default=11)
    ap.add_argument("--batch_size", type=int, default=8192)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--max_epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bootstrap_reps", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--run_random_label_sanity", action="store_true", help="Run random-label sanity gate (recommended).")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    set_global_seed(args.seed)

    # Load mapping to get K and chance baseline
    mapping = load_json(cache_dir / "class_mapping.json")
    classes = mapping["classes"]
    K = len(classes)
    chance = 100.0 / K
    print(f"Classes: {K} | Chance baseline: {chance:.2f}%")
    print(f"Using device: {device_name()}")

    # Load split IDs just to ensure presence
    splits_dir = cache_dir / "split_ids"
    for name in ["train","val","test"]:
        if not (splits_dir / f"{name}.json").exists():
            raise FileNotFoundError(f"Missing split file: {splits_dir/name+'.json'}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Auto-detect number of layers from cache directory
    features_dir = cache_dir / "features"
    cls_dirs = sorted([d for d in features_dir.iterdir() if d.is_dir() and d.name.startswith("CLS_layer_")])
    if not cls_dirs:
        raise RuntimeError("No CLS_layer_XX directories found in cache")
    detected_layers = len(cls_dirs)
    print(f"Detected {detected_layers} layers in cache")

    # Override end_layer if it exceeds what's available
    if args.end_layer >= detected_layers:
        print(f"Adjusting end_layer from {args.end_layer} to {detected_layers-1} (max available)")
        args.end_layer = detected_layers - 1

    # Store per-layer results summary
    summary = {}
    layers = list(range(args.start_layer, args.end_layer+1))

    for li in layers:
        print("\n" + "="*70)
        print(f"Processing layer {li:02d}")
        print("="*70)
        # Load features
        Xtr, ytr = load_layer_split(cache_dir, li, "train")
        Xva, yva = load_layer_split(cache_dir, li, "val")
        Xte, yte = load_layer_split(cache_dir, li, "test")

        # Auto-detect feature dimension from data
        feature_dim = Xtr.shape[1]
        if li == args.start_layer:  # Print once
            print(f"Detected feature dimension: {feature_dim}")

        # Standardize using train μ/σ for this layer
        mu, std, nstat = load_norm_stats(cache_dir, li)
        assert nstat == Xtr.shape[0], f"norm_stats n={nstat} != train N={Xtr.shape[0]} for layer {li}"
        standardize_inplace(Xtr, mu, std)
        standardize_inplace(Xva, mu, std)
        standardize_inplace(Xte, mu, std)

        # Train probe
        t0 = time.time()
        state_dict, test_acc, best_val_acc, best_epoch, logits_test, curves = train_one_layer(
            li, Xtr, ytr, Xva, yva, Xte, yte, K, feature_dim, device,  # Added feature_dim
            lr=args.lr, batch_size=args.batch_size,
            max_epochs=args.max_epochs, patience=args.patience, num_workers=args.num_workers
        )
        dt = time.time() - t0
        print(f"[Layer {li:02d}] Test top-1: {test_acc:.2f}% (train time {dt/60:.1f} min)")

        # Compute bootstrap CI on test acc (stratified)
        y_pred = logits_test.argmax(dim=1).numpy()
        y_true = yte.numpy()
        _, (ci_lo, ci_hi) = stratified_bootstrap_ci(y_true, y_pred, reps=args.bootstrap_reps, seed=args.seed)
        print(f"[Layer {li:02d}] 95% CI: [{ci_lo:.2f}, {ci_hi:.2f}]")

        # Save artifacts
        layer_dir = out_dir / "probes" / f"layer_{li:02d}"
        ensure_dir(layer_dir)
        torch.save(state_dict, layer_dir / "best_model.pth")
        torch.save({"y_true": yte, "y_pred": torch.from_numpy(y_pred)}, layer_dir / "test_preds.pt")

        result = {
            "layer": li,
            "test_accuracy": test_acc,
            "ci95": [ci_lo, ci_hi],
            "best_val_accuracy": float(best_val_acc),
            "best_epoch": int(best_epoch),
            "config": {
                "lr": args.lr,
                "batch_size": args.batch_size,
                "max_epochs": args.max_epochs,
                "patience": args.patience,
                "num_workers": args.num_workers,
                "seed": args.seed,
            },
            "timing_seconds": dt,
            "curves": curves,
            "chance_baseline": chance,
            "k_classes": K,
            "feature_dim": feature_dim,  # Added for tracking
        }
        save_json(layer_dir / "results.json", result)

        summary[f"layer_{li:02d}"] = {
            "test_accuracy": test_acc,
            "ci95": [ci_lo, ci_hi],
            "best_val_accuracy": float(best_val_acc),
            "best_epoch": int(best_epoch),
        }

        # Free memory eagerly
        del Xtr, ytr, Xva, yva, Xte, yte, logits_test, mu, std
        torch.cuda.empty_cache()

    # Save overall summary
    save_json(out_dir / "summary.json", {
        "layers": summary,
        "config": {
            "lr": args.lr,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "num_workers": args.num_workers,
            "bootstrap_reps": args.bootstrap_reps,
            "seed": args.seed
        },
        "device": device_name(),
    })

    # ------------------------------
    # Random-label sanity (optional but recommended)
    # ------------------------------
    if args.run_random_label_sanity:
        print("\n" + "="*70)
        print("Random-label sanity: permuting TRAIN labels only (val/test intact)")
        print("="*70)
        rng = np.random.default_rng(args.seed)
        sanity = {}
        any_fail = False
        threshold = 3.0 * (100.0 / K)

        for li in layers:
            print(f"\n[Sanity] Layer {li:02d}")
            # Load features
            Xtr, ytr = load_layer_split(cache_dir, li, "train")
            Xva, yva = load_layer_split(cache_dir, li, "val")
            Xte, yte = load_layer_split(cache_dir, li, "test")
            
            # Auto-detect feature dimension for sanity check
            feature_dim = Xtr.shape[1]
            
            # Standardize
            mu, std, nstat = load_norm_stats(cache_dir, li)
            standardize_inplace(Xtr, mu, std)
            standardize_inplace(Xva, mu, std)
            standardize_inplace(Xte, mu, std)
            # Permute TRAIN labels
            ytr_perm = ytr.clone()
            perm_idx = torch.from_numpy(rng.permutation(len(ytr_perm))).long()
            ytr_perm = ytr_perm[perm_idx]

            # Train with permuted labels
            _, test_acc, _, _, logits_test, _ = train_one_layer(
                li, Xtr, ytr_perm, Xva, yva, Xte, yte, K, feature_dim, device,  # Added feature_dim
                lr=args.lr, batch_size=args.batch_size,
                max_epochs=args.max_epochs, patience=args.patience, num_workers=args.num_workers
            )
            print(f"[Sanity][Layer {li:02d}] test_acc={test_acc:.2f}% | threshold={threshold:.2f}%")
            fail = test_acc > threshold
            any_fail = any_fail or fail
            sanity[f"layer_{li:02d}"] = {
                "test_accuracy_random_labels": test_acc,
                "threshold_3x_chance": threshold,
                "pass": not fail
            }
            del Xtr, ytr, Xva, yva, Xte, yte, logits_test, mu, std
            torch.cuda.empty_cache()

        ensure_dir(out_dir / "probes_sanity")
        save_json(out_dir / "probes_sanity" / "random_labels_summary.json", {
            "sanity": sanity,
            "k_classes": K,
            "chance": 100.0 / K,
            "seed": args.seed
        })

        if any_fail:
            print("\n[FAIL] Random-label sanity violated (some layer > 3×chance)."
                  "\nStop the pipeline and investigate leakage.")
            sys.exit(3)
        else:
            print("\nRandom-label sanity PASSED for all layers ✅")

    print("\nAll layers completed. Probes ready.")

if __name__ == "__main__":
    main()