#!/usr/bin/env python3
# train_recon_decoders.py
"""
Linear reconstruction probes for ViT Information-Plane using CACHED features.

Per transformer block ℓ:
  • Train 2 linear decoders to reconstruct Z0 (pre-PE patch embeddings) from Tℓ patch tokens:
      A) Self-only:    Ẑ0[p] = Tℓ[p] Fᵀ,           F ∈ ℝ^{D×D}
      B) A ll-to-all:   Ẑ0    = M (Tℓ Fᵀ),         M ∈ ℝ^{P×P}, F ∈ ℝ^{D×D}
  • Loss: MSE, early stop on val MSE (patience 10, max 200).
  • Uses pre-cached features from extract_vit_features.py (no model forward passes!)
  • Report (test): test MSE, InfoX ∈ [0,1], and 95% bootstrap CI over images.
  • Sanity (optional): identity-oracle & per-image patch-permutation controls.

Inputs:
  cache_dir/
    class_mapping.json
    split_ids/{train,val,test}.json
    norm_stats/z0.json
    norm_stats/patches_layer_XX.json
    features/Z0/{train,val,test}/batch_*.pt
    features/patches_layer_XX/{train,val,test}/batch_*.pt
    
Outputs:
  out_dir/
    recon/layer_XX/{self,all}/best.pth
    recon/layer_XX/{self,all}/results.json
    recon_summary.json
    recon_sanity.json (if --run_sanity)
"""

import os, sys, json, math, time, random
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm


# =========================
# Determinism & helpers
# =========================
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


# =========================
# Load cached features
# =========================
def load_z0_split(cache_dir: Path, split: str):
    """Load all Z0 batches for a split and concatenate."""
    z0_dir = cache_dir / "features" / "Z0" / split
    files = sorted(z0_dir.glob("batch_*.pt"))
    if not files:
        raise FileNotFoundError(f"No batch files in {z0_dir}")
    
    z0_list = []
    labels_list = []
    
    for f in files:
        data = torch.load(f, map_location="cpu")
        z0_list.append(data["z0"])  # [B, 196, D]
        labels_list.append(data["labels"])  # [B]
    
    Z0 = torch.cat(z0_list, dim=0)  # [N, 196, D]
    labels = torch.cat(labels_list, dim=0)  # [N]
    return Z0, labels


def load_patches_split(cache_dir: Path, layer_idx: int, split: str):
    """Load all patch tokens for a layer/split and concatenate."""
    patches_dir = cache_dir / "features" / f"patches_layer_{layer_idx:02d}" / split
    files = sorted(patches_dir.glob("batch_*.pt"))
    if not files:
        raise FileNotFoundError(f"No batch files in {patches_dir}")
    
    patches_list = []
    labels_list = []
    
    for f in files:
        data = torch.load(f, map_location="cpu")
        patches_list.append(data["patches"])  # [B, 196, D]
        labels_list.append(data["labels"])  # [B]
    
    patches = torch.cat(patches_list, dim=0)  # [N, 196, D]
    labels = torch.cat(labels_list, dim=0)  # [N]
    return patches, labels


def load_norm_stats(cache_dir: Path, name: str):
    """Load normalization stats for Z0 or patches_layer_XX."""
    p = cache_dir / "norm_stats" / f"{name}.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing norm stats: {p}")
    js = load_json(p)
    mu = torch.tensor(js["mean"], dtype=torch.float32)
    std = torch.tensor(js["std"], dtype=torch.float32).clamp_min(1e-6)
    return mu, std, js.get("n", None)


# =========================
# Decoders
# =========================
class SelfOnlyDecoder(nn.Module):
    def __init__(self, D):  # Removed default value
        super().__init__()
        self.F = nn.Parameter(torch.eye(D, dtype=torch.float32))

    def forward(self, T):  # T: [B,P,D]
        return torch.matmul(T, self.F.t())  # [B,P,D]


class AllToAllDecoder(nn.Module):
    def __init__(self, P, D):  # Removed default value for D
        super().__init__()
        self.F = nn.Parameter(torch.eye(D, dtype=torch.float32))
        self.M = nn.Parameter(torch.eye(P, dtype=torch.float32))

    def forward(self, T):  # T: [B,P,D]
        T1 = torch.matmul(T, self.F.t())  # [B,P,D]
        return torch.einsum('pq,bqd->bpd', self.M, T1)  # [B,P,D]


# =========================
# Training / evaluation
# =========================
@torch.no_grad()
def batch_mse_per_image(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # pred/target: [B,P,D] (standardized)
    diff2 = (pred - target) ** 2  # [B,P,D]
    return diff2.mean(dim=(1,2))  # [B]


@torch.no_grad()
def null_mse_per_image(z0_std: torch.Tensor) -> torch.Tensor:
    # Predict zeros for standardized targets → MSE = mean(z0_std^2)
    return (z0_std ** 2).mean(dim=(1,2))


def train_decoder(
    decoder: nn.Module,
    z0_train: torch.Tensor,  # [N_train, 196, D] already standardized
    patches_train: torch.Tensor,  # [N_train, 196, D] already standardized
    z0_val: torch.Tensor,  # [N_val, 196, D] already standardized
    patches_val: torch.Tensor,  # [N_val, 196, D] already standardized
    device: torch.device,
    batch_size: int,
    lr: float,
    wd: float,
    max_epochs: int,
    patience: int,
    layer_idx: int,
):
    """Train decoder on cached features."""
    
    # Create datasets and loaders
    train_dataset = TensorDataset(patches_train, z0_train)
    val_dataset = TensorDataset(patches_val, z0_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, 
                             num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    
    criterion = nn.MSELoss(reduction="mean")
    opt = torch.optim.Adam(decoder.parameters(), lr=lr, weight_decay=wd)
    
    decoder.to(device)
    
    best_state = None
    best_val = float("inf")
    best_epoch = -1
    epochs_no_improve = 0
    history = {"train_mse": [], "val_mse": []}
    
    for epoch in range(1, max_epochs + 1):
        # Train
        decoder.train()
        run_loss = 0.0
        n_samples = 0
        
        for patches_batch, z0_batch in train_loader:
            patches_batch = patches_batch.to(device, non_blocking=True)
            z0_batch = z0_batch.to(device, non_blocking=True)
            
            pred = decoder(patches_batch)
            loss = criterion(pred, z0_batch)
            
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            
            run_loss += loss.item() * z0_batch.size(0)
            n_samples += z0_batch.size(0)
        
        train_mse = run_loss / max(n_samples, 1)
        history["train_mse"].append(train_mse)
        
        # Val
        decoder.eval()
        val_loss = 0.0
        val_count = 0
        
        with torch.no_grad():
            for patches_batch, z0_batch in val_loader:
                patches_batch = patches_batch.to(device, non_blocking=True)
                z0_batch = z0_batch.to(device, non_blocking=True)
                
                pred = decoder(patches_batch)
                loss = criterion(pred, z0_batch)
                
                val_loss += loss.item() * z0_batch.size(0)
                val_count += z0_batch.size(0)
        
        val_mse = val_loss / max(val_count, 1)
        history["val_mse"].append(val_mse)
        
        improved = val_mse < best_val - 1e-12
        if improved:
            best_val = val_mse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        
        print(f"[L{layer_idx:02d}][{decoder.__class__.__name__}] "
              f"Epoch {epoch:03d}  train_mse={train_mse:.6f}  val_mse={val_mse:.6f}  "
              f"best={best_val:.6f}@{best_epoch}")
        
        if epochs_no_improve >= patience:
            print(f"[L{layer_idx:02d}][{decoder.__class__.__name__}] Early stopping at epoch {epoch}")
            break
    
    # Restore best
    decoder.load_state_dict(best_state)
    return decoder.cpu(), best_epoch, history


def train_decoder_with_permuted_targets(
    decoder: nn.Module,
    z0_train: torch.Tensor,  # [N_train, 196, D] already standardized
    patches_train: torch.Tensor,  # [N_train, 196, D] already standardized
    z0_val: torch.Tensor,  # [N_val, 196, D] already standardized (NOT permuted)
    patches_val: torch.Tensor,  # [N_val, 196, D] already standardized
    device: torch.device,
    batch_size: int,
    lr: float,
    wd: float,
    max_epochs: int,
    patience: int,
    layer_idx: int,
    family: str,
):
    """Train decoder with per-image permuted Z0 targets for sanity check."""
    
    criterion = nn.MSELoss(reduction="mean")
    opt = torch.optim.Adam(decoder.parameters(), lr=lr, weight_decay=wd)
    
    decoder.to(device)
    
    # Create train dataset (will permute on the fly)
    train_dataset = TensorDataset(patches_train, z0_train)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                             num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    
    # Val dataset (no permutation)
    val_dataset = TensorDataset(patches_val, z0_val)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                           num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    
    best_state = None
    best_val = float("inf")
    epochs_no_improve = 0
    P = 196
    
    for epoch in range(1, max_epochs + 1):
        # Train with permuted targets
        decoder.train()
        tr_loss = 0.0
        tr_n = 0
        
        for patches_batch, z0_batch in train_loader:
            patches_batch = patches_batch.to(device, non_blocking=True)
            z0_batch = z0_batch.to(device, non_blocking=True)
            
            # Permute targets per image along patches
            B = z0_batch.shape[0]
            idx = torch.stack([torch.randperm(P, device=device) for _ in range(B)], dim=0)  # [B,P]
            z0_perm = z0_batch[torch.arange(B, device=device).unsqueeze(1), idx, :]  # [B,P,D]
            
            pred = decoder(patches_batch)
            loss = criterion(pred, z0_perm)
            
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            
            tr_loss += loss.item() * B
            tr_n += B
        
        tr_loss /= max(tr_n, 1)
        
        # Val (non-permuted)
        decoder.eval()
        va_loss = 0.0
        va_n = 0
        
        with torch.no_grad():
            for patches_batch, z0_batch in val_loader:
                patches_batch = patches_batch.to(device, non_blocking=True)
                z0_batch = z0_batch.to(device, non_blocking=True)
                
                pred = decoder(patches_batch)
                loss = criterion(pred, z0_batch)
                
                va_loss += loss.item() * z0_batch.size(0)
                va_n += z0_batch.size(0)
        
        va_loss /= max(va_n, 1)
        
        if va_loss < best_val - 1e-12:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in decoder.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
        
        print(f"[Sanity][L{layer_idx:02d}][{family}] ep{epoch:03d} val_mse={va_loss:.6f} best={best_val:.6f}")
        
        if epochs_no_improve >= patience:
            break
    
    decoder.load_state_dict(best_state)
    return decoder.cpu()


@torch.no_grad()
def evaluate_decoder(
    decoder: nn.Module,
    z0_test: torch.Tensor,  # [N_test, 196, D] already standardized
    patches_test: torch.Tensor,  # [N_test, 196, D] already standardized
    device: torch.device,
    batch_size: int,
):
    """Evaluate decoder on test set."""
    
    test_dataset = TensorDataset(patches_test, z0_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    
    decoder = decoder.to(device).eval()
    
    per_image_mse = []
    per_image_null = []
    
    for patches_batch, z0_batch in tqdm(test_loader, desc="Evaluating"):
        patches_batch = patches_batch.to(device, non_blocking=True)
        z0_batch = z0_batch.to(device, non_blocking=True)
        
        pred = decoder(patches_batch)
        mse_img = batch_mse_per_image(pred, z0_batch).cpu()
        per_image_mse.append(mse_img)
        per_image_null.append(null_mse_per_image(z0_batch.cpu()))
    
    mse = torch.cat(per_image_mse, dim=0)  # [N_test]
    null = torch.cat(per_image_null, dim=0)  # [N_test]
    return mse.numpy(), null.numpy()  # per-image arrays


# Oracle (identity) decoder training
def train_oracle_decoder(
    family: str,  # "self" or "all"
    z0_train: torch.Tensor,
    z0_val: torch.Tensor,
    z0_test: torch.Tensor,
    device: torch.device,
    batch_size: int,
    lr: float, wd: float, max_epochs: int, patience: int,
    P: int, D: int,  # Added P and D as parameters
):
    """Train oracle decoder on identity task (input=output=Z0)."""
    
    if family == "self":
        dec = SelfOnlyDecoder(D=D)
    else:
        dec = AllToAllDecoder(P=P, D=D)
    
    # For oracle, input = output = Z0
    dec, best_epoch, _ = train_decoder(
        dec, z0_train, z0_train, z0_val, z0_val,
        device, batch_size, lr, wd, max_epochs, patience, layer_idx=-1
    )
    
    # Evaluate on test
    mse_oracle, _ = evaluate_decoder(dec, z0_test, z0_test, device, batch_size)
    
    return dec.state_dict(), mse_oracle, best_epoch


# =========================
# Bootstrap for InfoX CI
# =========================
def infox_from_mse(mse_layer: np.ndarray, mse_null: np.ndarray, mse_oracle: np.ndarray):
    # All are per-image arrays (same length). Compute scalar InfoX.
    num = mse_layer.mean() - mse_oracle.mean()
    den = mse_null.mean() - mse_oracle.mean()
    den = max(den, 1e-12)
    return float(1.0 - num/den)


def bootstrap_infox_ci(mse_layer: np.ndarray, mse_null: np.ndarray, mse_oracle: np.ndarray,
                       reps=2000, seed=123, alpha=0.05):
    rng = np.random.default_rng(seed)
    N = len(mse_layer)
    vals = np.empty(reps, dtype=np.float64)
    for b in range(reps):
        idx = rng.integers(0, N, size=N)
        num = mse_layer[idx].mean() - mse_oracle[idx].mean()
        den = mse_null[idx].mean() - mse_oracle[idx].mean()
        den = max(den, 1e-12)
        vals[b] = 1.0 - num/den
    lo = float(np.percentile(vals, 100*alpha/2))
    hi = float(np.percentile(vals, 100*(1 - alpha/2)))
    return float(vals.mean()), (lo, hi)


# =========================
# Main
# =========================
def main():
    import argparse
    ap = argparse.ArgumentParser(description="Train linear reconstruction decoders using cached features.")
    ap.add_argument("--cache_dir", type=str, required=True, help="Path to feature cache from extract_vit_features.py")
    ap.add_argument("--out_dir", type=str, required=True, help="Where to write decoders and results.")
    ap.add_argument("--start_layer", type=int, default=0)
    ap.add_argument("--end_layer", type=int, default=11)
    ap.add_argument("--families", type=str, default="both", choices=["self","all","both"])
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--max_epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--bootstrap_reps", type=int, default=2000)
    ap.add_argument("--run_sanity", action="store_true", help="Run identity & permutation sanity checks.")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()
    
    set_global_seed(args.seed)
    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    ensure_dir(out_dir / "recon")
    
    # Load mapping & splits
    mapping = load_json(cache_dir / "class_mapping.json")
    classes = mapping["classes"]
    K = len(classes)
    print(f"Classes: {K}")
    
    # Check if cached patches exist
    test_patches_dir = cache_dir / "features" / "patches_layer_00" / "train"
    if not test_patches_dir.exists():
        raise RuntimeError(
            f"Patches not found at {test_patches_dir}.\n"
            "Please re-run extract_vit_features.py with the updated script that caches patch tokens."
        )
    
    # Auto-detect number of layers from cache directory
    features_dir = cache_dir / "features"
    patches_dirs = sorted([d for d in features_dir.iterdir() 
                          if d.is_dir() and d.name.startswith("patches_layer_")])
    if not patches_dirs:
        raise RuntimeError("No patches_layer_XX directories found in cache")
    detected_layers = len(patches_dirs)
    print(f"Detected {detected_layers} layers in cache")
    
    # Override end_layer if it exceeds what's available
    if args.end_layer >= detected_layers:
        print(f"Adjusting end_layer from {args.end_layer} to {detected_layers-1} (max available)")
        args.end_layer = detected_layers - 1
    
    # Load Z0 standardization stats
    z0_mu, z0_std, _ = load_norm_stats(cache_dir, "z0")
    z0_mu = z0_mu.view(1, 1, -1)  # [1,1,D]
    z0_std = z0_std.view(1, 1, -1)
    
    # Load and standardize Z0 for all splits (used for oracle and targets)
    print("Loading Z0 features...")
    z0_train, _ = load_z0_split(cache_dir, "train")
    z0_val, _ = load_z0_split(cache_dir, "val")
    z0_test, _ = load_z0_split(cache_dir, "test")
    
    # Auto-detect feature dimension from Z0
    P = 196  # This is constant for all ViT models (224x224 with 16x16 patches)
    D = z0_train.shape[-1]  # Will be 384 for ViT-S, 768 for ViT-B, 1024 for ViT-L
    print(f"Detected feature dimension: {D}")
    print(f"Number of patches: {P}")
    
    # Standardize Z0
    z0_train = (z0_train - z0_mu) / z0_std
    z0_val = (z0_val - z0_mu) / z0_std
    z0_test = (z0_test - z0_mu) / z0_std
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print("Using GPU:", torch.cuda.get_device_name(0))
    else:
        print("WARNING: CUDA not available; training will be slower.")
    
    want_self = args.families in ("self", "both")
    want_all = args.families in ("all", "both")
    
    # --------- Oracle decoders (one per family, reused across layers) ---------
    oracle = {}
    if want_self or want_all:
        print("\n=== Training oracle (identity) decoders (once per family) ===")
    
    if want_self:
        st, mse_oracle_self, ep = train_oracle_decoder(
            family="self", z0_train=z0_train, z0_val=z0_val, z0_test=z0_test,
            device=device, batch_size=args.batch_size,
            lr=args.lr, wd=args.weight_decay, max_epochs=args.max_epochs, patience=args.patience,
            P=P, D=D  # Pass detected dimensions
        )
        oracle["self"] = {"state_dict": st, "mse_oracle": mse_oracle_self}
        print(f"Oracle self MSE: {mse_oracle_self.mean():.6f}")
    
    if want_all:
        st, mse_oracle_all, ep = train_oracle_decoder(
            family="all", z0_train=z0_train, z0_val=z0_val, z0_test=z0_test,
            device=device, batch_size=args.batch_size,
            lr=args.lr, wd=args.weight_decay, max_epochs=args.max_epochs, patience=args.patience,
            P=P, D=D  # Pass detected dimensions
        )
        oracle["all"] = {"state_dict": st, "mse_oracle": mse_oracle_all}
        print(f"Oracle all MSE: {mse_oracle_all.mean():.6f}")
    
    # --------- Layer loop ---------
    summary = {}
    sanity_report = {"identity": "done", "permutation": {}}
    
    for layer_idx in range(args.start_layer, args.end_layer + 1):
        print("\n" + "="*80)
        print(f"Layer {layer_idx:02d}")
        print("="*80)
        
        # Load patches normalization stats
        patches_mu, patches_std, _ = load_norm_stats(cache_dir, f"patches_layer_{layer_idx:02d}")
        patches_mu = patches_mu.view(1, 1, -1)  # [1,1,D]
        patches_std = patches_std.view(1, 1, -1)
        
        # Load and standardize patches for this layer
        print(f"Loading patches for layer {layer_idx:02d}...")
        patches_train, _ = load_patches_split(cache_dir, layer_idx, "train")
        patches_val, _ = load_patches_split(cache_dir, layer_idx, "val")
        patches_test, _ = load_patches_split(cache_dir, layer_idx, "test")
        
        # Standardize patches
        patches_train = (patches_train - patches_mu) / patches_std
        patches_val = (patches_val - patches_mu) / patches_std
        patches_test = (patches_test - patches_mu) / patches_std
        
        layer_out = {}
        
        if want_self:
            print("\n[Self-only] training...")
            dec = SelfOnlyDecoder(D=D)  # Use detected D
            t0 = time.time()
            
            dec, best_epoch, hist = train_decoder(
                dec, z0_train, patches_train, z0_val, patches_val,
                device, args.batch_size, args.lr, args.weight_decay,
                args.max_epochs, args.patience, layer_idx
            )
            
            # Eval on test
            mse_layer, mse_null = evaluate_decoder(
                dec, z0_test, patches_test, device, args.batch_size
            )
            
            mse_oracle = oracle["self"]["mse_oracle"]
            infox_mean, (ci_lo, ci_hi) = bootstrap_infox_ci(
                mse_layer, mse_null, mse_oracle,
                reps=args.bootstrap_reps, seed=args.seed
            )
            
            dt = time.time() - t0
            print(f"[Self-only] Layer {layer_idx:02d}: InfoX={infox_mean:.3f} [{ci_lo:.3f}, {ci_hi:.3f}] (time: {dt/60:.1f} min)")
            
            # Save
            ldir = out_dir / "recon" / f"layer_{layer_idx:02d}" / "self"
            ensure_dir(ldir)
            torch.save(dec.state_dict(), ldir / "best.pth")
            save_json(ldir / "results.json", {
                "layer": layer_idx, "family": "self",
                "test_mse_mean": float(np.mean(mse_layer)),
                "test_infox": infox_mean, "ci95": [ci_lo, ci_hi],
                "best_epoch": best_epoch,
                "curves": hist,
                "feature_dim": D  # Add for tracking
            })
            
            layer_out["self"] = {
                "test_mse_mean": float(np.mean(mse_layer)),
                "test_infox": infox_mean, "ci95": [ci_lo, ci_hi],
                "best_epoch": best_epoch
            }
            del dec
        
        if want_all:
            print("\n[All-to-all] training...")
            dec = AllToAllDecoder(P=P, D=D)  # Use detected P and D
            t0 = time.time()
            
            dec, best_epoch, hist = train_decoder(
                dec, z0_train, patches_train, z0_val, patches_val,
                device, args.batch_size, args.lr, args.weight_decay,
                args.max_epochs, args.patience, layer_idx
            )
            
            mse_layer, mse_null = evaluate_decoder(
                dec, z0_test, patches_test, device, args.batch_size
            )
            
            mse_oracle = oracle["all"]["mse_oracle"]
            infox_mean, (ci_lo, ci_hi) = bootstrap_infox_ci(
                mse_layer, mse_null, mse_oracle,
                reps=args.bootstrap_reps, seed=args.seed
            )
            
            dt = time.time() - t0
            print(f"[All-to-all] Layer {layer_idx:02d}: InfoX={infox_mean:.3f} [{ci_lo:.3f}, {ci_hi:.3f}] (time: {dt/60:.1f} min)")
            
            ldir = out_dir / "recon" / f"layer_{layer_idx:02d}" / "all"
            ensure_dir(ldir)
            torch.save(dec.state_dict(), ldir / "best.pth")
            save_json(ldir / "results.json", {
                "layer": layer_idx, "family": "all",
                "test_mse_mean": float(np.mean(mse_layer)),
                "test_infox": infox_mean, "ci95": [ci_lo, ci_hi],
                "best_epoch": best_epoch,
                "curves": hist,
                "feature_dim": D  # Add for tracking
            })
            
            layer_out["all"] = {
                "test_mse_mean": float(np.mean(mse_layer)),
                "test_infox": infox_mean, "ci95": [ci_lo, ci_hi],
                "best_epoch": best_epoch
            }
            del dec
        
        summary[f"layer_{layer_idx:02d}"] = layer_out
        
        # 3) Sanity: permutation (optional)
        if args.run_sanity:
            print("\n[Sanity] Per-image patch permutation (targets only). Expect ~null.")
            perm_report = {}
            
            for fam in (["self"] if want_self and not want_all else
                        ["all"] if want_all and not want_self else
                        ["self","all"]):
                # Fresh decoder with detected dimensions
                dec = SelfOnlyDecoder(D=D) if fam == "self" else AllToAllDecoder(P=P, D=D)
                
                # Train with permuted Z0 targets
                dec = train_decoder_with_permuted_targets(
                    dec, z0_train, patches_train, z0_val, patches_val,
                    device, args.batch_size, args.lr, args.weight_decay,
                    args.max_epochs, args.patience, layer_idx, fam
                )
                
                # Test MSE vs null
                mse_layer, mse_null = evaluate_decoder(
                    dec, z0_test, patches_test, device, args.batch_size
                )
                
                # Expect mse_layer ≈ mse_null → InfoX ~ 0
                diff = float(np.mean(mse_layer) - np.mean(mse_null))
                perm_report[fam] = {
                    "test_mse_mean": float(np.mean(mse_layer)),
                    "null_mse_mean": float(np.mean(mse_null)),
                    "mse_minus_null": diff
                }
                print(f"[Sanity][L{layer_idx:02d}][{fam}] MSE={np.mean(mse_layer):.6f}, Null={np.mean(mse_null):.6f}, Diff={diff:.6f}")
                del dec
            
            sanity_report["permutation"][f"layer_{layer_idx:02d}"] = perm_report
        
        # Free memory
        del patches_train, patches_val, patches_test
        torch.cuda.empty_cache()
    
    # --------- Save run-wide summaries ---------
    save_json(out_dir / "recon_summary.json", {
        "layers": summary,
        "config": {
            "families": args.families,
            "lr": args.lr, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "max_epochs": args.max_epochs, "patience": args.patience,
            "bootstrap_reps": args.bootstrap_reps, "seed": args.seed,
            "feature_dim": D,  # Add for tracking
            "num_patches": P
        }
    })
    
    if args.run_sanity:
        save_json(out_dir / "recon_sanity.json", sanity_report)
        print("\nSanity checks saved to recon_sanity.json")
    
    print("\nAll done. Reconstruction probes saved.")


if __name__ == "__main__":
    main()