#!/usr/bin/env python3
# extract_vit_features.py
"""
Extract the exact features needed for the Information Plane study (ViT-B/16):
  • Z0: pre-PE patch embeddings (no CLS)  -> features/Z0/{train,val,test}/batch_XXX.pt
  • CLS per transformer block (layers 0..11) -> features/CLS_layer_XX/{train,val,test}/batch_XXX.pt
  • Patches per transformer block (layers 0..11) -> features/patches_layer_XX/{train,val,test}/batch_XXX.pt
Also saves:
  • Canonical ImageNet class mapping
  • Stratified 80/10/10 split IDs (val-only)
  • Train-split normalization stats (μ/σ) for Z0, each CLS layer, and each patches layer
  • Environment, model, and transform manifests
Deterministic, FP32 exports, no AMP.

Usage (example):
  python extract_vit_features.py \
      --val_root /path/to/imagenet/val \
      --out_dir ./vitb16_ip_cache \
      --batch_size 256 \
      --num_workers 20 \
      --seed 123

Requires: torch, torchvision, timm, numpy, tqdm, Pillow, pyyaml (yaml only if you extend)
"""

import os, sys, json, math, time, hashlib, random
from pathlib import Path
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.datasets as dset
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
import timm


# =========================
# Determinism & helpers
# =========================

def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Full determinism (may slightly reduce throughput; worth it for analysis)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # We log TF32 state; we won't force a change to avoid device-specific behavior.


def sha256_of_string(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)


# =========================
# Manifests
# =========================

@dataclass
class EnvironmentManifest:
    torch_version: str
    timm_version: str
    python_version: str
    cuda_version: str 
    cudnn_version: int 
    device_name: str 
    allow_tf32: bool
    matmul_precision: str 

@dataclass
class ModelManifest:
    model_name: str
    num_params: int
    has_patch_norm: bool
    patch_norm_type: str 
    weights_fingerprint: str  # stable hash over state_dict shapes + simple stats

@dataclass
class TransformManifest:
    data_config: dict
    transform_str: str


def build_environment_manifest() -> EnvironmentManifest:
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return EnvironmentManifest(
        torch_version=torch.__version__,
        timm_version=timm.__version__,
        python_version=sys.version.split()[0],
        cuda_version=torch.version.cuda if torch.version.cuda is not None else None,
        cudnn_version=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        device_name=dev_name,
        allow_tf32=torch.backends.cuda.matmul.allow_tf32 if torch.cuda.is_available() else False,
        matmul_precision=getattr(torch, "get_float32_matmul_precision", lambda: None)()
        if hasattr(torch, "get_float32_matmul_precision") else None,
    )


def build_model_and_transforms(model_name="vit_base_patch16_224"):
    model = timm.create_model(model_name, pretrained=True)
    model.eval()
    # Resolve transforms from the SAME arch config
    data_config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**data_config, is_training=False)
    return model, data_config, transform


def fingerprint_state_dict(model: nn.Module) -> str:
    """
    Create a stable, lightweight fingerprint of model weights
    without hashing all raw bytes (fast + portable).
    We hash a JSON string of (name, shape, dtype, sum, mean) for all tensors.
    """
    meta = []
    with torch.no_grad():
        for n, p in model.state_dict().items():
            t = p.detach().cpu().float()
            meta.append({
                "name": n,
                "shape": list(t.shape),
                "dtype": "float32",
                "sum": float(t.sum().item()),
                "mean": float(t.mean().item()),
            })
    s = json.dumps(meta, sort_keys=True)
    return sha256_of_string(s)


# =========================
# Dataset & splits (val-only)
# =========================

def build_canonical_mapping(val_root: Path) -> dict:
    ds = dset.ImageFolder(val_root)
    mapping = {"classes": ds.classes, "class_to_idx": ds.class_to_idx}
    return mapping


def build_or_load_splits(val_root: Path, out_dir: Path, seed: int, rebuild: bool=False):
    splits_dir = out_dir / "split_ids"
    ensure_dir(splits_dir)

    train_p = splits_dir / "train.json"
    val_p   = splits_dir / "val.json"
    test_p  = splits_dir / "test.json"

    if (train_p.exists() and val_p.exists() and test_p.exists()) and not rebuild:
        with open(train_p) as f: train_ids = json.load(f)
        with open(val_p)   as f: val_ids   = json.load(f)
        with open(test_p)  as f: test_ids  = json.load(f)
        return train_ids, val_ids, test_ids

    # Construct stratified 80/10/10 over ImageNet val
    ds = dset.ImageFolder(val_root)
    rng = np.random.default_rng(seed)
    per_class_indices = {}
    for idx, (_, y) in enumerate(ds.samples):
        per_class_indices.setdefault(y, []).append(idx)

    train_ids, val_ids, test_ids = [], [], []

    for cls_idx, idxs in per_class_indices.items():
        idxs = np.array(idxs)
        rng.shuffle(idxs)
        n = len(idxs)
        n_train = int(round(0.8 * n))
        n_val   = int(round(0.1 * n))
        n_test  = n - n_train - n_val
        part_train = idxs[:n_train]
        part_val   = idxs[n_train:n_train+n_val]
        part_test  = idxs[n_train+n_val:]
        # Convert to (class, filename) tuples (relative)
        for i in part_train:
            path, y = ds.samples[i]
            rel = Path(path).relative_to(val_root)
            train_ids.append([str(rel.parts[0]), str(rel.name)])
        for i in part_val:
            path, y = ds.samples[i]
            rel = Path(path).relative_to(val_root)
            val_ids.append([str(rel.parts[0]), str(rel.name)])
        for i in part_test:
            path, y = ds.samples[i]
            rel = Path(path).relative_to(val_root)
            test_ids.append([str(rel.parts[0]), str(rel.name)])

    # Save splits
    with open(train_p, "w") as f: json.dump(train_ids, f, indent=2)
    with open(val_p,   "w") as f: json.dump(val_ids,   f, indent=2)
    with open(test_p,  "w") as f: json.dump(test_ids,  f, indent=2)

    return train_ids, val_ids, test_ids


def subset_from_ids(val_root: Path, ids_list: list, transform):
    """
    Build a Subset of ImageFolder(val_root) whose order matches ids_list.
    ids_list contains [class_folder, filename].
    """
    base = dset.ImageFolder(val_root, transform=transform)
    # Map (class, filename) -> index for fast lookup
    # ImageFolder stores samples as (path, target)
    path2idx = {}
    for idx, (p, _) in enumerate(base.samples):
        rel = Path(p).relative_to(val_root)
        key = (rel.parts[0], rel.name)
        path2idx[key] = idx

    idxs = []
    for cls_name, fname in ids_list:
        key = (cls_name, fname)
        if key not in path2idx:
            raise RuntimeError(f"Missing sample in dataset: {key}")
        idxs.append(path2idx[key])

    return base, Subset(base, idxs)


# =========================
# Hooks & extraction
# =========================

class ViTHooks:
    """
    Registers:
      • patch_embed forward hook -> captures Z0 [B, 196, D]
      • block i forward hook -> captures tokens after block i [B, 197, D]
    After forward, call .get_batch() to retrieve:
      • z0: [B, 196, D]
      • cls_layers: list of 12 tensors [B, D] (CLS after each block)
      • patch_layers: list of 12 tensors [B, 196, D] (patches after each block, excluding CLS)
    """
    def __init__(self, model: nn.Module, device: torch.device):
        self.model = model
        self.device = device
        self.handles = []
        self._z0 = None
        self._layers = {}

        # Patch embed (pre-PE)
        def pe_hook(module, inputs, output):
            self._z0 = output.detach().to("cpu", torch.float32)  # [B, 196, D]
        self.handles.append(model.patch_embed.register_forward_hook(pe_hook))

        # Blocks
        for i, block in enumerate(model.blocks):
            def make_hook(idx):
                def _hook(module, inputs, output):
                    # output: [B, 197, D], CLS at index 0
                    self._layers[idx] = output.detach().to("cpu", torch.float32)
                return _hook
            self.handles.append(block.register_forward_hook(make_hook(i)))

    def clear(self):
        self._z0 = None
        self._layers.clear()

    def get_batch(self):
        if self._z0 is None:
            raise RuntimeError("Z0 not captured (hook failed?)")
        # CLS per layer and patches per layer
        cls_layers = []
        patch_layers = []
        for i in range(len(self.model.blocks)):
            tokens = self._layers.get(i, None)
            if tokens is None:
                raise RuntimeError(f"Missing block {i} output")
            cls_layers.append(tokens[:, 0, :].contiguous())  # [B, D]
            patch_layers.append(tokens[:, 1:, :].contiguous())  # [B, 196, D]
        # Return clones (CPU FP32)
        z0 = self._z0
        cls_layers = [t for t in cls_layers]
        patch_layers = [t for t in patch_layers]
        # Reset for next batch
        self.clear()
        return z0, cls_layers, patch_layers

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.clear()


# =========================
# Running mean/std accumulators
# =========================

class RunningFeatureStats:
    """
    Tracks per-dimension mean/std using running sums (vectorized).
    update(x): x shape [N, D]
    """
    def __init__(self, dim: int):
        self.n = 0
        self.sum = torch.zeros(dim, dtype=torch.float64)
        self.sum2 = torch.zeros(dim, dtype=torch.float64)

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.to(torch.float64)
        self.n += x.shape[0]
        self.sum += x.sum(dim=0)
        self.sum2 += (x * x).sum(dim=0)

    def finalize(self):
        assert self.n > 0
        mean = self.sum / self.n
        ex2  = self.sum2 / self.n
        var  = (ex2 - mean * mean).clamp_min(1e-12)
        std  = torch.sqrt(var)
        return mean.to(torch.float32), std.to(torch.float32), int(self.n)


# =========================
# Main extraction routine
# =========================

def extract_split(
    split_name: str,
    model: nn.Module,
    device: torch.device,
    dataset: Subset,
    out_dir: Path,
    batch_size: int,
    num_workers: int,
    compute_train_stats: bool,
):
    """
    Saves:
      • features/Z0/{split}/batch_XXXX.pt              -> dict(z0, labels, ids)
      • features/CLS_layer_XX/{split}/batch_XXXX.pt    -> dict(cls, labels, ids)
      • features/patches_layer_XX/{split}/batch_XXXX.pt -> dict(patches, labels, ids)
    Returns (if compute_train_stats):
      • z0_stats: RunningFeatureStats over [N*196, D]
      • cls_stats: dict(layer_idx -> RunningFeatureStats over [N, D])
      • patches_stats: dict(layer_idx -> RunningFeatureStats over [N*196, D])
    """
    print(f"\n=== Extracting split: {split_name} ===")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=False,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    # Output dirs
    z0_dir = out_dir / "features" / "Z0" / split_name
    ensure_dir(z0_dir)
    cls_dirs = []
    patches_dirs = []
    for i in range(len(model.blocks)):
        # CLS directories
        d = out_dir / "features" / f"CLS_layer_{i:02d}" / split_name
        ensure_dir(d)
        cls_dirs.append(d)
        # Patches directories
        d_patches = out_dir / "features" / f"patches_layer_{i:02d}" / split_name
        ensure_dir(d_patches)
        patches_dirs.append(d_patches)

    # Hooks
    hooks = ViTHooks(model, device)

    # Stats (only for train split)
    z0_stats = RunningFeatureStats(dim=model.num_features) if compute_train_stats else None
    cls_stats = {i: RunningFeatureStats(dim=model.num_features) for i in range(len(model.blocks))} if compute_train_stats else None
    patches_stats = {i: RunningFeatureStats(dim=model.num_features) for i in range(len(model.blocks))} if compute_train_stats else None

    # For IDs
    base_ds = dataset.dataset  # ImageFolder
    subset_indices = dataset.indices  # ordered indices into base_ds

    model.to(device)
    model.eval()

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(tqdm(loader, desc=f"{split_name}")):
            images = images.to(device, non_blocking=True)
            _ = model(images)  # capture via hooks
            z0, cls_layers, patch_layers = hooks.get_batch()  # z0: [B,196,D]; each cls: [B,D]; each patches: [B,196,D]

            # Compute slice of absolute indices for this batch (stateless)
            start_idx = batch_idx * loader.batch_size
            end_idx = start_idx + len(labels)  # len(labels) handles last partial batch
            batch_abs_indices = subset_indices[start_idx:end_idx]

            # Build (class, filename) IDs
            ids = []
            for abs_i in batch_abs_indices:
                p, _y = base_ds.samples[abs_i]
                rel = Path(p).relative_to(Path(base_ds.root))
                ids.append([str(rel.parts[0]), str(rel.name)])

            # Save Z0 batch
            torch.save(
                {"z0": z0, "labels": labels.clone(), "ids": ids},
                z0_dir / f"batch_{batch_idx:04d}.pt",
            )

            # Save CLS batches (per layer)
            for li, cls in enumerate(cls_layers):
                torch.save(
                    {"cls": cls, "labels": labels.clone(), "ids": ids},
                    cls_dirs[li] / f"batch_{batch_idx:04d}.pt",
                )

            # Save patches batches (per layer)
            for li, patches in enumerate(patch_layers):
                torch.save(
                    {"patches": patches, "labels": labels.clone(), "ids": ids},
                    patches_dirs[li] / f"batch_{batch_idx:04d}.pt",
                )

            # Update stats (train split only)
            if compute_train_stats:
                B, P, D = z0.shape
                z0_flat = z0.reshape(B * P, D)
                z0_stats.update(z0_flat)
                for li, cls in enumerate(cls_layers):
                    cls_stats[li].update(cls)
                for li, patches in enumerate(patch_layers):
                    patches_flat = patches.reshape(B * P, D)
                    patches_stats[li].update(patches_flat)

    hooks.remove()
    return z0_stats, cls_stats, patches_stats



# =========================
# Main
# =========================

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Extract Z0, CLS, and patches per-layer from ViT-B/16 (ImageNet val-only).")
    parser.add_argument("--val_root", type=str, required=True, help="Path to ImageNet-1k validation root (ImageFolder structure).")
    parser.add_argument("--out_dir", type=str, required=True, help="Output directory for manifests, splits, and features.")
    parser.add_argument("--model_name", type=str, default="vit_base_patch16_224", help="timm model name.")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--rebuild_splits", action="store_true", help="Force re-creation of split IDs.")
    args = parser.parse_args()

    val_root = Path(args.val_root)
    out_dir  = Path(args.out_dir)
    ensure_dir(out_dir)

    # Seeds & determinism
    set_global_seed(args.seed)

    # Environment manifest
    env_manifest = build_environment_manifest()
    with open(out_dir / "environment.json", "w") as f:
        json.dump(asdict(env_manifest), f, indent=2)

    # Model + transforms
    model, data_config, transform = build_model_and_transforms(args.model_name)

    # Model manifest
    has_pn = hasattr(model.patch_embed, "norm") and (model.patch_embed.norm is not None)
    pn_type = model.patch_embed.norm.__class__.__name__ if has_pn else None
    weights_fpr = fingerprint_state_dict(model)
    model_manifest = ModelManifest(
        model_name=args.model_name,
        num_params=sum(p.numel() for p in model.parameters()),
        has_patch_norm=has_pn,
        patch_norm_type=pn_type,
        weights_fingerprint=weights_fpr,
    )
    with open(out_dir / "model_manifest.json", "w") as f:
        json.dump(asdict(model_manifest), f, indent=2)

    # Transform manifest
    tm = TransformManifest(
        data_config=data_config,
        transform_str=str(transform),
    )
    with open(out_dir / "transform_manifest.json", "w") as f:
        json.dump(asdict(tm), f, indent=2)

    # Mapping
    mapping = build_canonical_mapping(val_root)
    with open(out_dir / "class_mapping.json", "w") as f:
        json.dump(mapping, f, indent=2)

    # Splits (val-only)
    train_ids, val_ids, test_ids = build_or_load_splits(val_root, out_dir, args.seed, rebuild=args.rebuild_splits)

    # Datasets for each split (preserve exact order of IDs)
    base_train, ds_train = subset_from_ids(val_root, train_ids, transform)
    base_val,   ds_val   = subset_from_ids(val_root, val_ids,   transform)
    base_test,  ds_test  = subset_from_ids(val_root, test_ids,  transform)
    # Sanity: all three bases should be the same dataset root/mapping
    assert base_train.classes == mapping["classes"] and base_train.class_to_idx == mapping["class_to_idx"]

    # Save a small spot-check hash of the first 10 IDs per split (reviewer convenience)
    def small_ids_hash(ids):
        take = ids[:10]
        return sha256_of_string(json.dumps(take, sort_keys=True))
    spot_checks = {
        "train_first10_hash": small_ids_hash(train_ids),
        "val_first10_hash": small_ids_hash(val_ids),
        "test_first10_hash": small_ids_hash(test_ids),
    }
    with open(out_dir / "spot_checks.json", "w") as f:
        json.dump(spot_checks, f, indent=2)

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA not available; extraction will be slow.")

    # =========================
    # Extraction
    # =========================
    t0 = time.time()

    # Train split (also compute μ/σ)
    z0_stats_train, cls_stats_train, patches_stats_train = extract_split(
        "train", model, device, ds_train, out_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        compute_train_stats=True,
    )

    # Save normalization stats
    norm_dir = out_dir / "norm_stats"
    ensure_dir(norm_dir)

    z0_mu, z0_std, z0_n = z0_stats_train.finalize()
    with open(norm_dir / "z0.json", "w") as f:
        json.dump({
            "mean": z0_mu.tolist(),
            "std": z0_std.tolist(),
            "n": z0_n,
            "note": "Z0 stats over train split across (images * 196) tokens; per-dimension (D=768)."
        }, f, indent=2)

    for li in range(len(model.blocks)):
        # CLS stats
        mu, std, n = cls_stats_train[li].finalize()
        with open(norm_dir / f"cls_layer_{li:02d}.json", "w") as f:
            json.dump({
                "mean": mu.tolist(),
                "std": std.tolist(),
                "n": n,
                "note": "CLS stats over train split; per-dimension (D=768)."
            }, f, indent=2)
        
        # Patches stats
        mu_patches, std_patches, n_patches = patches_stats_train[li].finalize()
        with open(norm_dir / f"patches_layer_{li:02d}.json", "w") as f:
            json.dump({
                "mean": mu_patches.tolist(),
                "std": std_patches.tolist(),
                "n": n_patches,
                "note": "Patches stats over train split across (images * 196) tokens; per-dimension (D=768)."
            }, f, indent=2)

    # Val split (features only)
    extract_split(
        "val", model, device, ds_val, out_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        compute_train_stats=False,
    )

    # Test split (features only)
    extract_split(
        "test", model, device, ds_test, out_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        compute_train_stats=False,
    )

    dt = time.time() - t0
    print("\n==============================")
    print("Feature extraction complete.")
    print("==============================")
    print(f"Model: {args.model_name}")
    print(f"Val root: {val_root}")
    print(f"Output: {out_dir}")
    print(f"Batches: train={math.ceil(len(ds_train)/args.batch_size)}, val={math.ceil(len(ds_val)/args.batch_size)}, test={math.ceil(len(ds_test)/args.batch_size)}")
    print(f"Elapsed: {dt/60:.1f} min")
    print("\nDirectory structure (key parts):")
    print(f"  {out_dir}/")
    print(f"    environment.json")
    print(f"    model_manifest.json")
    print(f"    transform_manifest.json")
    print(f"    class_mapping.json")
    print(f"    split_ids/train.json | val.json | test.json")
    print(f"    norm_stats/z0.json, cls_layer_00.json ... cls_layer_11.json")
    print(f"    norm_stats/patches_layer_00.json ... patches_layer_11.json")
    print(f"    features/")
    print(f"      Z0/train/batch_0000.pt ... (and val/, test/)")
    print(f"      CLS_layer_00/train/batch_0000.pt ... (for each layer/ split)")
    print(f"      patches_layer_00/train/batch_0000.pt ... (for each layer/ split)")
    print()

if __name__ == "__main__":
    main()