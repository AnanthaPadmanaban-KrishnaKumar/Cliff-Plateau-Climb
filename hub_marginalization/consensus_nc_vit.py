import os, math, argparse, random, time, warnings
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

import timm
from timm.data import resolve_model_data_config, create_transform

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm.auto import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

# ----------------------------
# Utilities
# ----------------------------
def set_seed(seed: int = 123):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

class IndexedImageFolder(ImageFolder):
    """ImageFolder that also returns the index for subsampling & bookkeeping."""
    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        return img, target, index

def iqr(a: np.ndarray, axis=0):
    q1 = np.percentile(a, 25, axis=axis)
    q3 = np.percentile(a, 75, axis=axis)
    return q1, q3

def to_numpy(x: torch.Tensor) -> np.ndarray:
    return x.detach().cpu().float().numpy()

# ----------------------------
# Attention wrappers & hooks
# ----------------------------
class AttentionWithProbs(nn.Module):
    """
    Drop-in wrapper around timm Attention module that exposes attention probs.
    Returns the same output as the original, but stashes head-avg probs (B,N,N).
    """
    def __init__(self, attn_mod: nn.Module, stash: Dict, layer_idx: int):
        super().__init__()
        self.m = attn_mod
        self.stash = stash
        self.layer_idx = layer_idx

        self.num_heads = getattr(self.m, "num_heads", None)
        self.scale = getattr(self.m, "scale", None)
        self.qkv = getattr(self.m, "qkv", None)
        self.q = getattr(self.m, "q", None)
        self.k = getattr(self.m, "k", None)
        self.v = getattr(self.m, "v", None)
        self.proj = getattr(self.m, "proj", None)
        self.proj_drop = getattr(self.m, "proj_drop", nn.Identity())
        self.attn_drop = getattr(self.m, "attn_drop", nn.Identity())
        self.attn_bias = getattr(self.m, "attn_bias", None)

    def _compute_qkv(self, x):
        B, N, C = x.shape
        if self.qkv is not None:
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads)
            qkv = qkv.permute(2, 0, 3, 1, 4)  # (3,B,H,N,hd)
            q, k, v = qkv[0], qkv[1], qkv[2]
        else:
            assert self.q is not None and self.k is not None and self.v is not None
            hd = C // self.num_heads
            q = self.q(x).reshape(B, N, self.num_heads, hd).permute(0, 2, 1, 3)
            k = self.k(x).reshape(B, N, self.num_heads, hd).permute(0, 2, 1, 3)
            v = self.v(x).reshape(B, N, self.num_heads, hd).permute(0, 2, 1, 3)
        return q, k, v

    def forward(self, x, attn_mask=None, **kwargs):
        B, N, C = x.shape
        q, k, v = self._compute_qkv(x)

        # scale fallback if attr missing
        scale = self.scale if self.scale is not None else (q.shape[-1] ** -0.5)

        # scores: (B, H, N, N)
        scores = (q @ k.transpose(-2, -1)) * scale

        # optional static attn bias some timm variants carry
        if self.attn_bias is not None:
            scores = scores + self.attn_bias

        # support attn_mask kwarg like stock timm Attention
        if attn_mask is not None:
            if attn_mask.dim() == 2:
                scores = scores + attn_mask[None, None, :, :]
            elif attn_mask.dim() == 3:
                scores = scores + attn_mask[:, None, :, :]
            else:
                scores = scores + attn_mask  # assume broadcastable

        probs = scores.softmax(dim=-1)                   # (B,H,N,N)
        probs_headavg = probs.mean(dim=1)                # (B,N,N)

        # entropy control (mean over heads & tokens)
        with torch.no_grad():
            ent = -(probs * (probs.clamp_min(1e-12)).log()).sum(dim=-1)  # (B,H,N)
            ent = ent.mean(dim=(1, 2))  # (B,)

        probs = self.attn_drop(probs)
        out = (probs @ v).transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)

        # Stash CPU copies for the batch
        if "attn_P" not in self.stash:
            self.stash["attn_P"] = {}
            self.stash["attn_entropy"] = {}
        self.stash["attn_P"][self.layer_idx] = probs_headavg.detach().cpu()
        self.stash["attn_entropy"][self.layer_idx] = ent.detach().cpu()
        return out

def wrap_model_attn_with_probs(model: nn.Module, stash: Dict):
    """Replace each block.attn with a wrapped module that records attention probs."""
    assert hasattr(model, "blocks"), "Expected VisionTransformer-like model with .blocks"
    for li, blk in enumerate(model.blocks):
        if hasattr(blk, "attn"):
            blk.attn = AttentionWithProbs(blk.attn, stash, li)
        else:
            raise RuntimeError("Block has no .attn; unsupported model variant.")

def register_block_cls_hooks(model: nn.Module, stash: Dict):
    """
    Register forward hooks on each block to capture CLS features (after the block).
    Saves CPU tensors of shape (B, D) per layer in stash["cls_feats"][layer_idx].
    """
    if "cls_feats" not in stash:
        stash["cls_feats"] = {}

    def _make_hook(layer_idx: int):
        def _hook(module, inputs, output):
            x = output[0] if isinstance(output, tuple) else output
            cls = x[:, 0, :].detach().cpu()
            stash["cls_feats"][layer_idx] = cls
        return _hook

    for li, blk in enumerate(model.blocks):
        blk.register_forward_hook(_make_hook(li))

# ----------------------------
# Markov metrics: ACI & CCC
# ----------------------------
@torch.no_grad()
def stationary_dist(P: torch.Tensor, iters: int = 60, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute left stationary distribution π for row-stochastic P via power iteration on P^T.
    P: (N,N) row-stochastic. Returns π: (N,), non-negative, sum=1.
    Robust fallback to uniform if iteration fails.
    """
    N = P.shape[0]
    v = torch.full((N,), 1.0 / N, dtype=torch.float64)
    PT = P.t().to(torch.float64)
    for _ in range(iters):
        v = PT @ v
        v = v.clamp_min(0)
        s = v.sum()
        if s.item() > 0:
            v /= s
    # Safety fallback
    if not torch.isfinite(v).all() or float(v.sum()) < 1e-6:
        v = torch.full((N,), 1.0 / N, dtype=torch.float64)
    return v.to(torch.float32)

@torch.no_grad()
def aci_ccc_from_P(P: torch.Tensor) -> Tuple[float, float]:
    """
    ACI = 1 - SLEM where SLEM is the second singular value of the Π-symmetrized chain.
    Interpretation: larger ACI = faster global mixing of the attention Markov operator.
    CCC = stationary mass on CLS (node 0), a hub centrality proxy.
    """
    # Defensive row normalization with zero-row guard
    row_sums = P.sum(dim=-1, keepdim=True)
    P = torch.where(
        row_sums > 1e-12,
        P / row_sums,
        torch.full_like(P, 1.0 / P.shape[-1])
    ).to(torch.float32)

    pi = stationary_dist(P)  # (N,)
    D_sqrt = torch.sqrt(pi.clamp_min(1e-12))
    D_invsqrt = 1.0 / D_sqrt.clamp_min(1e-12)
    # S = D^{1/2} P D^{-1/2}
    S = (P * D_invsqrt[None, :]) * D_sqrt[:, None]

    # Compute eigenvalues of S^T S (squared singular values of S)
    STS = S.t().mm(S)  # (N,N), symmetric PSD
    evals, _ = torch.lobpcg(STS.to(torch.float64), k=2, largest=True)
    evals = evals.to(torch.float32)

    if evals.numel() >= 2:
        sv2_sq = torch.sort(evals, descending=True).values[1]
    else:
        sv2_sq = torch.zeros((), dtype=evals.dtype, device=evals.device)

    slem = torch.sqrt(sv2_sq.clamp_min(0.0)).item()
    aci = 1.0 - float(slem)
    ccc = float(pi[0].item())  # CLS index 0
    return aci, ccc

@torch.no_grad()
def token_only_P(P: torch.Tensor) -> torch.Tensor:
    """
    Remove CLS (row 0, col 0), renormalize rows to sum to 1 (patch-only chain).
    """
    Pp = P[1:, 1:].clone()
    rs = Pp.sum(dim=-1, keepdim=True)
    Pp = torch.where(
        rs > 1e-12,
        Pp / rs,
        torch.full_like(Pp, 1.0 / Pp.shape[-1])
    )
    return Pp

# ----------------------------
# NC2 / NC4 from CLS features
# ----------------------------
@torch.no_grad()
def update_running_nc_stats(
    cls_feats: torch.Tensor,  # (B, D) CPU
    targets: torch.Tensor,    # (B,) CPU long
    per_class_sum: torch.Tensor,     # (C, D) float64
    per_class_sumsq: torch.Tensor,   # (C,)   float64
    per_class_count: torch.Tensor    # (C,)   int64
):
    cls_feats64 = cls_feats.to(torch.float64)
    targets = targets.to(torch.long)
    per_class_sum.index_add_(0, targets, cls_feats64)
    norms_sq = (cls_feats64.pow(2).sum(dim=1))
    per_class_sumsq.index_add_(0, targets, norms_sq)
    ones = torch.ones_like(norms_sq, dtype=torch.int64)
    per_class_count.index_add_(0, targets, ones)

@torch.no_grad()
def finalize_nc2(
    per_class_sum: torch.Tensor,   # (L, C, D) float64
    per_class_sumsq: torch.Tensor, # (L, C)    float64
    per_class_count: torch.Tensor  # (L, C)    int64
) -> np.ndarray:
    """
    NC2 proxy (within/total scatter ratio) per layer.
    S_W = sum_c [ sum_{i in c} ||f_i||^2 - n_c ||mu_c||^2 ]
    S_T = sum_i ||f_i||^2 - n ||mu||^2
    """
    L, C, D = per_class_sum.shape
    nc2 = np.zeros((L,), dtype=np.float64)
    for l in range(L):
        n_c = per_class_count[l].to(torch.float64)
        s_c = per_class_sum[l]
        ssq_c = per_class_sumsq[l]
        mask = n_c > 0
        n_total = n_c.sum()
        s_total = s_c.sum(dim=0)
        ssq_total = ssq_c.sum()

        mu_c = torch.zeros_like(s_c)
        mu_c[mask] = s_c[mask] / n_c[mask].unsqueeze(1)

        sw = (ssq_c - n_c * (mu_c.pow(2).sum(dim=1))).sum()
        mu = s_total / n_total.clamp_min(1)
        st = ssq_total - n_total * (mu.pow(2).sum())

        sw = torch.clamp(sw, min=0.0)
        st = torch.clamp(st, min=1e-12)

        val = (sw / st).item()
        nc2[l] = float(val)
    return nc2

@torch.no_grad()
def ncc_accuracy_over_layers(
    cls_feats_batch_per_layer: List[torch.Tensor],
    targets: torch.Tensor,
    class_means: List[torch.Tensor],
) -> np.ndarray:
    """Compute NCC accuracy per layer for one batch and accumulate."""
    L = len(cls_feats_batch_per_layer)
    acc = np.zeros((L,), dtype=np.float64)
    for l in range(L):
        f = cls_feats_batch_per_layer[l].to(torch.float32)
        mu = class_means[l].to(torch.float32)
        mu_norm2 = (mu.pow(2).sum(dim=1)).unsqueeze(0)
        scores = 2.0 * (f @ mu.t()) - mu_norm2
        pred = scores.argmax(dim=1).cpu().numpy()
        acc[l] = (pred == targets.numpy()).mean()
    return acc

# ----------------------------
# Plotting
# ----------------------------
def plot_aci_ccc_vs_depth(
    save_path: str,
    layers: np.ndarray,
    aci_median: np.ndarray,
    aci_q1: np.ndarray,
    aci_q3: np.ndarray,
    ccc_median: np.ndarray,
    ccc_q1: np.ndarray,
    ccc_q3: np.ndarray,
    aci_avg: np.ndarray,
    ccc_avg: np.ndarray,
    nc2: np.ndarray,
    nc4: np.ndarray,
    title: str
):
    plt.figure(figsize=(9, 5.5), dpi=140)
    plt.plot(layers, aci_median, label="ACI (median)", linewidth=2)
    plt.fill_between(layers, aci_q1, aci_q3, alpha=0.2, label="ACI IQR")
    plt.plot(layers, aci_avg, linestyle="--", linewidth=1.5, label="ACI (avg operator)")
    plt.plot(layers, ccc_median, label="CCC (median)", linewidth=2)
    plt.fill_between(layers, ccc_q1, ccc_q3, alpha=0.2, label="CCC IQR")
    plt.plot(layers, ccc_avg, linestyle="--", linewidth=1.5, label="CCC (avg operator)")

    def norm01(x):
        x = x.astype(np.float64)
        if np.allclose(x.max(), x.min()):
            return np.zeros_like(x)
        return (x - x.min()) / (x.max() - x.min())
    nc2_n = norm01(nc2)
    nc4_n = norm01(nc4)
    plt.plot(layers, nc2_n, label="NC2 (norm.)", linewidth=2)
    plt.plot(layers, nc4_n, label="NC4 (norm.)", linewidth=2)

    plt.xlabel("Layer index")
    plt.ylabel("Value (unitless)\n(NC2/NC4 normalized to [0,1])")
    plt.title(title)
    plt.legend(loc="best", ncol=2, fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

def plot_token_only_control(
    save_path: str,
    layers: np.ndarray,
    aci_full: np.ndarray,
    aci_full_q1: np.ndarray,
    aci_full_q3: np.ndarray,
    aci_patch: np.ndarray,
    aci_patch_q1: np.ndarray,
    aci_patch_q3: np.ndarray,
    title: str
):
    plt.figure(figsize=(9, 5.0), dpi=140)
    plt.plot(layers, aci_full, label="ACI (CLS+patch)", linewidth=2)
    plt.fill_between(layers, aci_full_q1, aci_full_q3, alpha=0.2)
    plt.plot(layers, aci_patch, label="ACI (patch-only)", linewidth=2)
    plt.fill_between(layers, aci_patch_q1, aci_patch_q3, alpha=0.2)
    plt.xlabel("Layer index")
    plt.ylabel("ACI")
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

# ----------------------------
# Main pipeline
# ----------------------------
def run_for_model(
    model_name: str,
    data_root: str,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    save_root: str,
    aci_subsample: int,
    seed: int,
):
    set_seed(seed)

    # Build model
    model = timm.create_model(model_name, pretrained=True)
    model.eval().to(device)

    # Stash dict shared by hooks/wrappers
    stash: Dict = {}
    wrap_model_attn_with_probs(model, stash)
    register_block_cls_hooks(model, stash)

    # Data config & transforms (evaluation)
    cfg = resolve_model_data_config(model)
    tfm = create_transform(**cfg, is_training=False)

    dataset = IndexedImageFolder(data_root, transform=tfm)
    num_images = len(dataset)
    num_classes = len(dataset.classes)

    # Subsample indices for per-image ACI distributions
    if aci_subsample <= 0 or aci_subsample >= num_images:
        sel_indices = set(range(num_images))
    else:
        rng = np.random.default_rng(seed)
        sel_indices = set(rng.choice(num_images, size=aci_subsample, replace=False).tolist())
    K = len(sel_indices)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    num_layers = len(model.blocks)
    embed_dim = getattr(model, "num_features", None) or getattr(model, "embed_dim", None)
    if embed_dim is None:
        raise RuntimeError("Could not infer embedding dim; unsupported model variant.")

    # Banner (concise)
    print(f"\n==> {model_name} | device={device} | images={num_images} | layers={num_layers} | "
          f"batch={batch_size} | workers={num_workers} | subsample={K}")

    # For average operator
    P_sum: List[Optional[torch.Tensor]] = [None for _ in range(num_layers)]
    img_count = 0

    # Per-image arrays (for selected images)
    selected_list = sorted(list(sel_indices))
    sel_index_to_row = {idx: r for r, idx in enumerate(selected_list)}
    aci_per_img = None
    ccc_per_img = None
    aci_patch_per_img = None
    ent_per_img = None

    # NC running stats (per layer)
    per_class_sum = torch.zeros((num_layers, num_classes, embed_dim), dtype=torch.float64)
    per_class_sumsq = torch.zeros((num_layers, num_classes), dtype=torch.float64)
    per_class_count = torch.zeros((num_layers, num_classes), dtype=torch.int64)

    # Pass 1: accumulate operators & NC stats
    t0 = time.time()
    processed = 0
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        pbar1 = tqdm(total=num_images, desc=f"[{model_name}] Pass1: attention+NC2", unit="img")
        for imgs, targets, idxs in loader:
            imgs = imgs.to(device, non_blocking=True)
            targets_cpu = targets.clone().cpu()

            stash["attn_P"] = {}
            stash["attn_entropy"] = {}
            stash["cls_feats"] = {}

            _ = model(imgs)  # forward; hooks fill stash

            if aci_per_img is None:
                sampleP = next(iter(stash["attn_P"].values()))
                N = sampleP.shape[-1]
                aci_per_img = np.full((K, num_layers), np.nan, dtype=np.float64)
                ccc_per_img = np.full((K, num_layers), np.nan, dtype=np.float64)
                aci_patch_per_img = np.full((K, num_layers), np.nan, dtype=np.float64)
                ent_per_img = np.full((K, num_layers), np.nan, dtype=np.float64)

            B = imgs.shape[0]
            for l in range(num_layers):
                P_batch = stash["attn_P"][l]             # (B,N,N) CPU
                ent_batch = stash["attn_entropy"][l]     # (B,) CPU
                if P_sum[l] is None:
                    P_sum[l] = P_batch.sum(dim=0)
                else:
                    P_sum[l] += P_batch.sum(dim=0)
                # per-image metrics for subsample
                for bi in range(B):
                    gi = int(idxs[bi])
                    if gi in sel_indices:
                        row = sel_index_to_row[gi]
                        P_i = P_batch[bi]  # (N,N)
                        a, c = aci_ccc_from_P(P_i)
                        aci_per_img[row, l] = a
                        ccc_per_img[row, l] = c
                        P_patch = token_only_P(P_i)
                        a_patch, _ = aci_ccc_from_P(P_patch)
                        aci_patch_per_img[row, l] = a_patch
                        ent_per_img[row, l] = float(ent_batch[bi].item())
                # NC stats
                cls_feats = stash["cls_feats"][l]        # (B,D) CPU
                update_running_nc_stats(
                    cls_feats=cls_feats,
                    targets=targets_cpu,
                    per_class_sum=per_class_sum[l],
                    per_class_sumsq=per_class_sumsq[l],
                    per_class_count=per_class_count[l],
                )

            processed += B
            img_count += B
            rate = processed / max(1e-6, (time.time() - t0))
            pbar1.update(B)
            pbar1.set_postfix_str(f"{rate:.1f} img/s")
        pbar1.close()

    # Finalize average operator metrics (layer-wise)
    aci_avg = np.zeros((num_layers,), dtype=np.float64)
    ccc_avg = np.zeros((num_layers,), dtype=np.float64)
    for l in range(num_layers):
        P_bar = (P_sum[l] / img_count).to(torch.float32)  # (N,N)
        a, c = aci_ccc_from_P(P_bar)
        aci_avg[l] = a
        ccc_avg[l] = c

    # Finalize NC2
    nc2 = finalize_nc2(per_class_sum, per_class_sumsq, per_class_count)

    # Class means for NC4
    class_means = []
    for l in range(num_layers):
        n_c = per_class_count[l].clamp_min(1).to(torch.float32)[:, None]
        mu = (per_class_sum[l].to(torch.float32) / n_c)
        class_means.append(mu)

    # Pass 2: NCC accuracy per layer
    t1 = time.time()
    processed2 = 0
    nc4_sum = np.zeros((num_layers,), dtype=np.float64)
    nc4_cnt = 0
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=True):
        pbar2 = tqdm(total=num_images, desc=f"[{model_name}] Pass2: NC4 (NCC)", unit="img")
        for imgs, targets, idxs in loader:
            imgs = imgs.to(device, non_blocking=True)
            targets_cpu = targets.clone().cpu()
            stash["cls_feats"] = {}
            _ = model(imgs)
            cls_feats_batch_per_layer = [stash["cls_feats"][l] for l in range(num_layers)]
            acc_l = ncc_accuracy_over_layers(cls_feats_batch_per_layer, targets_cpu, class_means)
            nc4_sum += acc_l
            nc4_cnt += 1
            B = imgs.shape[0]
            processed2 += B
            rate2 = processed2 / max(1e-6, (time.time() - t1))
            pbar2.update(B)
            pbar2.set_postfix_str(f"{rate2:.1f} img/s")
        pbar2.close()
    nc4 = (nc4_sum / max(nc4_cnt, 1)).astype(np.float64)

    # Per-image stats
    layers = np.arange(num_layers)
    aci_med = np.nanmedian(aci_per_img, axis=0)
    aci_q1, aci_q3 = iqr(aci_per_img, axis=0)
    ccc_med = np.nanmedian(ccc_per_img, axis=0)
    ccc_q1, ccc_q3 = iqr(ccc_per_img, axis=0)
    aci_patch_med = np.nanmedian(aci_patch_per_img, axis=0)
    aci_patch_q1, aci_patch_q3 = iqr(aci_patch_per_img, axis=0)
    ent_med = np.nanmedian(ent_per_img, axis=0)
    ent_q1, ent_q3 = iqr(ent_per_img, axis=0)

    # Save CSV
    out_dir = os.path.join(save_root, model_name)
    os.makedirs(out_dir, exist_ok=True)
    df = pd.DataFrame({
        "layer": layers,
        "ACI_median": aci_med,
        "ACI_q1": aci_q1,
        "ACI_q3": aci_q3,
        "ACI_avg_operator": aci_avg,
        "CCC_median": ccc_med,
        "CCC_q1": ccc_q1,
        "CCC_q3": ccc_q3,
        "CCC_avg_operator": ccc_avg,
        "ACI_patch_median": aci_patch_med,
        "ACI_patch_q1": aci_patch_q1,
        "ACI_patch_q3": aci_patch_q3,
        "Entropy_median": ent_med,
        "Entropy_q1": ent_q1,
        "Entropy_q3": ent_q3,
        "NC2_within_over_total": nc2,
        "NC4_ncc_acc": nc4,
        "num_images": [img_count]*num_layers,
        "aci_subsample": [aci_per_img.shape[0]]*num_layers,
    })
    df.to_csv(os.path.join(out_dir, "layer_metrics.csv"), index=False)

    # Plots
    plot_aci_ccc_vs_depth(
        save_path=os.path.join(out_dir, "aci_ccc_vs_depth.png"),
        layers=layers,
        aci_median=aci_med,
        aci_q1=aci_q1,
        aci_q3=aci_q3,
        ccc_median=ccc_med,
        ccc_q1=ccc_q1,
        ccc_q3=ccc_q3,
        aci_avg=aci_avg,
        ccc_avg=ccc_avg,
        nc2=nc2,
        nc4=nc4,
        title=f"{model_name}: Consensus (ACI/CCC) vs. NC2/NC4"
    )

    plot_token_only_control(
        save_path=os.path.join(out_dir, "token_only_control.png"),
        layers=layers,
        aci_full=aci_med,
        aci_full_q1=aci_q1,
        aci_full_q3=aci_q3,
        aci_patch=aci_patch_med,
        aci_patch_q1=aci_patch_q1,
        aci_patch_q3=aci_patch_q3,
        title=f"{model_name}: ACI with/without CLS"
    )

    # Concise end-of-model summary
    t2 = time.time()
    msg = (f"[{model_name}] ACI@last={aci_avg[-1]:.3f} | CCC@last={ccc_avg[-1]:.3f} | "
           f"NC2@last={nc2[-1]:.3f} | NC4@last={nc4[-1]:.3f} | "
           f"time={(t2 - t0):.1f}s | saved: {out_dir}")
    print(msg)
    if device.type == "cuda":
        try:
            alloc = torch.cuda.max_memory_allocated(device) / (1024**3)
            resv  = torch.cuda.max_memory_reserved(device)  / (1024**3)
            print(f"[{model_name}] peak GPU mem: alloc={alloc:.2f} GiB, reserved={resv:.2f} GiB")
        except Exception:
            pass

    summary = {
        "model": model_name,
        "num_layers": int(num_layers),
        "ACI_last_avg": float(aci_avg[-1]),
        "CCC_last_avg": float(ccc_avg[-1]),
        "NC2_last": float(nc2[-1]),
        "NC4_last": float(nc4[-1]),
    }
    return summary

def main():
    parser = argparse.ArgumentParser(description="Tier-1 CPC add-on: ACI/CCC + NC2/NC4 for timm ViTs")
    parser.add_argument("--data", type=str, required=True, help="Root folder with class subdirs")
    parser.add_argument("--models", type=str, nargs="+", required=True, help="timm model names")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-dir", type=str, default="./tier1_out")
    parser.add_argument("--aci-subsample", type=int, default=10000,
                        help="Images used for per-image distributions (all if >= dataset size)")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cuda:1",
                        help="Set to 'cuda:1' to use GPU1")
    args = parser.parse_args()

    # Honor GPU1 by default
    if args.device.startswith("cuda"):
        assert torch.cuda.is_available(), "CUDA not available"
        torch.cuda.set_device(int(args.device.split(":")[1]))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    os.makedirs(args.save_dir, exist_ok=True)
    save_root = args.save_dir

    summaries = []
    for mname in args.models:
        summaries.append(run_for_model(
            model_name=mname,
            data_root=args.data,
            device=device,
            batch_size=args.batch_size,
            num_workers=args.workers,
            save_root=save_root,
            aci_subsample=args.aci_subsample,
            seed=args.seed,
        ))

    # Scaling fingerprint across models (last layer)
    df_sum = pd.DataFrame(summaries)
    df_sum.to_csv(os.path.join(save_root, "scaling_fingerprint.csv"), index=False)

    if len(df_sum) > 0:
        plt.figure(figsize=(9, 4.8), dpi=140)
        x = np.arange(len(df_sum))
        width = 0.2
        plt.bar(x - 1.5*width, df_sum["ACI_last_avg"], width, label="ACI@last")
        plt.bar(x - 0.5*width, df_sum["CCC_last_avg"], width, label="CCC@last")
        plt.bar(x + 0.5*width, df_sum["NC2_last"], width, label="NC2@last")
        plt.bar(x + 1.5*width, df_sum["NC4_last"], width, label="NC4@last")
        plt.xticks(x, df_sum["model"], rotation=15, ha="right")
        plt.ylabel("Value")
        plt.title("Scaling fingerprint @ last layer")
        plt.legend()
        plt.grid(True, axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_root, "scaling_fingerprint.png"))
        plt.close()
        print(f"\n<saved> {os.path.join(save_root, 'scaling_fingerprint.csv')}")
        print(f"<saved> {os.path.join(save_root, 'scaling_fingerprint.png')}")

if __name__ == "__main__":
    main()
