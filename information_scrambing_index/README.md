# Information Scrambling Index

Quantifies the added value of cross-patch interactions for reconstructing initial patch embeddings. Positive values indicate global mixing helps; near-zero or negative values indicate local processing dominates.

## Step 1: Feature Extraction

Extract Z0 (pre-PE patch embeddings), CLS tokens, and patch tokens per layer.

**ViT-B/16:**
```bash
python extract_vit_features.py \
    --val_root /path/to/imagenet/val \
    --out_dir ./vitb16_ip_cache \
    --batch_size 256 \
    --num_workers 20 \
    --seed 42
```

**ViT-S/16:**
```bash
python extract_vit_features.py \
    --val_root /path/to/imagenet/val \
    --out_dir ./vits16_ip_cache \
    --model_name vit_small_patch16_224 \
    --batch_size 256 \
    --num_workers 20 \
    --seed 42
```

**ViT-L/16:**
```bash
python extract_vit_features.py \
    --val_root /path/to/imagenet/val \
    --out_dir ./vitl16_ip_cache \
    --model_name vit_large_patch16_224 \
    --batch_size 256 \
    --num_workers 20 \
    --seed 42
```

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--val_root` | Path to ImageNet validation set | required |
| `--out_dir` | Output directory for features | required |
| `--model_name` | timm model name | `vit_base_patch16_224` |
| `--batch_size` | Batch size for extraction | `256` |
| `--num_workers` | DataLoader workers | `20` |
| `--seed` | Random seed for splits | `123` |

### Output Structure

```
{out_dir}/
├── features/
│   ├── Z0/{train,val,test}/batch_XXXX.pt
│   ├── CLS_layer_XX/{train,val,test}/batch_XXXX.pt
│   └── patches_layer_XX/{train,val,test}/batch_XXXX.pt
├── norm_stats/
│   ├── z0.json
│   ├── cls_layer_XX.json
│   └── patches_layer_XX.json
├── split_ids/{train,val,test}.json
├── class_mapping.json
├── model_manifest.json
└── environment.json
```

## Step 2: Train Classification Probes

Train linear probes on CLS tokens to measure task signal per layer.


**ViT-S/16:**
```bash
python train_cls_probes.py \
    --cache_dir ./vits16_ip_cache \
    --out_dir ./probes_vits16 \
    --lr 0.01 \
    --batch_size 8192 \
    --max_epochs 100 \
    --patience 10 \
    --bootstrap_reps 2000 \
    --run_random_label_sanity \
    --seed 42
```

**ViT-B/16:**
```bash
python train_cls_probes.py \
    --cache_dir ./vitb16_ip_cache \
    --out_dir ./probes_vitb16 \
    --lr 0.01 \
    --batch_size 8192 \
    --max_epochs 100 \
    --patience 10 \
    --bootstrap_reps 2000 \
    --run_random_label_sanity \
    --seed 42
```

**ViT-L/16:**
```bash
python train_cls_probes.py \
    --cache_dir ./vitl16_ip_cache \
    --out_dir ./probes_vitl16 \
    --start_layer 0 \
    --end_layer 23 \
    --lr 0.01 \
    --batch_size 8192 \
    --max_epochs 100 \
    --patience 10 \
    --bootstrap_reps 2000 \
    --run_random_label_sanity \
    --seed 42
```

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--cache_dir` | Path to extracted features | required |
| `--out_dir` | Output directory for probes | required |
| `--start_layer` | First layer to probe | `0` |
| `--end_layer` | Last layer to probe | `11` |
| `--lr` | Learning rate | `0.01` |
| `--batch_size` | Batch size | `8192` |
| `--max_epochs` | Maximum training epochs | `100` |
| `--patience` | Early stopping patience | `10` |
| `--bootstrap_reps` | Bootstrap iterations for CI | `2000` |
| `--run_random_label_sanity` | Run random-label control | `False` |
| `--seed` | Random seed | `123` |

### Output Structure

```
{out_dir}/
├── probes/
│   └── layer_XX/
│       ├── best_model.pth
│       ├── results.json
│       └── test_preds.pt
├── probes_sanity/
│   └── random_labels_summary.json
└── summary.json
```

## Step 3: Train Reconstruction Decoders

Train self-only and all-to-all decoders to reconstruct Z0 from patch tokens. The difference in reconstruction quality yields the Information Scrambling Index.

**ViT-S/16:**
```bash
python train_recon_decoders.py \
    --cache_dir ./vits16_ip_cache \
    --out_dir ./recon_vits16 \
    --families both \
    --lr 3e-3 \
    --max_epochs 200 \
    --run_sanity \
    --seed 42
```

**ViT-B/16:**
```bash
python train_recon_decoders.py \
    --cache_dir ./vitb16_ip_cache \
    --out_dir ./recon_vitb16 \
    --families both \
    --lr 3e-3 \
    --max_epochs 200 \
    --run_sanity \
    --seed 42
```

**ViT-L/16** (split across layers due to size):
```bash
# Layers 0-11
python train_recon_decoders.py \
    --cache_dir ./vitl16_ip_cache \
    --out_dir ./recon_vitl16_part1 \
    --start_layer 0 \
    --end_layer 11 \
    --families both \
    --lr 3e-3 \
    --max_epochs 200 \
    --run_sanity \
    --seed 42

# Layers 12-23
python train_recon_decoders.py \
    --cache_dir ./vitl16_ip_cache \
    --out_dir ./recon_vitl16_part2 \
    --start_layer 12 \
    --end_layer 23 \
    --families both \
    --lr 3e-3 \
    --max_epochs 200 \
    --run_sanity \
    --seed 42
```

### Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--cache_dir` | Path to extracted features | required |
| `--out_dir` | Output directory for decoders | required |
| `--start_layer` | First layer to process | `0` |
| `--end_layer` | Last layer to process | `11` |
| `--families` | Decoder type: `self`, `all`, or `both` | `both` |
| `--lr` | Learning rate | `3e-3` |
| `--weight_decay` | Weight decay | `1e-4` |
| `--max_epochs` | Maximum training epochs | `200` |
| `--patience` | Early stopping patience | `10` |
| `--run_sanity` | Run permutation sanity check | `False` |
| `--seed` | Random seed | `123` |

### Output Structure

```
{out_dir}/
├── recon/
│   └── layer_XX/
│       ├── self/
│       │   ├── best.pth
│       │   └── results.json
│       └── all/
│           ├── best.pth
│           └── results.json
├── recon_summary.json
└── recon_sanity.json
```
